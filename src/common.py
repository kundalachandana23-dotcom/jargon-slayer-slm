"""Shared helpers: prompt, JSON extraction, scoring, model loading, generation.
torch / transformers / peft are imported lazily so scoring can run without them."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from schema import FIELDS, validate_record  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 100

# The SAME system prompt is used for training, the base model and the fine-tuned model.
SYSTEM_PROMPT = (
    "You extract order details from one customer WhatsApp message sent to a textile distributor. "
    "The message may be Hinglish or English and may contain typos.\n"
    "Reply with ONLY one JSON object with exactly these 5 keys: item, quantity, unit, color, intent.\n"
    "Rules:\n"
    '- item: canonical lowercase English fabric name (poly cotton, cotton, rayon, georgette, denim, linen, silk, viscose), or null.\n'
    "- quantity: an integer (digits only, no unit text), or null.\n"
    '- unit: one of "meter", "kg", "piece", "roll", or null. Use null if no unit is written.\n'
    '- color: canonical lowercase English colour (blue, red, green, black, white, yellow, pink, maroon, grey), or null.\n'
    '- intent: exactly one of "price_check", "place_order", "stock_check", "order_status".\n'
    "- A field that is not stated in the message must be null. Never guess. Ignore deadlines such as 'kal tak'.\n"
    "- price_check: asks for rate/price (even if it also says chahiye). "
    "place_order: asks to send/book/order, no price question. "
    "stock_check: asks whether something is available. "
    "order_status: asks about an order already placed."
)


def prompt_fingerprint():
    """Hash of the prompt + decoding settings, saved with the scores as evidence."""
    blob = SYSTEM_PROMPT + f"|greedy|max_new_tokens={MAX_NEW_TOKENS}|repetition_penalty=1.0"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_prompt(tok, message):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def target_text(label):
    return json.dumps({k: label[k] for k in FIELDS}, ensure_ascii=False)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ parsing / scoring
def extract_json(text):
    """Return (object_or_None, strict_ok).
    strict_ok = the whole output is exactly one JSON object.
    Otherwise we strip ``` fences and take the first {...} block (same rule for BOTH models)."""
    t = text.strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj, True
        return None, False
    except Exception:
        pass
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    m = re.search(r"\{.*?\}", t, re.S)  # our records are flat, so the first closing brace ends it
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    return None, False


def typed_equal(a, b):
    """500 == 500 yes; 500 vs "500" no; 500 vs 500.0 no; null vs null yes."""
    return type(a) is type(b) and a == b


def score_record(pred, gold):
    """Exact match: parsed object must have EXACTLY the 5 keys and every value equal in type and value.
    Invalid JSON (pred is None), a missing key, or an extra key => exact = False (scores zero)."""
    if not isinstance(pred, dict):
        return {"exact": False, "fields": {k: False for k in FIELDS}, "problem": "invalid JSON"}
    problems = []
    missing = [k for k in FIELDS if k not in pred]
    extra = [k for k in pred if k not in FIELDS]
    if missing:
        problems.append("missing keys: " + ",".join(missing))
    if extra:
        problems.append("extra keys: " + ",".join(extra))
    fields = {k: (k in pred and typed_equal(pred[k], gold[k])) for k in FIELDS}
    wrong = [k for k in FIELDS if k in pred and not fields[k]]
    if wrong:
        problems.append("wrong values: " + ",".join(
            f"{k} (expected {gold[k]!r}, got {pred[k]!r})" for k in wrong))
    exact = not missing and not extra and all(fields.values())
    return {"exact": exact, "fields": fields, "problem": "; ".join(problems)}


def finalize_for_use(obj):
    """For INFERENCE only (never used for scoring): turn a parsed object into a usable record.
    Returns (record_or_None, status_message)."""
    if obj is None:
        return None, "INVALID: no JSON object found in the model output"
    notes = []
    rec = {}
    for k in FIELDS:
        if k in obj:
            rec[k] = obj[k]
        else:
            rec[k] = None
            notes.append(f"missing key '{k}' filled with null")
    for k in obj:
        if k not in FIELDS:
            notes.append(f"extra key '{k}' dropped")
    problems = validate_record(rec)
    if problems:
        return rec, "SCHEMA PROBLEMS: " + "; ".join(problems + notes)
    return rec, ("REPAIRED: " + "; ".join(notes)) if notes else "VALID"


# ------------------------------------------------------------------ model helpers (lazy imports)
def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_id=MODEL_ID):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def load_base(model_id=MODEL_ID, device=None):
    import torch
    from transformers import AutoModelForCausalLM
    device = device or get_device()
    dt = torch.float16 if device == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt)
    except TypeError:  # older transformers use torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt)
    model.to(device)
    model.eval()
    return model


def load_adapter(base_model, adapter_dir):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return model


def make_generation_config(tok):
    from transformers import GenerationConfig
    eos = []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    for i in (im_end, tok.eos_token_id):
        if isinstance(i, int) and i >= 0 and i not in eos:
            eos.append(i)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Greedy decoding, no repetition penalty: identical for base and fine-tuned.
    return GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                            repetition_penalty=1.0, eos_token_id=eos, pad_token_id=pad)


def generate_raw(model, tok, message, device):
    import torch
    prompt = build_prompt(tok, message)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, generation_config=make_generation_config(tok))
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()
