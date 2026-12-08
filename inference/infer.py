"""Turn ONE new message into a JSON record.
Examples:
  python inference/infer.py "bhai 300 meter rayon laal chahiye, rate bata do"
  python inference/infer.py "..." --compare      # base model AND fine-tuned model, same input
  python inference/infer.py "..." --base_only"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import (MODEL_ID, load_tokenizer, load_base, load_adapter, get_device,  # noqa: E402
                    generate_raw, extract_json, finalize_for_use)


def show(title, raw):
    obj, strict = extract_json(raw)
    rec, status = finalize_for_use(obj)
    print(f"\n=== {title} ===")
    print("raw output :", raw.replace("\n", " "))
    print("status     :", status)
    print("record     :", json.dumps(rec, ensure_ascii=False) if rec is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter", default=str(ROOT / "adapter"))
    ap.add_argument("--compare", action="store_true", help="also show the base model's output")
    ap.add_argument("--base_only", action="store_true")
    args = ap.parse_args()

    device = get_device()
    tok = load_tokenizer(args.model)
    model = load_base(args.model, device)
    print("input      :", args.message)
    if args.compare or args.base_only:
        show("BASE model (no fine-tuning)", generate_raw(model, tok, args.message, device))
    if not args.base_only:
        if not (Path(args.adapter) / "adapter_config.json").exists():
            sys.exit(f"No adapter found in {args.adapter}. Run the training step first.")
        model = load_adapter(model, args.adapter)
        show("FINE-TUNED model (LoRA adapter)", generate_raw(model, tok, args.message, device))


if __name__ == "__main__":
    main()
