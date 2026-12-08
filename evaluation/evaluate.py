"""Score the base model and the fine-tuned model on the SAME 20 unseen test messages.
Same prompt, same greedy decoding. Invalid JSON / missing or extra key / wrong value => 0."""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import (MODEL_ID, MAX_NEW_TOKENS, FIELDS, load_jsonl, sha256_file, prompt_fingerprint,  # noqa: E402
                    load_tokenizer, load_base, load_adapter, get_device, generate_raw,
                    extract_json, score_record)


def run_model(model, tok, rows, device, name):
    out = []
    for i, r in enumerate(rows, 1):
        raw = generate_raw(model, tok, r["message"], device)
        obj, strict = extract_json(raw)
        sc = score_record(obj, r["label"])
        out.append({"id": r["id"], "family": r["family"], "message": r["message"],
                    "gold": r["label"], "raw_output": raw, "parsed": obj,
                    "strict_json": strict, "json_found": obj is not None,
                    "exact": sc["exact"], "field_correct": sc["fields"], "problem": sc["problem"]})
        print(f"[{name}] {i:2d}/{len(rows)} {r['id']} exact={sc['exact']}")
    return out


def summarise(preds):
    n = len(preds)
    return {
        "exact_correct": sum(p["exact"] for p in preds),
        "exact_match_pct": round(100 * sum(p["exact"] for p in preds) / n, 1),
        "json_found": sum(p["json_found"] for p in preds),
        "strict_json_only": sum(p["strict_json"] for p in preds),
        "field_accuracy_pct": {k: round(100 * sum(p["field_correct"][k] for p in preds) / n, 1) for k in FIELDS},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter", default=str(ROOT / "adapter"))
    ap.add_argument("--test", default=str(ROOT / "data" / "test.jsonl"))
    args = ap.parse_args()

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    test_sha = sha256_file(args.test)
    saved = (res / "test_set_sha256.txt").read_text().strip()
    assert test_sha == saved, "test.jsonl has CHANGED since it was frozen in Phase 2!"
    rows = load_jsonl(args.test)
    assert len(rows) == 20, f"expected 20 test messages, found {len(rows)}"

    device = get_device()
    tok = load_tokenizer(args.model)
    model = load_base(args.model, device)
    base_preds = run_model(model, tok, rows, device, "base")
    model = load_adapter(model, args.adapter)          # same weights + LoRA adapter
    ft_preds = run_model(model, tok, rows, device, "finetuned")

    for name, preds in (("base", base_preds), ("finetuned", ft_preds)):
        with open(res / f"predictions_{name}.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(res / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "message", "gold", "base_output", "base_exact", "finetuned_output", "finetuned_exact"])
        for b, t in zip(base_preds, ft_preds):
            w.writerow([b["id"], b["message"], json.dumps(b["gold"], ensure_ascii=False),
                        b["raw_output"].replace("\n", " "), b["exact"],
                        t["raw_output"].replace("\n", " "), t["exact"]])
    scores = {
        "n_test": len(rows), "model_id": args.model, "test_set_sha256": test_sha,
        "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": 1.0},
        "prompt_and_decoding_sha256": prompt_fingerprint(),
        "scoring_rule": "exact match on parsed JSON: exactly 5 keys, equal type and value; "
                        "invalid JSON or missing/extra key scores 0; spacing/key order ignored; "
                        "markdown fences are stripped for BOTH models",
        "base": summarise(base_preds), "finetuned": summarise(ft_preds),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(scores, open(res / "scores.json", "w"), indent=2)
    print("\n================ RESULTS (n = 20) ================")
    print(f"BASE       exact match: {scores['base']['exact_correct']}/20 = {scores['base']['exact_match_pct']}%")
    print(f"FINE-TUNED exact match: {scores['finetuned']['exact_correct']}/20 = {scores['finetuned']['exact_match_pct']}%")


if __name__ == "__main__":
    main()
