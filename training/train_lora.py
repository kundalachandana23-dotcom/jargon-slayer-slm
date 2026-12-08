"""LoRA fine-tuning of Qwen2.5-1.5B-Instruct with a plain PyTorch loop (no Trainer/TRL),
so it does not depend on fast-changing Trainer APIs.
Only the assistant's JSON answer is trained on (prompt tokens are masked with -100)."""
import argparse, csv, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import (MODEL_ID, build_prompt, target_text, load_jsonl,  # noqa: E402
                    load_tokenizer, load_base, get_device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--train", default=str(ROOT / "data" / "train.jsonl"))
    ap.add_argument("--test", default=str(ROOT / "data" / "test.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapter"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from transformers import get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    import transformers, peft

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = device == "cuda"
    print(f"device={device}  fp16 autocast={use_amp}")
    if device == "cpu":
        print("WARNING: no GPU found. Training a 1.5B model on CPU is far too slow. "
              "Use Runtime > Change runtime type > T4 GPU.")

    tok = load_tokenizer(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    rows = load_jsonl(args.train)
    test_rows = load_jsonl(args.test)
    # leakage guard: nothing from the test set may be in the training file
    assert not ({r["id"] for r in rows} & {r["id"] for r in test_rows}), "LEAK: shared ids"
    assert not ({r["message"].lower() for r in rows} & {r["message"].lower() for r in test_rows}), "LEAK: shared messages"
    assert not ({r["family"] for r in rows} & {r["family"] for r in test_rows}), "LEAK: shared template family"
    print(f"training examples: {len(rows)}  (test examples kept out: {len(test_rows)})")

    examples = []
    for r in rows:
        p_ids = tok(build_prompt(tok, r["message"]), add_special_tokens=False)["input_ids"]
        t_ids = tok(target_text(r["label"]), add_special_tokens=False)["input_ids"] + [im_end]
        ids = p_ids + t_ids
        assert len(ids) <= args.max_len, f"example {r['id']} has {len(ids)} tokens > max_len"
        examples.append((ids, [-100] * len(p_ids) + t_ids))
    print("longest example (tokens):", max(len(i) for i, _ in examples))

    def collate(batch):
        L = max(len(i) for i, _ in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for k, (i, l) in enumerate(batch):
            ids[k, :len(i)] = torch.tensor(i)
            lab[k, :len(l)] = torch.tensor(l)
            att[k, :len(i)] = 1
        return ids.to(device), att.to(device), lab.to(device)

    model = load_base(args.model, device)
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():          # keep the small trainable LoRA weights in fp32
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_micro = (len(examples) + args.batch_size - 1) // args.batch_size
    steps_per_epoch = (n_micro + args.grad_accum - 1) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(args.seed)
    log, step, t0 = [], 0, time.time()
    model.train()

    def optimizer_step(acc_loss, acc_n):
        nonlocal step
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        loss_val = acc_loss / max(1, acc_n)
        log.append({"step": step, "epoch": epoch + 1, "loss": round(loss_val, 5),
                    "lr": sched.get_last_lr()[0]})
        if step % 5 == 0 or step == 1 or step == total_steps:
            print(f"step {step:3d}/{total_steps}  epoch {epoch + 1}  loss {loss_val:.4f}")

    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        acc_loss, acc_n = 0.0, 0
        for m in range(n_micro):
            batch = [examples[i] for i in order[m * args.batch_size:(m + 1) * args.batch_size]]
            ids, att, lab = collate(batch)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
            if not torch.isfinite(out.loss):
                raise RuntimeError("Loss is NaN/inf. Try --lr 1e-4 and re-run (note it in your log).")
            scaler.scale(out.loss / args.grad_accum).backward()
            acc_loss += out.loss.item()
            acc_n += 1
            if acc_n == args.grad_accum or m == n_micro - 1:
                optimizer_step(acc_loss, acc_n)
                acc_loss, acc_n = 0.0, 0

    secs = time.time() - t0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    with open(res / "training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "lr"])
        w.writeheader()
        w.writerows(log)
    cfg = {
        "base_model": args.model, "method": "LoRA (fp16 base weights frozen, adapter in fp32)",
        "lora_rank": args.rank, "lora_alpha": args.alpha, "lora_dropout": args.dropout,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "epochs": args.epochs, "learning_rate": args.lr, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "effective_batch_size": args.batch_size * args.grad_accum,
        "optimizer": "AdamW", "lr_schedule": "linear with 10% warmup", "max_len": args.max_len,
        "seed": args.seed, "train_examples": len(examples), "optimizer_steps": step,
        "trainable_params": trainable, "total_params": total,
        "first_loss": log[0]["loss"], "final_loss": log[-1]["loss"],
        "train_seconds": round(secs, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_amp else None,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    json.dump(cfg, open(res / "train_config.json", "w"), indent=2)
    print(f"\nDONE in {secs:.0f}s. first loss {log[0]['loss']:.4f} -> final loss {log[-1]['loss']:.4f}")
    print("adapter saved to:", out_dir)


if __name__ == "__main__":
    main()
