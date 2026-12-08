# Jargon Slayer SLM
Fine-tuning **Qwen/Qwen2.5-1.5B-Instruct** with **LoRA** to turn noisy Hinglish WhatsApp messages from a textile distributor into structured JSON
(`item, quantity, unit, color, intent`). Author: TODO your name. Repo: TODO https://github.com/<you>/jargon-slayer-slm

## Result (20 unseen hand-labelled test messages, exact match)
| Model | Exact match | Pure-JSON outputs | JSON found |
|---|---|---|---|
| Base model | **0/20 = 0.0%** | 8/20 | 20/20 |
| Fine-tuned (LoRA) | **13/20 = 65.0%** | 20/20 | 20/20 |

Fine-tuning improved exact match by 65.0 percentage points on this test set. n = 20, so one example = 5 points; the data is template-based synthetic text, so treat this as a small pilot.
Raw evidence: [`results/scores.json`](results/scores.json), [`results/comparison.csv`](results/comparison.csv), [`results/predictions_base.jsonl`](results/predictions_base.jsonl), [`results/predictions_finetuned.jsonl`](results/predictions_finetuned.jsonl).

## Repository layout
```
data/        all_messages.jsonl, hand_label_sheet.csv, hand_labels_50.jsonl, train.jsonl/csv (180), test.jsonl/csv (20)
src/         schema.py (schema + validator), generate_data.py, common.py (prompt, JSON parsing, scoring)
training/    train_lora.py        inference/  infer.py        evaluation/  evaluate.py
notebooks/   Jargon_Slayer_SLM_full.ipynb (the notebook that produced everything)
results/     environment.json, train_config.json, training_log.csv, scores.json, comparison.csv, predictions_*.jsonl, failure_case.json
adapter/     LoRA adapter (74 MB): adapter_model.safetensors + adapter_config.json
```

## Reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py            # (then label 50 messages by hand; see the notebook, Phase 2)
python training/train_lora.py          # needs a GPU (free Colab T4 used)
python inference/infer.py "bhai 300 meter rayon laal chahiye, rate bata do" --compare
python evaluation/evaluate.py
```
Load the saved adapter: `PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"), "adapter")`.

---
# Research & Experimentation Log
## 1. GPU & stack
GPU actually used: **Tesla T4** (15.6 GB), Python 3.13.16, torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0, accelerate 1.16.0, pandas 2.2.3. Source: [`results/environment.json`](results/environment.json). Peak GPU memory during training: 11.11 GB. Training time: 106.0 s.

## 2. Dataset
- **Source:** 200 synthetic messages from a *template program* (`src/generate_data.py`, seed 42): 40 template families x 5 messages with spelling variants, Hindi/English colour words, unit variants, prefixes/suffixes and typos in filler words. No LLM prompt was used to write the messages; labels are known by construction.
- **Hand labels:** I labelled 50 messages myself from the text and the schema rules (20 test + 30 train). Disagreements with the generator before fixing: not recorded; labels I corrected after review: not recorded.
- **Synthetic label checks:** automatic check that the number in each message equals the `quantity` label (no mismatches), plus I read not recorded of the 150 labels.
- **Split:** test = 4 whole template families (20 messages, hand-labelled); train = 36 families (30 hand + 150 checked synthetic). No family or identical message is in both (asserted in code). The test file's SHA-256 (`results/test_set_sha256.txt`) is verified again at evaluation time.
- **Schema rules:** all 5 keys always present; unstated field = `null`; quantity is an integer; units normalised to meter/kg/piece/roll; intent is one of price_check/place_order/stock_check/order_status. See `src/schema.py`.

## 3. Model choice
`Qwen/Qwen2.5-1.5B-Instruct` (licence: Apache-2.0, per the model card) because it fits a free T4 in fp16 and is an instruction-tuned model. **LoRA** (not full fine-tuning or QLoRA): the 3 GB model fits in memory unquantised, so LoRA is simplest. Changed weights: only the LoRA matrices (rank 16, alpha 32, dropout 0.05) on q/k/v/o/gate/up/down projections = 18,464,768 of 1,562,179,072 parameters; base weights frozen. Settings: 3 epochs, lr 0.0002, effective batch 8, 69 optimizer steps, loss only on answer tokens. Training loss 0.26785 -> 0.00079 ([`results/training_log.csv`](results/training_log.csv)).

## 4. Failed runs / problems
- Install: `pip install -U ... pandas` upgraded pandas to 3.1.2 / pyarrow to 26.0.1 and pip printed dependency-conflict errors (google-colab needs pandas==2.2.3; cudf needs pyarrow<24). I pinned pandas==2.2.3 and left the pyarrow/cudf warning because cudf is unused.
- Data notebook: `FileNotFoundError` for hand_label_sheet.csv because I had not run the generator yet; then `KeyError: 'M001'` when building splits because my HAND dictionary was still empty. Fix: run the generator, label the 50 messages first, and add a gate cell that stops the notebook until labelling is confirmed.

## 5. Evaluation
Same prompt and greedy decoding for both models on the same 20 unseen messages (fingerprint `875a53130677e672...`). Scores above are read from `results/scores.json`; per-message outputs are in `results/comparison.csv`.
Per-field accuracy (base): {'item': 65.0, 'quantity': 100.0, 'unit': 50.0, 'color': 80.0, 'intent': 45.0}
Per-field accuracy (fine-tuned): {'item': 100.0, 'quantity': 100.0, 'unit': 75.0, 'color': 90.0, 'intent': 100.0}

**Failure case (fine-tuned model, M023):** input `do you have rayan in hara? 🙏` -> output `{"item": "rayon", "quantity": null, "unit": null, "color": "yellow", "intent": "stock_check"}` ; gold `{"item": "rayon", "quantity": null, "unit": null, "color": "green", "intent": "stock_check"}` ; problem: wrong values: color (expected 'green', got 'yellow').

Remaining errors and limits: n = 20; synthetic template text is cleaner than real WhatsApp messages; test shares vocabulary (items/colours) with training, only sentence templates are held out.

## 6. AI tools used
Claude (Anthropic) drafted the boilerplate: schema.py, the template generator, the training loop, inference, evaluation and report/README builders, and explained LoRA. I made the labelling, review and evaluation decisions listed below.

## 7. My own technical decisions (and the evidence I checked)
- TODO e.g. 'I relabelled M0xx because the generator ... ; evidence: the Agreement cell output / rule 2 in schema.py'
- TODO

Conclusion in my words: TODO one or two sentences in your own words: keep base / use adapter / collect more evidence, and why.
