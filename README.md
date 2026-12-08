# Jargon Slayer SLM

Fine-tuning **Qwen/Qwen2.5-1.5B-Instruct** with **LoRA** to turn noisy Hinglish WhatsApp messages from a textile distributor into structured JSON (`item, quantity, unit, color, intent`).

**Author:** Chandana 
**Repository:** https://github.com/kundalachandana23-dotcom/jargon-slayer-slm

## Results (20 unseen hand-labelled test messages, exact match)

| Model | Exact match | Pure-JSON outputs | JSON found |
|---|---|---|---|
| Base model | **0/20 = 0.0%** | 8/20 | 20/20 |
| Fine-tuned (LoRA) | **13/20 = 65.0%** | 20/20 | 20/20 |

Fine-tuning improved exact match by 65.0 percentage points on this test set. The test set contains only 20 examples, so one example represents 5 percentage points. The data is template-based synthetic text, so these results should be treated as a small pilot rather than evidence of production readiness.

Raw evidence:
- `results/scores.json`
- `results/comparison.csv`
- `results/predictions_base.jsonl`
- `results/predictions_finetuned.jsonl`

## Repository layout

```text
data/        Generated messages, hand-label sheets, training and test splits
src/         schema.py, generate_data.py, common.py
training/    train_lora.py
inference/   infer.py
evaluation/  evaluate.py
results/     Environment, training logs, scores, comparisons and predictions
adapter/     Saved LoRA adapter (74 MB)
requirements.txt
README.md
```

## Reproduce

Install the dependencies:

```bash
pip install -r requirements.txt
```

Generate the synthetic dataset:

```bash
python src/generate_data.py
```

Complete the hand-labelling process for 50 messages using the provided hand-label sheet. The dataset uses 30 hand-labelled training examples and 20 hand-labelled test examples.

Run LoRA fine-tuning (requires a GPU):

```bash
python training/train_lora.py
```

Run inference on a new message:

```bash
python inference/infer.py "bhai 300 meter rayon laal chahiye, rate bata do" --compare
```

Run evaluation:

```bash
python evaluation/evaluate.py
```

Load the saved adapter:

```python
PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"),
    "adapter"
)
```

---

# Research & Experimentation Log

## 1. GPU and software stack

- GPU actually used: **Tesla T4 (15.6 GB)**
- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- Transformers: 5.27.0
- PEFT: 0.22.0
- Accelerate: 1.16.0
- Pandas: 2.2.3
- Peak GPU memory during training: 11.11 GB
- Training time: 106.0 seconds

Evidence: `results/environment.json`

## 2. Dataset

- **Source:** 200 synthetic messages generated using a template program (`src/generate_data.py`, seed 42).
- The dataset contains 40 template families with 5 messages per family.
- Variations include spelling differences, Hindi and English colour words, unit variants, prefixes, suffixes and typos in filler words.
- No LLM prompt was used to generate the messages; labels are known by construction.

**Hand labels:**

I labelled 50 messages using the text and schema rules: 20 test messages and 30 training messages.

Disagreements with the generator before fixing and the number of labels corrected after review were not recorded.

**Synthetic label checks:**

An automatic check verified that the number in each message matches its `quantity` label. No mismatches were found. The number of synthetic labels manually reviewed was not recorded, so I do not claim that all 150 labels received manual review.

**Data split:**

- Test: 20 messages from 4 complete template families, hand-labelled.
- Training: 180 messages from 36 template families, consisting of 30 hand-labelled and 150 synthetic examples.
- No template family or identical message is shared between training and test sets.
- The split is asserted in the code.
- The test file SHA-256 is recorded in `results/test_set_sha256.txt` and checked again during evaluation.

**Schema rules:**

All five keys must always be present. Unstated fields are represented as `null`.

- Quantity is an integer.
- Units are normalised to meter, kg, piece or roll.
- Intent must be one of `price_check`, `place_order`, `stock_check` or `order_status`.

Evidence: `src/schema.py`

## 3. Model choice and fine-tuning method

I used `Qwen/Qwen2.5-1.5B-Instruct` with LoRA fine-tuning.

The model was selected because it is instruction-tuned and can fit within the available Tesla T4 GPU memory in FP16. Its model licence is Apache-2.0, according to its model card.

I used LoRA instead of full fine-tuning or QLoRA. LoRA updates a smaller set of trainable parameters while keeping the original model weights frozen.

**LoRA configuration:**

- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Target modules: q/k/v/o/gate/up/down projections
- Trainable parameters: 18,464,768
- Total parameters: 1,562,179,072
- Epochs: 3
- Learning rate: 0.0002
- Effective batch size: 8
- Optimizer steps: 69
- Loss calculated only on answer tokens.

Training loss decreased from 0.26785 to 0.00079.

Evidence: `results/train_config.json` and `results/training_log.csv`

## 4. Failed runs and problems

**Dependency installation issue:**

Running `pip install -U ... pandas` upgraded Pandas to 3.1.2 and PyArrow to 26.0.1. Pip reported dependency conflicts because Google Colab required Pandas 2.2.3 and cuDF required PyArrow below version 24.

I pinned Pandas to 2.2.3. The PyArrow/cuDF warning remained because cuDF was not used in this project.

**Dataset notebook issue:**

A `FileNotFoundError` occurred because `hand_label_sheet.csv` had not been generated.

Later, a `KeyError: 'M001'` occurred because the HAND dictionary was still empty while building the splits.

The fix was to run the data generator, complete the 50 hand labels first and add a check that stops the process until labelling is confirmed.

## 5. Evaluation

Both the base and fine-tuned models were evaluated on the same 20 unseen hand-labelled test messages using the same prompt and greedy decoding settings.

Configuration fingerprint: `875a53130677e672...`

Scores are recorded in `results/scores.json`. Per-message outputs are available in `results/comparison.csv`.

**Per-field accuracy:**

| Field | Base model | Fine-tuned model |
|---|---:|---:|
| Item | 65.0% | 100.0% |
| Quantity | 100.0% | 100.0% |
| Unit | 50.0% | 75.0% |
| Color | 80.0% | 90.0% |
| Intent | 45.0% | 100.0% |

**Example failure case (fine-tuned model, M023):**

Input:

`do you have rayan in hara? 🙏`

Predicted output:

```json
{
  "item": "rayon",
  "quantity": null,
  "unit": null,
  "color": "yellow",
  "intent": "stock_check"
}
```

Expected output:

```json
{
  "item": "rayon",
  "quantity": null,
  "unit": null,
  "color": "green",
  "intent": "stock_check"
}
```

The model extracted the item and intent correctly but predicted the wrong colour.

**Limitations:**

- The test set contains only 20 examples.
- Synthetic template messages are cleaner than real WhatsApp conversations.
- Training and test data share vocabulary such as item and colour names, although their template families are separated.
- More real-world messages and a larger independent test set are needed before production use.

## 6. AI tools used

Claude (Anthropic) helped draft the boilerplate for the schema, template generator, training loop, inference, evaluation and report/README builders, and explained LoRA.

I handled the hand-labelling and the project decisions documented in this experimentation log.

## 7. My technical decisions and evidence

**Decision 1: Keeping template families separate**

I used template-family-based splitting instead of randomly splitting individual messages. This keeps complete template families in either training or testing and reduces the risk of nearly identical sentence structures appearing in both sets.

Evidence: the training and test split files and the split assertion in the dataset code.

**Decision 2: Using LoRA instead of full fine-tuning**

I used LoRA because it updates a much smaller number of parameters while keeping the base model frozen. This makes fine-tuning more practical with the available Tesla T4 GPU.

Evidence: `results/train_config.json`, the saved adapter configuration and the training log.

## Conclusion

The LoRA fine-tuned model achieved 65.0% exact-match accuracy on 20 unseen hand-labelled synthetic test messages, compared with 0% for the base model. It also produced valid JSON outputs for all 20 test messages.

The experiment demonstrates that LoRA fine-tuning can improve structured information extraction from noisy Hinglish messages. However, the dataset is small and synthetic. Further evaluation using real-world WhatsApp messages and a larger independent test set is necessary before using the model in production.
