# VLM-Benchmarking

LoRA fine-tuning + evaluation pipeline for 5 vision-language models across 6 document/VQA datasets, with full pipeline correctness fixes and reproducible metrics.

## Models

| Key | HF ID | Params | Notes |
|---|---|---:|---|
| `qwen2.5-7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | 7B | |
| `llama3.2-11b` | `meta-llama/Llama-3.2-11B-Vision-Instruct` | 11B | Cross-attention; needs single-GPU pin |
| `pixtral-12b` | `mistral-community/pixtral-12b` | 12B | HF community port (not original mistralai) |
| `llava1.5-7b` | `llava-hf/llava-1.5-7b-hf` | 7B | |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | 8B | Sept 2025 release; requires `transformers≥4.57` |

All training uses 4-bit NF4 (bitsandbytes) + LoRA (r=16, α=32, dropout=0.05, targets `q/k/v/o_proj`) on `bfloat16` compute.

## Datasets

| Key | Source | Task |
|---|---|---|
| `funsd` | HF Hub (`nielsr/funsd`) | Form-field extraction |
| `cord` | HF Hub (`naver-clova-ix/cord-v2`) | Receipt-field extraction |
| `rvl_cdip` | HF Hub (`aharley/rvl_cdip`) — 37GB tarball, streamed via `build_rvlcdip.py` | 16-class document classification |
| `tobacco3482` | Kaggle (`patrickaudriaz/tobacco3482jpg`) — raw JPEGs converted to HF Arrow | 10-class document classification |
| `docvqa` | HF Hub (`lmms-lab/DocVQA`, name=`DocVQA`) | Document VQA |
| `textvqa` | HF Hub (`lmms-lab/textvqa`) | Scene-text VQA |

DocVQA and TextVQA `test` splits have placeholder labels — the eval script uses `validation` for both.

## Repo layout

```
VLM-Benchmarking/
├── models/
│   └── model_configs.py        # MODEL_REGISTRY + load_model_and_processor()
├── scripts/
│   ├── train.py                 # LoRA fine-tune
│   ├── evaluate.py              # legacy eval (v1)
│   └── evaluate_v2.py           # eval with CER/WER/ANLS/mAP/F1/CI/latency/GPU
├── datasets/
│   └── download_datasets.py     # HF Hub + Kaggle downloads
├── download_models.py           # downloads all 5 HF model weights
├── build_rvlcdip.py             # chunked streaming for the 37GB RVL-CDIP tarball
├── submit_*.pbs                 # PBS job scripts
├── setup.sh                     # venv setup
├── results/                     # eval JSON + all_results.csv (binary adapters gitignored)
└── README.md
```

## Setup

```bash
git clone https://github.com/hardikbha/VLM-Benchmarking.git
cd VLM-Benchmarking
bash setup.sh          # creates venv/ and installs requirements
source venv/bin/activate
pip install -U "transformers>=4.57.0"   # required for Qwen3-VL
```

## Download data + models

```bash
# Models (~80GB total across 5 models)
python download_models.py

# Datasets (~120GB total)
python datasets/download_datasets.py
python build_rvlcdip.py     # only needed for RVL-CDIP (chunked streaming)
```

## Train

```bash
python scripts/train.py \
    --model qwen2.5-7b \
    --dataset funsd \
    --output_dir results/qwen2.5-7b_funsd \
    --epochs 3 --batch_size 1 --lr 2e-4 \
    --max_steps 1000 --load_in_4bit
```

`--max_steps 1000` is the budget per experiment — set to `-1` to run full epochs.

## Evaluate (v2 — full metric suite)

```bash
python scripts/evaluate_v2.py \
    --model qwen2.5-7b \
    --dataset funsd \
    --checkpoint results/qwen2.5-7b_funsd \
    --max_samples 300
```

Appends a row to `results/all_results.csv` and writes a per-experiment `eval_v2_results.json` containing the metrics + 5 sample predictions for sanity checking.

### Metrics by task group

| Group | Datasets | Metrics |
|---|---|---|
| Document extraction | FUNSD, CORD | CER, WER, OCR baseline, vision gain, bootstrap CI, latency, tokens, peak GPU |
| Classification | RVL-CDIP, Tobacco-3482 | Classification accuracy (substring containment), mAP, mAP@10, latency, peak GPU |
| VQA | DocVQA, TextVQA | Primary (ANLS for DocVQA / token-F1 for TextVQA), exact match, ANLS, accuracy, OCR baseline, vision gain, CI, latency, peak GPU |

## Run all experiments via PBS

```bash
qsub submit_sequential.pbs   # sequential 4-GPU job
```

Or run a specific subset on a free GPU by editing one of the `submit_*.pbs` scripts.

## Pipeline correctness fixes (matter for reproducing results)

These are easy to miss but kill any chance of good metrics:

1. **`apply_chat_template` + `{type:image}` placeholder** in `collate_fn` and eval — without this you get "Image features and image tokens do not match" → empty predictions.
2. **Strip input tokens before decoding** — `model.generate()` returns input+generated; you need `output[0][input_len:]`.
3. **Eval-time PEFT loading** — call `load_model_and_processor(..., apply_lora=False)` then `PeftModel.from_pretrained(base, checkpoint)`. Wrapping with `get_peft_model` and then `PeftModel.from_pretrained` double-wraps and the adapter weights never actually load.
4. **`pixel_values` → `bfloat16`** — processor returns FP32 but the 4-bit model is BF16. Cast in eval, else Pixtral fails every sample.
5. **Llama 3.2 + 4-bit quant** — `model.dtype` is non-float, so `torch.finfo(self.dtype)` in `_prepare_cross_attention_mask` crashes. Monkey-patch with bfloat16 fallback (in both `train.py` and `evaluate_v2.py`).
6. **Llama image token masking** — mask `<|image|>` token (ID 128256) in labels with `-100`, else device-side assert during loss compute.
7. **Llama single-GPU pin** — `device_map="auto"` across multiple GPUs causes cross-attention device mismatch. Use `device_map={"": 0}`.
8. **DocVQA/TextVQA validation split** — `test` splits have placeholder `['None']` / `['']` labels; use `validation`.

## Results

Final metrics across all 24 baseline experiments (4 models × 6 datasets, 1000 train steps, 300 eval samples) — see `results/all_results.csv`.

Headline numbers from `evaluate_v2.py`:

| Dataset | Metric | Best model | Best score |
|---|---|---|---|
| FUNSD | CER (lower = better) | Pixtral-12B | 87.6% |
| CORD | CER (lower = better) | Qwen2.5-VL-7B | 93.4% |
| RVL-CDIP | Classification Acc | Qwen2.5-VL-7B | 8.0% |
| Tobacco-3482 | Classification Acc | Qwen2.5-VL-7B | 8.3% |
| DocVQA | ANLS | Pixtral-12B | 27.5% |
| TextVQA | Token F1 | LLaVA-1.5-7B | 49.6% |

Numbers are deliberately low — only 1000 training steps and strict metrics. The eval JSON files have sample predictions for sanity-checking.

Qwen3-VL-8B experiments are added separately and append to the same CSV.

## Reproducibility notes

- Trained adapters (`adapter_model.safetensors` + intermediate checkpoints) are **not** in the repo (~9GB). Reproduce by running `scripts/train.py` for each (model, dataset) pair.
- Datasets are downloaded fresh via `datasets/download_datasets.py` — not bundled.
- Random seeds are not fixed; expect minor metric variance across runs.

## Hardware

All training and eval done on NVIDIA H100 80GB. 4-bit quantization keeps every model in <10GB VRAM, but inference latency scales with model size (Pixtral 12B is ~6× slower per sample than Qwen 7B).

## License

Code in this repo: see LICENSE.
Model weights: subject to each model's original license (Apache 2.0 / Llama 3 Community License / Mistral / etc).
Datasets: subject to each dataset's original license.
