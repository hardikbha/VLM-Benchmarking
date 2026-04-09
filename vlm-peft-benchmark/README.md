# VLM PEFT Benchmarking

A benchmarking study for fine-tuning Vision-Language Models (VLMs) using PEFT-based adapters (LoRA) across multiple document understanding datasets.

---

## 📌 Overview

This repository benchmarks **4 VLMs** fine-tuned with **LoRA (PEFT)** across **6 document understanding datasets**.

---

## 🤖 Models

| Model | Parameters | Hugging Face Link |
|-------|-----------|-------------------|
| Qwen2.5-VL-7B | 7B | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| Llama-3.2-11B-Vision | 11B | [meta-llama/Llama-3.2-11B-Vision-Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) |
| Pixtral-12B | 12B | [mistralai/Pixtral-12B-2409](https://huggingface.co/mistralai/Pixtral-12B-2409) |
| LLaVA-1.5-7B | 7B | [llava-hf/llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf) |

---

## 📂 Datasets

| Dataset | Task | Download / Link |
|---------|------|-----------------|
| FUNSD | Form Understanding | [HuggingFace: nielsr/funsd](https://huggingface.co/datasets/nielsr/funsd) |
| CORD | Receipt Understanding | [HuggingFace: naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) |
| RVL-CDIP | Document Classification | [HuggingFace: rvl_cdip](https://huggingface.co/datasets/rvl_cdip) |
| Tobacco-3482 | Document Classification | [Kaggle: Tobacco3482](https://www.kaggle.com/datasets/patrickaudriaz/tobacco3482jpg) |
| DocVQA | Document VQA | [HuggingFace: HuggingFace/docvqa_v2](https://huggingface.co/datasets/HuggingFace/docvqa_v2) |
| TextVQA | Scene Text VQA | [HuggingFace: facebook/textvqa](https://huggingface.co/datasets/facebook/textvqa) |

---

## 🗂️ Repository Structure

```
vlm-peft-benchmark/
├── README.md
├── requirements.txt
├── setup.sh                        # One-click environment setup
├── datasets/
│   └── download_datasets.py        # Auto-download all datasets
├── models/
│   └── model_configs.py            # Model loading with LoRA config
├── scripts/
│   ├── train.py                    # Main fine-tuning script
│   ├── evaluate.py                 # Evaluation script
│   └── run_all_experiments.sh      # Run all 24 experiments (4 models × 6 datasets)
└── results/                        # Output metrics saved here
```

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/vlm-peft-benchmark.git
cd vlm-peft-benchmark
```

### 2. Install dependencies
```bash
bash setup.sh
```
Or manually:
```bash
pip install -r requirements.txt
```

### 3. Download all datasets
```bash
python datasets/download_datasets.py
```

### 4. Login to Hugging Face (required for gated models like Llama)
```bash
huggingface-cli login
```

---

## 🚀 Running Experiments

### Run a single experiment
```bash
python scripts/train.py \
    --model qwen2.5-7b \
    --dataset funsd \
    --output_dir results/qwen2.5-7b_funsd
```

### Run all 24 experiments in parallel
```bash
bash scripts/run_all_experiments.sh
```

---

## 📊 Experiment Matrix

| Model \ Dataset | FUNSD | CORD | RVL-CDIP | Tobacco-3482 | DocVQA | TextVQA |
|----------------|-------|------|----------|--------------|--------|---------|
| Qwen2.5-7B     | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| Llama3.2-11B   | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| Pixtral-12B    | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| LLaVA1.5-7B   | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |

*(⬜ = pending, ✅ = done)*

---

## 🔧 PEFT Configuration (LoRA)

```python
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

---

## 📋 Requirements

- Python 3.10+
- CUDA 11.8+ / GPU with ≥ 24GB VRAM recommended
- See `requirements.txt` for full list

---

## 📧 Contact

For questions, contact the project maintainer.
