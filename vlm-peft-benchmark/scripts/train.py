"""
Fine-tuning script: VLM + LoRA on a single dataset.

Usage:
    python scripts/train.py --model qwen2.5-7b --dataset funsd --output_dir results/qwen_funsd
"""

import argparse
import os
import sys
import json
from pathlib import Path

import torch
from datasets import load_from_disk, load_dataset
from transformers import TrainingArguments, Trainer

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.model_configs import load_model_and_processor, MODEL_REGISTRY

DATA_DIR = Path(__file__).parent.parent / "datasets" / "data"

DATASET_LOADERS = {
    "funsd":        lambda: load_from_disk(str(DATA_DIR / "funsd")),
    "cord":         lambda: load_from_disk(str(DATA_DIR / "cord")),
    "rvl_cdip":     lambda: load_from_disk(str(DATA_DIR / "rvl_cdip")),
    "tobacco3482":  lambda: load_from_disk(str(DATA_DIR / "tobacco3482")),
    "docvqa":       lambda: load_from_disk(str(DATA_DIR / "docvqa")),
    "textvqa":      lambda: load_from_disk(str(DATA_DIR / "textvqa")),
}


def get_dataset(dataset_name: str):
    if dataset_name not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from: {list(DATASET_LOADERS.keys())}")
    print(f"Loading dataset: {dataset_name}")
    return DATASET_LOADERS[dataset_name]()


def build_prompt(example, dataset_name: str) -> str:
    """Convert a dataset example into a text prompt."""
    if dataset_name in ["docvqa", "textvqa"]:
        q = example.get("question", "")
        return f"Answer the question based on the image.\nQuestion: {q}\nAnswer:"
    elif dataset_name in ["funsd", "cord"]:
        return "Extract and structure all text fields from this document image."
    elif dataset_name in ["rvl_cdip", "tobacco3482"]:
        return "Classify this document into one of the predefined categories."
    return "Describe this document."


def collate_fn(batch, processor, dataset_name):
    """Tokenize a batch of examples."""
    images = [ex["image"] for ex in batch]
    prompts = [build_prompt(ex, dataset_name) for ex in batch]

    inputs = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    inputs["labels"] = inputs["input_ids"].clone()
    return inputs


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a VLM with LoRA")
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()),
                        help="Model to fine-tune")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS.keys()),
                        help="Dataset to train on")
    parser.add_argument("--output_dir", required=True, help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Load model + processor
    model, processor = load_model_and_processor(args.model, load_in_4bit=args.load_in_4bit)

    # Load dataset
    dataset = get_dataset(args.dataset)
    train_ds = dataset.get("train", dataset)
    eval_ds = dataset.get("validation", dataset.get("test", None))

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch" if eval_ds else "no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=4,
        report_to="none",
        remove_unused_columns=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda batch: collate_fn(batch, processor, args.dataset),
    )

    print(f"\n🚀 Starting training: {args.model} on {args.dataset}")
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    print(f"\n✅ Done! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
