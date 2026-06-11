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
    "funsd": lambda: load_from_disk(str(DATA_DIR / "funsd")),
    "cord": lambda: load_from_disk(str(DATA_DIR / "cord")),
    "rvl_cdip": lambda: load_from_disk(str(DATA_DIR / "rvl_cdip")),
    "tobacco3482": lambda: load_from_disk(str(DATA_DIR / "tobacco3482")),
    "docvqa": lambda: load_from_disk(str(DATA_DIR / "docvqa")),
    "textvqa": lambda: load_from_disk(str(DATA_DIR / "textvqa")),
}


def get_dataset(dataset_name: str):
    if dataset_name not in DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Choose from: {list(DATASET_LOADERS.keys())}"
        )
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


def collate_fn(batch, processor, dataset_name, model_name):
    """
    Tokenize a batch of examples.
    Uses apply_chat_template to correctly embed model-specific image tokens.
    Handles per-model quirks:
      - Llama 3.2: images must be a nested list [[img], [img], ...]
      - Pixtral: pad_token set to eos_token in model_configs
    """
    images = [ex["image"] for ex in batch]
    prompts = [build_prompt(ex, dataset_name) for ex in batch]

    # Build chat-template text with image placeholder per example
    texts = []
    for prompt in prompts:
        messages = [{
            "role":
            "user",
            "content": [
                {
                    "type": "image"
                },
                {
                    "type": "text",
                    "text": prompt
                },
            ]
        }]
        texts.append(
            processor.apply_chat_template(messages,
                                          tokenize=False,
                                          add_generation_prompt=True))

    # Llama 3.2 requires images as a nested list (one sub-list per sample)
    if model_name == "llama3.2-11b":
        images_arg = [[img] for img in images]
    else:
        images_arg = images

    inputs = processor(
        text=texts,
        images=images_arg,
        return_tensors="pt",
        padding=True,
        truncation=
        False,  # Don't truncate: document image tokens can be ~1000/image
    )
    # Mask padding positions with -100 so they're excluded from cross-entropy loss.
    labels = inputs["input_ids"].clone()
    if "attention_mask" in inputs:
        labels[inputs["attention_mask"] == 0] = -100

    # Llama 3.2 (Mllama): also mask image placeholder tokens in labels.
    # The processor embeds <|image|> tokens (ID 128256) in input_ids for cross-attention
    # positioning; including them in the LM loss causes a device-side assert.
    if model_name == "llama3.2-11b" and hasattr(processor, "tokenizer"):
        img_tok_id = processor.tokenizer.convert_tokens_to_ids("<|image|>")
        if img_tok_id is not None and img_tok_id != processor.tokenizer.unk_token_id:
            labels[labels == img_tok_id] = -100

    inputs["labels"] = labels
    return inputs


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a VLM with LoRA")
    parser.add_argument("--model",
                        required=True,
                        choices=list(MODEL_REGISTRY.keys()),
                        help="Model to fine-tune")
    parser.add_argument("--dataset",
                        required=True,
                        choices=list(DATASET_LOADERS.keys()),
                        help="Dataset to train on")
    parser.add_argument("--output_dir",
                        required=True,
                        help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="Cap training at this many steps (-1 = no cap, run full epochs)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Load model + processor
    model, processor = load_model_and_processor(args.model,
                                                load_in_4bit=args.load_in_4bit)

    # Llama 3.2 fix: with bitsandbytes 4-bit quantization, model.dtype returns the
    # quantized weight dtype (non-float), causing torch.finfo(self.dtype).min to fail
    # in _prepare_cross_attention_mask. Monkey-patch to always use bfloat16.
    if args.model == "llama3.2-11b":
        import transformers.models.mllama.modeling_mllama as _mllama_mod
        _orig_prep = _mllama_mod._prepare_cross_attention_mask

        def _patched_prep(cross_attention_mask, num_vision_tokens, dtype):
            if not (isinstance(dtype, torch.dtype)
                    and dtype.is_floating_point):
                dtype = torch.bfloat16
            return _orig_prep(cross_attention_mask, num_vision_tokens, dtype)

        _mllama_mod._prepare_cross_attention_mask = _patched_prep
        print("[INFO] Applied dtype fix for Llama 3.2 cross-attention mask")

    # Load dataset
    dataset = get_dataset(args.dataset)
    # Use "train" if available; fall back to "validation" (e.g. DocVQA has no train split)
    if "train" in dataset:
        train_ds = dataset["train"]
    elif "validation" in dataset:
        train_ds = dataset["validation"]
    else:
        train_ds = dataset[list(dataset.keys())[0]]
    eval_ds = dataset.get("test", None)

    # Training arguments
    # max_steps overrides num_train_epochs when > 0 (used to cap large datasets)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,  # -1 = ignored; >0 caps total steps
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="steps" if args.max_steps > 0 else "epoch",
        save_steps=args.max_steps if args.max_steps > 0 else 500,
        eval_strategy="no",  # skip mid-run eval to save time
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=2,
        report_to="none",
        remove_unused_columns=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda batch: collate_fn(batch, processor, args.dataset,
                                               args.model),
    )

    print(f"\n🚀 Starting training: {args.model} on {args.dataset}")
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    print(f"\n✅ Done! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
