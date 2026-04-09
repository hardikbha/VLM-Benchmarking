"""
Evaluation script for fine-tuned VLMs.

Usage:
    python scripts/evaluate.py --model qwen2.5-7b --dataset funsd --checkpoint results/qwen_funsd
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.model_configs import MODEL_REGISTRY, load_model_and_processor

DATA_DIR = Path(__file__).parent.parent / "datasets" / "data"


def compute_metrics(predictions, references, dataset_name):
    """Compute task-appropriate metrics."""
    from evaluate import load as eval_load

    metrics = {}

    if dataset_name in ["docvqa", "textvqa"]:
        # Exact match + ANLS for VQA tasks
        exact_matches = sum(p.strip().lower() == r.strip().lower()
                            for p, r in zip(predictions, references))
        metrics["exact_match"] = exact_matches / len(predictions)

    elif dataset_name in ["rvl_cdip", "tobacco3482"]:
        # Accuracy for classification
        correct = sum(p.strip().lower() == r.strip().lower()
                      for p, r in zip(predictions, references))
        metrics["accuracy"] = correct / len(predictions)

    else:
        # F1 / token overlap for extraction tasks (FUNSD, CORD)
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [scorer.score(r, p)["rougeL"].fmeasure
                  for p, r in zip(predictions, references)]
        metrics["rougeL_f1"] = sum(scores) / len(scores)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to saved LoRA checkpoint")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    # Load base model + LoRA weights
    base_model, processor = load_model_and_processor(args.model, load_in_4bit=True)
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()

    # Load dataset
    ds = load_from_disk(str(DATA_DIR / args.dataset))
    split_ds = ds.get(args.split, ds)
    if args.max_samples:
        split_ds = split_ds.select(range(args.max_samples))

    predictions, references = [], []

    print(f"Evaluating {args.model} on {args.dataset} ({len(split_ds)} samples)...")

    for ex in split_ds:
        image = ex.get("image")
        question = ex.get("question", "Describe this document.")
        reference = ex.get("answers", ex.get("label", ex.get("ground_truth", "")))
        if isinstance(reference, list):
            reference = reference[0]

        inputs = processor(
            text=question,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=128)

        pred = processor.decode(output[0], skip_special_tokens=True)
        predictions.append(pred)
        references.append(str(reference))

    metrics = compute_metrics(predictions, references, args.dataset)

    print("\n📊 Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save results
    results_path = os.path.join(args.checkpoint, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset,
                   "split": args.split, "metrics": metrics}, f, indent=2)
    print(f"\nSaved to {results_path}")


if __name__ == "__main__":
    main()
