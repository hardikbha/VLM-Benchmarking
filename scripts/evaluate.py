"""
Evaluation script for fine-tuned VLMs.

Usage:
    python scripts/evaluate.py --model qwen2.5-7b --dataset funsd --checkpoint results/qwen_funsd
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.model_configs import MODEL_REGISTRY, load_model_and_processor

DATA_DIR = Path(__file__).parent.parent / "datasets" / "data"


def build_prompt(example, dataset_name: str, class_names=None) -> str:
    """Convert a dataset example into a text prompt (mirrors train.py)."""
    if dataset_name in ["docvqa", "textvqa"]:
        q = example.get("question", "")
        return f"Answer the question based on the image.\nQuestion: {q}\nAnswer:"
    elif dataset_name in ["funsd", "cord"]:
        return "Extract and structure all text fields from this document image."
    elif dataset_name in ["rvl_cdip", "tobacco3482"]:
        if class_names:
            return f"Classify this document. Answer with one of: {', '.join(class_names)}."
        return "Classify this document into one of the predefined categories."
    return "Describe this document."


def build_inputs(processor,
                 model_name,
                 example,
                 dataset_name,
                 class_names=None):
    image = example.get("image")
    prompt = build_prompt(example, dataset_name, class_names)
    messages = [{
        "role":
        "user",
        "content": [{
            "type": "image"
        }, {
            "type": "text",
            "text": prompt
        }],
    }]
    text = processor.apply_chat_template(messages,
                                         tokenize=False,
                                         add_generation_prompt=True)
    images_arg = [[image]] if model_name == "llama3.2-11b" else [image]
    return processor(text=[text],
                     images=images_arg,
                     return_tensors="pt",
                     padding=True)


def extract_reference(example, dataset_name, class_names=None):
    """Convert raw example to a clean reference string for metric comparison."""
    if dataset_name in ["rvl_cdip", "tobacco3482"]:
        lbl = example.get("label")
        if class_names and isinstance(lbl,
                                      int) and 0 <= lbl < len(class_names):
            return class_names[lbl].lower()
        return str(lbl).lower()

    if dataset_name in ["docvqa", "textvqa"]:
        ans = example.get("answers", "")
        if isinstance(ans, list):
            ans = [a for a in ans if a and str(a).strip()]
            return ans  # list of acceptable answers
        return [str(ans)]

    if dataset_name == "funsd":
        words = example.get("words", [])
        return " ".join(words) if isinstance(words, list) else str(words)

    if dataset_name == "cord":
        gt = example.get("ground_truth", "")
        try:
            parsed = json.loads(gt) if isinstance(gt, str) else gt
            return " ".join(_flatten_strings(parsed))
        except (json.JSONDecodeError, TypeError):
            return str(gt)

    return str(example.get("answers", example.get("label", "")))


def _flatten_strings(obj):
    """Recursively extract all string leaf values from a nested dict/list."""
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_flatten_strings(v))
    elif isinstance(obj, str):
        out.append(obj)
    elif obj is not None:
        out.append(str(obj))
    return out


def _normalize(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


class _CharTokenizer:
    """Char-level tokenizer for rouge_scorer — yields each character as a token."""

    def tokenize(self, text):
        return list(text.replace(" ", ""))


def compute_metrics(predictions, references, dataset_name):
    metrics = {}

    if dataset_name in ["docvqa", "textvqa"]:
        # references is list of lists (acceptable answers). Containment match.
        hits = 0
        for p, refs in zip(predictions, references):
            p_norm = _normalize(p)
            if any(_normalize(r) and _normalize(r) in p_norm for r in refs):
                hits += 1
        metrics["substring_match"] = hits / max(len(predictions), 1)

    elif dataset_name in ["rvl_cdip", "tobacco3482"]:
        # Strict accuracy: class-name substring containment
        hits = sum(1 for p, r in zip(predictions, references)
                   if r and _normalize(r) in _normalize(p))
        metrics["accuracy"] = hits / max(len(predictions), 1)
        # Soft score: char-level RougeL between prediction and class name —
        # gives partial credit so a model that outputs any text gets > 0
        from rouge_score import rouge_scorer
        char_scorer = rouge_scorer.RougeScorer(["rougeL"],
                                               use_stemmer=False,
                                               tokenizer=_CharTokenizer())
        char_scores = [
            char_scorer.score(_normalize(r), _normalize(p))["rougeL"].fmeasure
            for p, r in zip(predictions, references) if r
        ]
        metrics["char_rougeL"] = sum(char_scores) / max(len(char_scores), 1)

    else:
        # RougeL F1 for extraction tasks (FUNSD, CORD)
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [
            scorer.score(r, p)["rougeL"].fmeasure
            for p, r in zip(predictions, references)
        ]
        metrics["rougeL_f1"] = sum(scores) / max(len(scores), 1)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        required=True,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=500)
    args = parser.parse_args()

    base_model, processor = load_model_and_processor(args.model,
                                                     load_in_4bit=True,
                                                     apply_lora=False)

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

    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()

    ds = load_from_disk(str(DATA_DIR / args.dataset))
    # textvqa & docvqa "test" splits have no real answers — use validation
    if args.dataset in ["textvqa", "docvqa"]:
        split_ds = ds.get("validation", ds[list(ds.keys())[0]])
        used_split = "validation"
    else:
        split_ds = ds.get(args.split)
        if split_ds is None:
            split_ds = ds.get("validation", ds[list(ds.keys())[0]])
            used_split = "validation"
        else:
            used_split = args.split

    if args.max_samples and len(split_ds) > args.max_samples:
        split_ds = split_ds.select(range(args.max_samples))

    # Extract class names for classification datasets
    class_names = None
    if args.dataset in ["rvl_cdip", "tobacco3482"]:
        label_feat = split_ds.features.get("label")
        if hasattr(label_feat, "names"):
            class_names = label_feat.names

    predictions, references = [], []
    device = next(model.parameters()).device
    print(
        f"Evaluating {args.model} on {args.dataset} ({len(split_ds)} samples, split={used_split})"
    )

    for i, ex in enumerate(split_ds):
        if i % 50 == 0:
            print(f"  [{i}/{len(split_ds)}]")
        try:
            reference = extract_reference(ex, args.dataset, class_names)
            inputs = build_inputs(processor, args.model, ex, args.dataset,
                                  class_names)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            # Cast pixel_values to bfloat16 to match model dtype (Pixtral/LLaVA need this)
            if "pixel_values" in inputs and inputs[
                    "pixel_values"].dtype == torch.float32:
                inputs["pixel_values"] = inputs["pixel_values"].to(
                    torch.bfloat16)

            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=64)

            input_len = inputs["input_ids"].shape[-1]
            pred = processor.decode(output[0][input_len:],
                                    skip_special_tokens=True)
            predictions.append(pred)
            references.append(reference)

        except Exception as e:
            print(f"  [WARN] Sample {i} failed: {e}")
            predictions.append("")
            references.append([""] if args.dataset in
                              ["docvqa", "textvqa"] else "")

    metrics = compute_metrics(predictions, references, args.dataset)

    print("\nResults:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save eval + a few sample preds for sanity-checking
    sample_preds = []
    for i in range(min(5, len(predictions))):
        sample_preds.append({
            "pred": predictions[i][:200],
            "ref": str(references[i])[:200]
        })

    results_path = os.path.join(args.checkpoint, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(
            {
                "model": args.model,
                "dataset": args.dataset,
                "split": used_split,
                "num_samples": len(predictions),
                "metrics": metrics,
                "sample_predictions": sample_preds,
            },
            f,
            indent=2)
    print(f"\nSaved to {results_path}")


if __name__ == "__main__":
    main()
