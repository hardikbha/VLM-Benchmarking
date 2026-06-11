"""
Evaluation script for fine-tuned VLMs — v2 (user-supplied metric design,
pipeline bugs from v1 fixed).

Metric design unchanged from user spec:
  FUNSD / CORD:        CER, WER, OCR Baseline, Vision Gain, CI, Latency, Tokens, Peak GPU
  RVL-CDIP / Tobacco:  Classification Accuracy, mAP, mAP@10
  DocVQA / TextVQA:    Primary Metric, EM, ANLS, Accuracy, OCR Baseline, Vision Gain, CI, Latency, Peak GPU

Pipeline fixes merged from v1 (otherwise predictions are empty/wrong):
  1. apply_chat_template + per-model image placeholder         (else "tokens: 0, features N" mismatch)
  2. Slice off input tokens before decoding output             (else preds contain the prompt)
  3. apply_lora=False on base model + PeftModel.from_pretrained (else adapter never loads)
  4. Cast pixel_values to bfloat16                             (Pixtral fails without this)
  5. torch.finfo dtype patch for Llama 3.2 Mllama              (4-bit quant + Mllama crashes without this)
  6. Llama image-token placeholder masking in build_inputs     (nested images list)
  7. textvqa / docvqa use validation split                     (test split has placeholder labels)
"""

import argparse
import csv
import json
import os
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.model_configs import MODEL_REGISTRY, load_model_and_processor

DATA_DIR = Path(__file__).parent.parent / "datasets" / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
ALL_RESULTS_CSV = RESULTS_DIR / "all_results.csv"

# ─────────────────────────────────────────────────────────────────
# Text Normalisation
# ─────────────────────────────────────────────────────────────────


def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


# ─────────────────────────────────────────────────────────────────
# CER / WER
# ─────────────────────────────────────────────────────────────────


def _edit_distance(a: list, b: list) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        new_dp = [i + 1]
        for j, cb in enumerate(b):
            new_dp.append(min(dp[j + 1] + 1, new_dp[j] + 1,
                              dp[j] + (ca != cb)))
        dp = new_dp
    return dp[-1]


def character_error_rate(prediction: str, reference: str) -> float:
    pred_chars = list(_normalise(prediction))
    ref_chars = list(_normalise(reference))
    if not ref_chars:
        return 0.0
    return _edit_distance(pred_chars, ref_chars) / len(ref_chars)


def word_error_rate(prediction: str, reference: str) -> float:
    pred_words = _normalise(prediction).split()
    ref_words = _normalise(reference).split()
    if not ref_words:
        return 0.0
    return _edit_distance(pred_words, ref_words) / len(ref_words)


# ─────────────────────────────────────────────────────────────────
# ANLS / VQA Token F1
# ─────────────────────────────────────────────────────────────────


def _levenshtein(s1: str, s2: str) -> int:
    if s1 == s2: return 0
    if not s1: return len(s2)
    if not s2: return len(s1)
    dp = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        new_dp = [i + 1]
        for j, c2 in enumerate(s2):
            new_dp.append(min(dp[j + 1] + 1, new_dp[j] + 1,
                              dp[j] + (c1 != c2)))
        dp = new_dp
    return dp[-1]


def anls_score(prediction: str,
               ground_truths: list,
               threshold: float = 0.5) -> float:
    pred = _normalise(prediction)
    best = 0.0
    for gt in ground_truths:
        gt = _normalise(gt)
        max_len = max(len(pred), len(gt))
        nls = 1.0 if max_len == 0 else 1.0 - _levenshtein(pred, gt) / max_len
        best = max(best, nls)
    return best if best >= threshold else 0.0


def vqa_token_f1(prediction: str, ground_truths: list) -> float:
    pred_tokens = Counter(_normalise(prediction).split())
    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = Counter(_normalise(gt).split())
        common = sum((pred_tokens & gt_tokens).values())
        if common == 0:
            continue
        p = common / sum(pred_tokens.values())
        r = common / sum(gt_tokens.values())
        best_f1 = max(best_f1, 2 * p * r / (p + r))
    return best_f1


# ─────────────────────────────────────────────────────────────────
# OCR Baseline & Vision Gain
# ─────────────────────────────────────────────────────────────────


def ocr_baseline_metric(predictions, references, dataset_name):
    if dataset_name in ("funsd", "cord"):
        return float(
            np.mean([
                character_error_rate(p, r)
                for p, r in zip(predictions, references)
            ]))
    return float(
        np.mean([
            anls_score(p, r if isinstance(r, list) else [r])
            for p, r in zip(predictions, references)
        ]))


def vision_gain(model_metric: float, ocr_baseline: float) -> float:
    return model_metric - ocr_baseline


# ─────────────────────────────────────────────────────────────────
# Confidence Interval
# ─────────────────────────────────────────────────────────────────


def bootstrap_ci(scores, n_resamples=1000, ci=0.95):
    scores = np.array(scores)
    if len(scores) == 0: return 0.0, 0.0
    means = [
        np.mean(np.random.choice(scores, size=len(scores), replace=True))
        for _ in range(n_resamples)
    ]
    alpha = (1 - ci) / 2
    return float(np.quantile(means,
                             alpha)), float(np.quantile(means, 1 - alpha))


# ─────────────────────────────────────────────────────────────────
# Classification: Accuracy + mAP + mAP@10
# ─────────────────────────────────────────────────────────────────


def classification_metrics(predictions, references, logits_or_scores=None):
    classes = sorted(set(_normalise(r) for r in references))
    class_results = defaultdict(list)
    correct = 0
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        p = _normalise(pred)
        r = _normalise(ref)
        # Use substring containment for accuracy (model may add prefix like "The document is")
        correct += int(r in p)
        for cls in classes:
            score = (logits_or_scores[i].get(cls, 0.0) if logits_or_scores else
                     (1.0 if cls in p else 0.0))
            class_results[cls].append((score, int(r == cls)))

    def average_precision(results, k=None):
        results = sorted(results, key=lambda x: -x[0])
        if k: results = results[:k]
        hits, ap = 0, 0.0
        for rank, (_, rel) in enumerate(results, 1):
            if rel:
                hits += 1
                ap += hits / rank
        total_relevant = sum(r for _, r in results)
        return ap / total_relevant if total_relevant else 0.0

    ap_scores = [average_precision(class_results[c]) for c in classes]
    ap10_scores = [average_precision(class_results[c], k=10) for c in classes]
    return {
        "Classification_Accuracy": correct / max(len(predictions), 1),
        "mAP": float(np.mean(ap_scores)) if ap_scores else 0.0,
        "mAP@10": float(np.mean(ap10_scores)) if ap10_scores else 0.0,
    }


# ─────────────────────────────────────────────────────────────────
# GPU & Metric Dispatcher
# ─────────────────────────────────────────────────────────────────


def get_peak_gpu_gb():
    return torch.cuda.max_memory_allocated() / (
        1024**3) if torch.cuda.is_available() else 0.0


def compute_metrics(predictions,
                    references,
                    dataset_name,
                    per_sample_scores=None,
                    latencies=None,
                    tokens_generated=None):
    latencies = latencies or []
    tokens_generated = tokens_generated or []
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    peak_gpu = get_peak_gpu_gb()

    if dataset_name in ("funsd", "cord"):
        flat_refs = [r[0] if isinstance(r, list) else r for r in references]
        per_cer = [
            character_error_rate(p, r) for p, r in zip(predictions, flat_refs)
        ]
        per_wer = [
            word_error_rate(p, r) for p, r in zip(predictions, flat_refs)
        ]
        mean_cer = float(np.mean(per_cer))
        mean_wer = float(np.mean(per_wer))
        ocr_base = ocr_baseline_metric(predictions, flat_refs, dataset_name)
        ci_lo, ci_hi = bootstrap_ci(per_cer)
        return {
            "CER":
            mean_cer,
            "WER":
            mean_wer,
            "OCR_Baseline_Metric":
            ocr_base,
            "Vision_Gain":
            vision_gain(mean_cer, ocr_base),
            "CI_Lower":
            ci_lo,
            "CI_Upper":
            ci_hi,
            "Avg_Latency_sec":
            avg_latency,
            "Tokens_Generated":
            float(np.mean(tokens_generated)) if tokens_generated else 0.0,
            "Peak_GPU_GB":
            peak_gpu,
        }

    elif dataset_name in ("rvl_cdip", "tobacco3482"):
        flat_refs = [r[0] if isinstance(r, list) else r for r in references]
        m = classification_metrics(predictions, flat_refs, per_sample_scores)
        m["Avg_Latency_sec"] = avg_latency
        m["Peak_GPU_GB"] = peak_gpu
        return m

    elif dataset_name in ("docvqa", "textvqa"):
        anls_scores, f1_scores, exact_scores = [], [], []
        for pred, refs in zip(predictions, references):
            if isinstance(refs, str): refs = [refs]
            anls_scores.append(anls_score(pred, refs))
            f1_scores.append(vqa_token_f1(pred, refs))
            exact_scores.append(
                int(any(_normalise(pred) == _normalise(r) for r in refs)))
        mean_anls = float(np.mean(anls_scores))
        mean_f1 = float(np.mean(f1_scores))
        primary = mean_anls if dataset_name == "docvqa" else mean_f1
        flat_refs = [
            r[0] if isinstance(r, list) and r else
            (r if isinstance(r, str) else "") for r in references
        ]
        ocr_base = ocr_baseline_metric(predictions, flat_refs, dataset_name)
        ci_lo, ci_hi = bootstrap_ci(anls_scores)
        return {
            "Primary_Metric": primary,
            "Exact_Match": float(np.mean(exact_scores)),
            "ANLS": mean_anls,
            "Accuracy": float(np.mean([int(s > 0) for s in anls_scores])),
            "OCR_Baseline_Metric": ocr_base,
            "Vision_Gain": vision_gain(primary, ocr_base),
            "CI_Lower": ci_lo,
            "CI_Upper": ci_hi,
            "Avg_Latency_sec": avg_latency,
            "Peak_GPU_GB": peak_gpu,
        }
    raise ValueError(f"Unknown dataset '{dataset_name}'.")


# ─────────────────────────────────────────────────────────────────
# Reference extraction + prompt building (FIX 1 + FIX 7)
# ─────────────────────────────────────────────────────────────────


def build_prompt(example, dataset_name, class_names=None):
    if dataset_name in ("docvqa", "textvqa"):
        q = example.get("question", "")
        return f"Answer the question based on the image.\nQuestion: {q}\nAnswer:"
    if dataset_name in ("funsd", "cord"):
        return "Extract and structure all text fields from this document image."
    if dataset_name in ("rvl_cdip", "tobacco3482"):
        if class_names:
            return f"Classify this document. Answer with one of: {', '.join(class_names)}."
        return "Classify this document into one of the predefined categories."
    return "Describe this document."


def build_inputs(processor,
                 model_name,
                 example,
                 dataset_name,
                 class_names=None):
    """FIX 1: apply_chat_template with {type:image} placeholder so vision tokens align."""
    image = example.get("image")
    prompt = build_prompt(example, dataset_name, class_names)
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
    text = processor.apply_chat_template(messages,
                                         tokenize=False,
                                         add_generation_prompt=True)
    # FIX 6: Llama 3.2 needs nested image list
    images_arg = [[image]] if model_name == "llama3.2-11b" else [image]
    return processor(text=[text],
                     images=images_arg,
                     return_tensors="pt",
                     padding=True)


def _flatten_strings(obj):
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


def extract_reference(example, dataset_name, class_names=None):
    """Convert raw example to clean reference for metric comparison."""
    if dataset_name in ("rvl_cdip", "tobacco3482"):
        lbl = example.get("label")
        if class_names and isinstance(lbl,
                                      int) and 0 <= lbl < len(class_names):
            return class_names[lbl].lower()
        return str(lbl).lower()
    if dataset_name in ("docvqa", "textvqa"):
        ans = example.get("answers", "")
        if isinstance(ans, list):
            return [a for a in ans if a and str(a).strip()]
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


# ─────────────────────────────────────────────────────────────────
# CSV writer (matches user's spec)
# ─────────────────────────────────────────────────────────────────

ALL_COLUMNS = [
    "model",
    "dataset",
    "CER",
    "WER",
    "Classification_Accuracy",
    "mAP",
    "mAP@10",
    "Primary_Metric",
    "Exact_Match",
    "ANLS",
    "Accuracy",
    "OCR_Baseline_Metric",
    "Vision_Gain",
    "CI_Lower",
    "CI_Upper",
    "Avg_Latency_sec",
    "Tokens_Generated",
    "Peak_GPU_GB",
]


def append_to_csv(model, dataset, metrics):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not ALL_RESULTS_CSV.exists()
    with open(ALL_RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f,
                                fieldnames=ALL_COLUMNS,
                                extrasaction="ignore")
        if write_header: writer.writeheader()
        row = {"model": model, "dataset": dataset}
        row.update(metrics)
        for col in ALL_COLUMNS:
            row.setdefault(col, "")
        writer.writerow(row)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",
                        required=True,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--dataset",
                        required=True,
                        choices=[
                            "funsd", "cord", "docvqa", "textvqa", "rvl_cdip",
                            "tobacco3482"
                        ])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=300)
    args = parser.parse_args()

    # FIX 3: load BASE model (apply_lora=False), then PeftModel.from_pretrained wraps it once.
    base_model, processor = load_model_and_processor(args.model,
                                                     load_in_4bit=True,
                                                     apply_lora=False)

    # FIX 5: Llama 3.2 4-bit quantized model.dtype is non-float → torch.finfo crashes.
    if args.model == "llama3.2-11b":
        import transformers.models.mllama.modeling_mllama as _mllama_mod
        _orig_prep = _mllama_mod._prepare_cross_attention_mask

        def _patched_prep(cross_attention_mask, num_vision_tokens, dtype):
            if not (isinstance(dtype, torch.dtype)
                    and dtype.is_floating_point):
                dtype = torch.bfloat16
            return _orig_prep(cross_attention_mask, num_vision_tokens, dtype)

        _mllama_mod._prepare_cross_attention_mask = _patched_prep

    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()

    ds = load_from_disk(str(DATA_DIR / args.dataset))
    # FIX 7: textvqa & docvqa test splits have placeholder labels — use validation
    if args.dataset in ("textvqa", "docvqa"):
        split_ds = ds.get("validation", ds[list(ds.keys())[0]])
    else:
        split_ds = ds.get(args.split) or ds.get("validation") or ds[list(
            ds.keys())[0]]
    if args.max_samples and len(split_ds) > args.max_samples:
        split_ds = split_ds.select(range(args.max_samples))

    class_names = None
    if args.dataset in ("rvl_cdip", "tobacco3482"):
        label_feat = split_ds.features.get("label")
        if hasattr(label_feat, "names"):
            class_names = label_feat.names

    predictions, references, latencies, tokens_generated = [], [], [], []
    device = next(model.parameters()).device

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(
        f"Evaluating {args.model} on {args.dataset} ({len(split_ds)} samples)")

    for i, ex in enumerate(split_ds):
        if i % 50 == 0: print(f"  [{i}/{len(split_ds)}]")
        try:
            reference = extract_reference(ex, args.dataset, class_names)
            inputs = build_inputs(processor, args.model, ex, args.dataset,
                                  class_names)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            # FIX 4: Pixtral needs pixel_values in bfloat16
            if "pixel_values" in inputs and inputs[
                    "pixel_values"].dtype == torch.float32:
                inputs["pixel_values"] = inputs["pixel_values"].to(
                    torch.bfloat16)

            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=128)
            latencies.append(time.perf_counter() - t0)
            tokens_generated.append(output.shape[-1] -
                                    inputs["input_ids"].shape[-1])

            # FIX 2: slice off input tokens before decoding
            input_len = inputs["input_ids"].shape[-1]
            pred = processor.decode(output[0][input_len:],
                                    skip_special_tokens=True)
            predictions.append(pred)
            references.append(reference)
        except Exception as e:
            print(f"  [WARN] Sample {i} failed: {e}")
            predictions.append("")
            references.append([""] if args.dataset in ("docvqa",
                                                       "textvqa") else "")

    metrics = compute_metrics(
        predictions,
        references,
        args.dataset,
        latencies=latencies,
        tokens_generated=tokens_generated,
    )

    print(f"\nResults ({args.dataset}):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    append_to_csv(args.model, args.dataset, metrics)

    # Also save per-experiment JSON with sample predictions for sanity-check
    sample_preds = [{
        "pred": predictions[i][:200],
        "ref": str(references[i])[:200]
    } for i in range(min(5, len(predictions)))]
    with open(os.path.join(args.checkpoint, "eval_v2_results.json"), "w") as f:
        json.dump(
            {
                "model": args.model,
                "dataset": args.dataset,
                "num_samples": len(predictions),
                "metrics": metrics,
                "sample_predictions": sample_preds,
            },
            f,
            indent=2,
            default=str)


if __name__ == "__main__":
    main()
