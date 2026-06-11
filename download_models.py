"""
Download all 4 VLM models to the HuggingFace local cache.
Run this on the login node (internet required) before submitting PBS jobs.
"""
from huggingface_hub import snapshot_download
import sys

models = [
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "meta-llama/Llama-3.2-11B-Vision-Instruct",  # gated - requires HF login
    "mistralai/Pixtral-12B-2409",
    "llava-hf/llava-1.5-7b-hf",
]

for model_id in models:
    print(f"\n{'='*60}")
    print(f"Downloading: {model_id}")
    print(f"{'='*60}")
    sys.stdout.flush()
    try:
        path = snapshot_download(repo_id=model_id)
        print(f"Saved to: {path}")
    except Exception as e:
        print(f"ERROR downloading {model_id}: {e}")
        print("Continuing with next model...")
    sys.stdout.flush()

print("\nAll downloads complete. Models cached in ~/.cache/huggingface/hub/")
