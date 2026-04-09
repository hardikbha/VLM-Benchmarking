"""
Download all 6 benchmark datasets.
Usage: python datasets/download_datasets.py
"""

import os
from datasets import load_dataset
from huggingface_hub import snapshot_download

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


DATASETS = {
    "funsd": {
        "source": "huggingface",
        "hf_name": "nielsr/funsd",
        "description": "Form Understanding in Noisy Scanned Documents",
    },
    "cord": {
        "source": "huggingface",
        "hf_name": "naver-clova-ix/cord-v2",
        "description": "Consolidated Receipt Dataset",
    },
    "rvl_cdip": {
        "source": "huggingface",
        "hf_name": "rvl_cdip",
        "description": "RVL-CDIP Document Classification (400k images, 16 classes)",
    },
    "tobacco3482": {
        "source": "kaggle",
        "kaggle_dataset": "patrickaudriaz/tobacco3482jpg",
        "description": "Tobacco-3482 Document Classification",
        "manual_url": "https://www.kaggle.com/datasets/patrickaudriaz/tobacco3482jpg",
    },
    "docvqa": {
        "source": "huggingface",
        "hf_name": "HuggingFace/docvqa_v2",
        "description": "Document Visual Question Answering",
    },
    "textvqa": {
        "source": "huggingface",
        "hf_name": "facebook/textvqa",
        "description": "Scene-Text Visual Question Answering",
    },
}


def download_hf_dataset(name, hf_name, split="train"):
    save_path = os.path.join(DATA_DIR, name)
    if os.path.exists(save_path):
        print(f"  [SKIP] {name} already exists at {save_path}")
        return
    print(f"  Downloading {name} from HuggingFace ({hf_name})...")
    try:
        ds = load_dataset(hf_name)
        ds.save_to_disk(save_path)
        print(f"  ✅ {name} saved to {save_path}")
    except Exception as e:
        print(f"  ❌ Failed to download {name}: {e}")


def download_kaggle_dataset(name, kaggle_dataset):
    save_path = os.path.join(DATA_DIR, name)
    if os.path.exists(save_path):
        print(f"  [SKIP] {name} already exists at {save_path}")
        return
    print(f"  Downloading {name} from Kaggle ({kaggle_dataset})...")
    try:
        import kaggle
        os.makedirs(save_path, exist_ok=True)
        kaggle.api.dataset_download_files(kaggle_dataset, path=save_path, unzip=True)
        print(f"  ✅ {name} saved to {save_path}")
    except ImportError:
        print("  ❌ Kaggle API not installed. Run: pip install kaggle")
        print(f"     Then set up ~/.kaggle/kaggle.json with your API key.")
        print(f"     Or download manually from: https://www.kaggle.com/datasets/{kaggle_dataset}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        print(f"     Manual download: https://www.kaggle.com/datasets/{kaggle_dataset}")


def main():
    print("=" * 50)
    print(" Downloading all benchmark datasets")
    print("=" * 50)
    print(f" Saving to: {DATA_DIR}\n")

    for name, cfg in DATASETS.items():
        print(f"→ [{name.upper()}] {cfg['description']}")
        if cfg["source"] == "huggingface":
            download_hf_dataset(name, cfg["hf_name"])
        elif cfg["source"] == "kaggle":
            download_kaggle_dataset(name, cfg["kaggle_dataset"])
        print()

    print("=" * 50)
    print(" All downloads attempted.")
    print(" Check above for any ❌ failures.")
    print("=" * 50)


if __name__ == "__main__":
    main()
