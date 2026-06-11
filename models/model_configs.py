"""
Model loading + LoRA (PEFT) configuration for all 4 VLMs.
All models loaded from local HF cache snapshots — no network calls.
"""

import os
from pathlib import Path
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoProcessor, BitsAndBytesConfig
import torch

HF_CACHE = Path(
    os.environ.get("HF_HOME",
                   Path.home() / ".cache" / "huggingface")) / "hub"

# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

MODEL_REGISTRY = {
    "qwen2.5-7b": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "cache_dir": "models--Qwen--Qwen2.5-VL-7B-Instruct",
        "model_cls": "Qwen2_5_VLForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "llama3.2-11b": {
        "hf_id": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "cache_dir": "models--meta-llama--Llama-3.2-11B-Vision-Instruct",
        "model_cls": "MllamaForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "pixtral-12b": {
        # Use the HF-transformers-compatible community port (not original mistralai format)
        "hf_id": "mistral-community/pixtral-12b",
        "cache_dir": "models--mistral-community--pixtral-12b",
        "model_cls": "LlavaForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "llava1.5-7b": {
        "hf_id": "llava-hf/llava-1.5-7b-hf",
        "cache_dir": "models--llava-hf--llava-1.5-7b-hf",
        "model_cls": "LlavaForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "qwen3-vl-8b": {
        "hf_id": "Qwen/Qwen3-VL-8B-Instruct",
        "cache_dir": "models--Qwen--Qwen3-VL-8B-Instruct",
        "model_cls": "Qwen3VLForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
}

# ─────────────────────────────────────────────
# LoRA Configuration (shared defaults)
# ─────────────────────────────────────────────

DEFAULT_LORA_CONFIG = dict(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)


def get_lora_config(model_name: str) -> LoraConfig:
    cfg = MODEL_REGISTRY[model_name]
    return LoraConfig(
        **DEFAULT_LORA_CONFIG,
        target_modules=cfg["lora_target_modules"],
    )


def _get_local_path(model_name: str) -> str:
    """
    Return the local snapshot path for a model, falling back to hf_id if not found.
    This avoids any HF hub HTTP requests when the model is already cached.
    """
    cfg = MODEL_REGISTRY[model_name]
    snap_dir = HF_CACHE / cfg["cache_dir"] / "snapshots"
    if snap_dir.exists():
        snaps = sorted(snap_dir.iterdir())
        if snaps:
            local = str(snaps[-1])
            print(f"[INFO] Loading {model_name} from local path: {local}")
            return local
    # Fallback: let transformers resolve from hf_id (requires internet or cache)
    print(
        f"[WARN] No local snapshot found for {model_name}, falling back to hf_id"
    )
    return cfg["hf_id"]


# ─────────────────────────────────────────────
# Model + Processor Loading
# ─────────────────────────────────────────────


def load_model_and_processor(model_name: str,
                             load_in_4bit: bool = True,
                             apply_lora: bool = True):
    """
    Load a VLM with optional 4-bit quantization + LoRA adapter.
    Uses local snapshot path to bypass HF hub entirely.

    Args:
        model_name: Key from MODEL_REGISTRY (e.g. 'qwen2.5-7b')
        load_in_4bit: Use bitsandbytes 4-bit quantization (saves VRAM)

    Returns:
        model, processor
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )

    cfg = MODEL_REGISTRY[model_name]
    local_path = _get_local_path(model_name)
    print(f"Loading model: {model_name} → {local_path}")

    # 4-bit quantization config
    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # Load processor from local path
    processor = AutoProcessor.from_pretrained(local_path,
                                              trust_remote_code=True)

    # Pixtral tokenizer has no pad token — set it to eos_token
    if hasattr(processor,
               "tokenizer") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    # Load model (handle special cases per architecture)
    common_kwargs = dict(
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )

    if cfg["model_cls"] == "Qwen2_5_VLForConditionalGeneration":
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            local_path, trust_remote_code=True, **common_kwargs)
    elif cfg["model_cls"] == "Qwen3VLForConditionalGeneration":
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            local_path, trust_remote_code=True, **common_kwargs)
    elif cfg["model_cls"] == "MllamaForConditionalGeneration":
        from transformers import MllamaForConditionalGeneration
        # Llama 3.2 Vision uses cross-attention for images — device_map="auto"
        # across multiple GPUs causes device mismatch. Pin to single GPU.
        llama_kwargs = {**common_kwargs, "device_map": {"": 0}}
        model = MllamaForConditionalGeneration.from_pretrained(
            local_path, **llama_kwargs)
    else:
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            local_path, **common_kwargs)

    # Apply LoRA (skip during eval — PeftModel.from_pretrained loads adapter instead)
    if apply_lora:
        lora_config = get_lora_config(model_name)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, processor
