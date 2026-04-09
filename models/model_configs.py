"""
Model loading + LoRA (PEFT) configuration for all 4 VLMs.
"""

from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
import torch

# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

MODEL_REGISTRY = {
    "qwen2.5-7b": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "hf_url": "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct",
        "processor_cls": "AutoProcessor",
        "model_cls": "Qwen2VLForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "llama3.2-11b": {
        "hf_id": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "hf_url": "https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct",
        "processor_cls": "AutoProcessor",
        "model_cls": "MllamaForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "requires_auth": True,  # Gated model — needs HF login
    },
    "pixtral-12b": {
        "hf_id": "mistralai/Pixtral-12B-2409",
        "hf_url": "https://huggingface.co/mistralai/Pixtral-12B-2409",
        "processor_cls": "AutoProcessor",
        "model_cls": "LlavaForConditionalGeneration",
        "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    },
    "llava1.5-7b": {
        "hf_id": "llava-hf/llava-1.5-7b-hf",
        "hf_url": "https://huggingface.co/llava-hf/llava-1.5-7b-hf",
        "processor_cls": "AutoProcessor",
        "model_cls": "LlavaForConditionalGeneration",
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


# ─────────────────────────────────────────────
# Model + Processor Loading
# ─────────────────────────────────────────────

def load_model_and_processor(model_name: str, load_in_4bit: bool = True):
    """
    Load a VLM with optional 4-bit quantization + LoRA adapter.

    Args:
        model_name: Key from MODEL_REGISTRY (e.g. 'qwen2.5-7b')
        load_in_4bit: Use bitsandbytes 4-bit quantization (saves VRAM)

    Returns:
        model, processor
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODEL_REGISTRY.keys())}")

    cfg = MODEL_REGISTRY[model_name]
    hf_id = cfg["hf_id"]
    print(f"Loading model: {hf_id}")

    # 4-bit quantization config
    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # Load processor
    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)

    # Load model (handle special cases per architecture)
    if cfg["model_cls"] == "Qwen2VLForConditionalGeneration":
        from transformers import Qwen2VLForConditionalGeneration
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            hf_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    elif cfg["model_cls"] == "MllamaForConditionalGeneration":
        from transformers import MllamaForConditionalGeneration
        model = MllamaForConditionalGeneration.from_pretrained(
            hf_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    else:
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            hf_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

    # Apply LoRA
    lora_config = get_lora_config(model_name)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, processor
