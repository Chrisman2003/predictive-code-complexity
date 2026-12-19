import torch
from peft import LoraConfig
from peft import inject_adapter_in_model
from peft import prepare_model_for_kbit_training
from transformers import AutoModel
from transformers import BitsAndBytesConfig


ADAPTER_STRATEGIES = ("lora", "qlora")
ADAPTER_PARAM_TAG = "lora_" # Substring PEFT puts into every LoRA parameter name
UNUSED_BACKBONE_MODULES = r"(.*\.)?pooler(\..*)?" # HF pooler head: unused, since pooling runs on last_hidden_state


def is_adapter_fine_tuning(fine_tuning):
    """Checks whether a fine-tuning mode trains low-rank adapters instead of backbone weights.

    Args:
        fine_tuning (str): Fine-tuning mode from the TrainingConfig.

    Returns:
        bool: True for 'lora' and 'qlora', False otherwise.
    """
    return fine_tuning in ADAPTER_STRATEGIES


def is_adapter_param(name):
    """Checks whether a parameter or state-dict key belongs to a LoRA adapter.

    Args:
        name (str): Fully qualified parameter name or state-dict key.

    Returns:
        bool: True if the name refers to a LoRA adapter weight.
    """
    return ADAPTER_PARAM_TAG in name


def load_pretrained_backbone(model_name, config, fine_tuning):
    """Loads the pretrained Hugging Face backbone, quantized to 4-bit NF4 for QLoRA.

    QLoRA places the quantized backbone directly onto the active CUDA device, since 4-bit weights
    are created during loading and cannot be quantized on the CPU first.

    Args:
        model_name (str): Hugging Face model identifier.
        config (PretrainedConfig): Backbone configuration.
        fine_tuning (str): Fine-tuning mode from the TrainingConfig.

    Returns:
        PreTrainedModel: The loaded backbone.

    Raises:
        RuntimeError: If QLoRA is requested without an available CUDA device.
    """
    if fine_tuning != "qlora":
        return AutoModel.from_pretrained(model_name, config=config)
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU (bitsandbytes 4-bit quantization).")
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    return AutoModel.from_pretrained(
        model_name,
        config=config,
        quantization_config=quant_cfg,
        device_map={"": torch.cuda.current_device()}, # Rank-local GPU (set by setup_distributed)
    )


def add_lora_adapters(backbone, train_cfg):
    """Injects trainable LoRA adapters into the backbone while keeping its original weights frozen.

    Quantized backbones are first prepared for k-bit training (fp32 norms, gradient checkpointing).
    The adapters are inserted in place, so the backbone keeps its original class and module layout.

    Args:
        backbone (PreTrainedModel): Loaded Hugging Face backbone.
        train_cfg (TrainingConfig): Supplies LoRA rank, alpha, dropout and target modules.

    Returns:
        PreTrainedModel: The same backbone with LoRA layers injected.
    """
    if getattr(backbone, "hf_quantizer", None) is not None:
        backbone = prepare_model_for_kbit_training(
            backbone,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, # Reentrant checkpointing breaks DDP
        )
    targets = train_cfg.lora_target_modules
    if isinstance(targets, (list, tuple)) and list(targets) == ["all-linear"]:
        targets = "all-linear" # PEFT only recognizes the shorthand as a plain string
    lora_cfg = LoraConfig(
        r=train_cfg.lora_r,
        lora_alpha=train_cfg.lora_alpha,
        lora_dropout=train_cfg.lora_dropout,
        target_modules=targets,
        exclude_modules=UNUSED_BACKBONE_MODULES,
        bias="none",
    )
    return inject_adapter_in_model(lora_cfg, backbone)
