import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, PretrainedConfig
from typing import List, Dict, Any, Optional
from src.pipelines.transformer_pipeline.config import ModelConfig, TrainingConfig
from src.pipelines.transformer_pipeline.models.adapters import is_adapter_fine_tune, is_adapter_param, load_pretrained_backbone, add_lora_adapters
from src.pipelines.transformer_pipeline.models.heads import build_mlp_head
from src.pipelines.transformer_pipeline.models.pooling import SequencePooler

"""GENERAL INFORMATION
- Encoder-Only Backbones: All Pooling Strategies view entire sequence (due to bidirectional nature)
- Decoder-Only Backbones: Only "EOS" (End Of Sequence) Pooling views entire sequence (due to autoregressive nature)
---> Must incorporate last token as well for some view of the entire sequence
- MULTIPLE LOSS FUNCTIONS: Coral-Ordinal Loss, Cross-Entropy Loss, MSE Loss (Standard Regression)
"""
GENERATIVE_MODEL_TYPES = {
    "gpt2", "gpt_neo", "gptj", "gpt_neox", "llama", "mistral",
    "qwen2", "qwen3", "phi", "phi3", "gemma", "gemma2",
}


class TransformerArchitecture(nn.Module):
    """
    Transformer backbone with Pooling and Ordinal Head.
    Supports Partial Freezing, LoRA / QLoRA adapters and Layer-wise LR Decay.
    """
    def __init__(
        self, 
        model_cfg : ModelConfig,
        train_cfg: TrainingConfig,
        pretrained: bool = True,
        config: Optional[PretrainedConfig] = None,
    ):
        super().__init__()
        # 1. Immutable Model Properties
        self.model_name = model_cfg.model_name
        self.num_classes = model_cfg.num_classes
        self.config = config if config is not None else AutoConfig.from_pretrained(self.model_name)
        # 2. Tunable Hyperparameters
        self.dropout_prob = train_cfg.dropout_prob
        self.mlp_head_depth = train_cfg.mlp_head_depth
        self.mlp_head_width = train_cfg.mlp_head_width 
        self.activation_fn = train_cfg.activation_fn
        self.pooling = train_cfg.pooling
        self.weight_decay = train_cfg.weight_decay
        self.backbone_lr = train_cfg.backbone_lr
        self.head_lr = train_cfg.head_lr
        self.llrd_factor = train_cfg.llrd_factor
        self.fine_tune = train_cfg.fine_tune
        self.unfreeze_layers_from = train_cfg.unfreeze_layers_from
        self.head_type = train_cfg.head_type
        self.target_transform = train_cfg.target_transform
        self.bf16 = train_cfg.bf16
        if self.bf16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise RuntimeError("--bf16 requires a GPU with bfloat16 support (Ampere or newer).")

        if pretrained and config is None:
            self.backbone = load_pretrained_backbone(self.model_name, self.config, self.fine_tune)
        else:  # random init: used when restoring a full checkpoint and in offline tests
            self.backbone = AutoModel.from_config(self.config)
        if self.uses_adapters:
            self.backbone = add_lora_adapters(self.backbone, train_cfg)
        if train_cfg.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}) # Reentrant breaks DDP

        d_model = self.config.hidden_size
        self.pooler = SequencePooler(self.pooling, d_model, dropout=self.dropout_prob)
        self.head = build_mlp_head(
            d_model,
            self.mlp_head_width,
            self.activation_fn,
            self.dropout_prob,
            self.num_classes,
            head_type=self.head_type,
            depth=self.mlp_head_depth,
        )

    # ------------------------------------------------------------------ config
    @property
    def uses_adapters(self):
        """True when the backbone stays frozen and only LoRA / QLoRA adapters are trained."""
        return is_adapter_fine_tune(self.fine_tune)

    def trim_state_dict(self, state_dict):
        """Reduces a full state dictionary to the weights that must be saved for this model.

        Adapter runs keep only the LoRA adapters, pooler and head, because the frozen backbone is
        reloaded from Hugging Face when the checkpoint is restored. Other runs keep everything.

        Args:
            state_dict (Dict[str, torch.Tensor]): Full model state dictionary.

        Returns:
            Dict[str, torch.Tensor]: The state dictionary to serialize.
        """
        if not self.uses_adapters:
            return state_dict
        return {k: v for k, v in state_dict.items() if is_adapter_param(k) or k.startswith(("pooler.", "head."))}

    def get_init_config(self) -> Dict[str, Any]:
        """Retrieves the architectural configuration required to reconstruct the model.

        Extracts the core hyperparameters and structural decisions used during instantiation. This dictionary is serialized directly into PyTorch checkpoints to ensure the 
        exact same architecture can be re-instantiated for evaluation or inference without relying on external configuration files.

        Returns:
            Dict[str, Any]: A dictionary mapping initialization parameter names ('model_name', 'num_classes', 'dropout_prob', 'mlp_head_depth', 'mlp_head_width', 'activation_fn', 'pooling',
            'head_type', 'target_transform') to their corresponding values.
        """
        return {
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "dropout_prob": self.dropout_prob,
            "mlp_head_depth": self.mlp_head_depth,
            "mlp_head_width": self.mlp_head_width,
            "activation_fn": self.activation_fn,
            "pooling": self.pooling,
            "head_type": self.head_type,
            "target_transform": self.target_transform,
        }

    # ------------------------------------------------------------------ backbone map
    @staticmethod
    def _is_embedding_param(name: str) -> bool:
        """Determines if a given parameter name belongs to an embedding layer.

        Checks the parameter's string identifier against known naming conventions for token and positional embeddings across various transformer architectures 
        (e.g., 'wte' for GPT-2 token embeddings, or 'embed' for BERT variants).

        Args:
            name (str): The fully qualified name of the parameter as yielded by `named_parameters()` (e.g., 'transformer.wte.weight').

        Returns:
            bool: True if the parameter corresponds to an embedding layer, False otherwise.
        """
        return "embed" in name.lower() or name.split(".")[0] in ("wte", "wpe")

    def _get_blocks(self) -> List[nn.Module]:
        """Locates and extracts the sequential transformer blocks from the backbone.

        Dynamically inspects the underlying Hugging Face architecture to find the main stack of self-attention blocks, accommodating structural differences between 
        different models.

        Returns:
            List[nn.Module]: A list of PyTorch modules, where each module is a single transformer layer/block.
        """
        b = self.backbone
        encoder = getattr(b, "encoder", None)
        candidates = [
            getattr(b, "h", None),                 # GPT-2 family
            getattr(encoder, "layer", None),       # BERT / RoBERTa / DeBERTa
            getattr(b, "layers", None),            # Llama / Qwen / ModernBERT
            getattr(encoder, "layers", None), 
        ]
        for blocks in candidates:
            if blocks is not None and len(blocks) > 0:
                return list(blocks)
        raise ValueError(
            f"Could not locate transformer blocks on {type(b).__name__}; "
            "extend TransformerArchitecture._get_blocks()."
        )

    def _is_optimizable(self, name):
        """Checks whether a parameter can ever be trained under the active strategy.

        Adapter strategies never train the original backbone weights, so only adapters, pooler and head qualify.

        Args:
            name (str): Fully qualified parameter name.

        Returns:
            bool: True if the parameter belongs in an optimizer group.
        """
        return not self.uses_adapters or is_adapter_param(name) or not name.startswith("backbone.")

    def _assert_param_coverage(self, groups: List[Dict[str, Any]]) -> None:
        """Validates that every optimizable model parameter is assigned to exactly one optimizer group.

        Prevents silent optimization bugs by ensuring no parameters are accidentally dropped from training and no parameters are updated multiple times per
        step due to overlapping group definitions.

        Args:
            groups (List[Dict[str, Any]]): The constructed list of optimizer parameter groups.

        Raises:
            RuntimeError: If any parameter appears in multiple groups.
            RuntimeError: If any parameters are entirely missing from the compiled groups.
        """
        grouped = [id(p) for g in groups for p in g["params"]] # Flatten the list of parameter IDs from all groups
        if len(grouped) != len(set(grouped)): # Check for Duplicates
            raise RuntimeError("A parameter appears in more than one optimizer group.")
        missing = {id(p) for n, p in self.named_parameters() if self._is_optimizable(n)} - set(grouped) # Output missing parameters
        if missing:
            raise RuntimeError(f"{len(missing)} model parameters are in no optimizer group.")

    def freeze_backbone(self, frozen=False):
        """Adjusts parameter gradient tracking based on the active freezing strategy.

        Dynamically modifies the `requires_grad` attribute of the model's parameters, based on the strategy:
        - 'fullfreeze': Locks the entire transformer backbone; only the head trains.
        - 'partialfreeze': Locks embeddings and the bottom N transformer layers (defined by `unfreeze_layers_from`), leaving upper layers and the head trainable.
        - 'unfreeze': Opens the entire network for end-to-end training.
        - 'lora' / 'qlora': Locks the original backbone weights; only the injected LoRA adapters and the head train.

        Args:
            frozen (bool, optional): Locks the whole backbone (adapters included) regardless of strategy, so only
                pooler and head train. Used for the initial head-only warmup epochs. Defaults to False.
        """
        if frozen or self.fine_tune == "fullfreeze":
            for param in self.backbone.parameters():
                param.requires_grad = False
        elif self.uses_adapters:
            for name, param in self.backbone.named_parameters():
                param.requires_grad = is_adapter_param(name)
        elif self.fine_tune == "partialfreeze":
            blocks = self._get_blocks() # Get the transformer blocks
            block_ids = {id(p) for blk in blocks for p in blk.parameters()} # Collect parameter IDs of all blocks
            # Freeze/unfreeze transformer non-block parameters: Token Embeddings, Position Embeddings, Poolers.
            for name, p in self.backbone.named_parameters():
                if id(p) not in block_ids:
                    p.requires_grad = not self._is_embedding_param(name) # Freeze/unfreeze based on embedding status
            # Freeze/unfreeze transformer block parameters: Queries, Keys, Values, and MLPs inside the layers.
            for idx, blk in enumerate(blocks):
                for p in blk.parameters():
                    p.requires_grad = idx >= self.unfreeze_layers_from # Freeze bottom layers, unfreeze top layers
        elif self.fine_tune == "unfreeze":
            for param in self.backbone.parameters():
                param.requires_grad = True

    def build_llrd_param_groups(self) -> List[Dict[str, Any]]:
        """Constructs optimizer parameter groups implementing Layer-wise Learning Rate Decay.

        Distributes all model parameters into specific groups to apply a decaying learning rate multiplier across the depth of the network.
        Disables weight decay for specific parameters: 1-D tensors (biases and LayerNorm weights).
        Under LoRA / QLoRA only the adapters represent the backbone, so they inherit the per-block rates below.
        Every optimizable model parameter lands in exactly one group:
          embeddings            -> backbone_lr * llrd_factor ^ n_blocks             (lowest rate)
          transformer block_{i} -> backbone_lr * llrd_factor ^ (n_blocks - 1 - i)   (end block = backbone_lr)
          backbone_end          -> backbone_lr  (final norm, pooler, ...)
          head                  -> head_lr      (defaults to backbone_lr)
        
        Returns:
            List[Dict[str, Any]]: A list of dictionaries compatible with PyTorch optimizers 
                (e.g., AdamW), where each dict contains the 'params', 'lr', and 
                'weight_decay' for that specific structural group.
        """
        # GENERAL TRANSFORMER OUTLINE
        # Token IDS -> Token Embeddings -> Positional Embeddings -> Transformer Blocks (1..N) -> Pooling -> Head

        blocks = self._get_blocks()
        length = len(blocks)
        block_ids = {id(p) for blk in blocks for p in blk.parameters()}
        groups: List[Dict[str, Any]] = [] # List of parameter groups to be returned

        def add(name: str, params, lr: float):
            params = list(params)
            decay = [p for p in params if p.ndim > 1] # Weights (2D or more) get weight decay
            no_decay = [p for p in params if p.ndim <= 1] # Biases and LayerNorm weights (1D) get no weight decay
            if decay:
                groups.append({"name": f"{name}/decay", "params": decay, "lr": lr, "weight_decay": self.weight_decay})
            if no_decay:
                groups.append({"name": f"{name}/no_decay", "params": no_decay, "lr": lr, "weight_decay": 0.0})

        def optimizable(module):
            return [p for n, p in module.named_parameters() if not self.uses_adapters or is_adapter_param(n)]

        embed, other = [], [] # Separate embedding parameters from other backbone parameters
        for name, p in self.backbone.named_parameters():
            if id(p) in block_ids or (self.uses_adapters and not is_adapter_param(name)):
                continue
            (embed if self._is_embedding_param(name) else other).append(p)
            # Embedding Units include:
            # 1. Word/Token Embeddings (mapping vocab IDs to 768-dim vectors)
            # 2. Positional Embeddings (mapping absolute spatial positions to vectors)
            # 3. Token Type Embeddings (mapping sentence/segment IDs to vectors)
            # 4. Embedding LayerNorms (the learnable Gamma/Beta weights applied right before Block 0)

        add("embeddings", embed, self.backbone_lr * (self.llrd_factor ** (length))) # Add embedding parameters with the lowest learning rate
        for idx in reversed(range(length)): # Add transformer blocks in reverse order (top layers first) with decayed learning rates
            add(f"block_{idx}", optimizable(blocks[idx]), self.backbone_lr * (self.llrd_factor ** (length - 1 - idx)))
        add("backbone_end", other, self.backbone_lr) # Add the end-layer backbone parameters with base learning rate --> includes pooling

        # Combine MLP head parameters with the sequence pooler parameters
        head_params = list(self.head.parameters()) + list(self.pooler.parameters())
        add("head", head_params, self.head_lr) # Add the prediction head and pooler parameters with the specified head learning rate

        self._assert_param_coverage(groups)
        return groups

    # ------------------------------------------------------------------ End-To-End forward pass
    def extract_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Generates pooled sequence-level feature representations from the transformer backbone.

        Passes the tokenized inputs through the underlying transformer model to obtain token-level hidden states, and then applies the configured pooling strategy 
        to compress them into a single fixed-size embedding vector per sequence. These are the exact embeddings fed directly into the classification head.

        Args:
            input_ids (torch.Tensor): A tensor of token indices of shape (batch_size, sequence_length).
            attention_mask (torch.Tensor): A binary tensor of shape (batch_size, sequence_length) indicating real tokens (1) and padding tokens (0).

        Returns:
            torch.Tensor: The pooled sequence embeddings of shape (batch_size, hidden_dim).
        """
        with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=self.bf16 and input_ids.is_cuda):
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask) # Calls forward pass on the backbone model
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0] # Extracts model's last hidden states
        hidden = hidden.float() # bf16 / QLoRA backbones emit half precision; pooler and head run in fp32
        return self.pooler(hidden, attention_mask) # Applies pooling to obtain 1 vector representation per sequence

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Executes the complete end-to-end forward pass from token IDs to ordinal logits.

        Sequentially routes the inputs through the feature extractor (transformer backbone plus pooling layer) and finally through the custom prediction head 
        (MLP and True CORAL layer) to produce the rank-consistent threshold logits used for ordinal regression.

        Args:
            input_ids (torch.Tensor): A tensor of token indices of shape (batch_size, sequence_length).
            attention_mask (torch.Tensor): A binary tensor of shape (batch_size, sequence_length) indicating real tokens (1) and padding tokens (0).

        Returns:
            torch.Tensor: The raw, unnormalized ordinal logits of shape (batch_size, num_classes - 1).
        """
        return self.head(self.extract_features(input_ids, attention_mask))
