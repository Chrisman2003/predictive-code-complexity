import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from src.pipelines.transformer_pipeline.config import ModelConfig


def build_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Initializes and configures a Hugging Face tokenizer for the model.

    Loads the pre-trained tokenizer associated with the specified model identifier. If the tokenizer lacks a dedicated padding token, it assigns the end-of-sequence
    (EOS) token as the padding token. It also strictly enforces right-side padding, which is a mathematical prerequisite for accurately extracting the final sequence
    embedding when using last-token pooling.

    Args:
        model_name (str): The Hugging Face model identifier (e.g., 'gpt2' or
            'microsoft/codebert-base').

    Returns:
        PreTrainedTokenizerBase: The instantiated and configured Hugging Face tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required by last-token pooling
    return tokenizer


class StoryPointDataset(Dataset):
    """
    Dataset wrapper converting User Story text and discrete Story Points
    into tokenized tensors and CORAL ordinal binary target vectors.
    """
    def __init__(
        self, 
        user_stories: List[str], 
        story_points: Optional[List[float]], 
        tokenizer: PreTrainedTokenizerBase, 
        scale: List[float] = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0],
        max_length: int = 512
    ):
        self.user_stories = user_stories
        self.story_points = story_points
        self.tokenizer = tokenizer
        self.scale = sorted(scale)
        self.max_length = max_length
        self.point_to_rank = {pt: idx for idx, pt in enumerate(self.scale)}

    @classmethod
    def from_config(
        cls,
        stories: List[str],
        points: Optional[List[float]],
        model_cfg: ModelConfig,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ) -> "StoryPointDataset":
        """Constructs a StoryPointDataset directly from a ModelConfig."""
        return make_dataset(stories, points, model_cfg, tokenizer=tokenizer)

    def __len__(self) -> int:
        return len(self.user_stories)

    def _to_ordinal_target(self, rank: int) -> torch.Tensor:
        """Converts an integer class rank into an extended binary ordinal target vector.

        Generates a 1D tensor of size (K-1) where K is the total number of classes. For a given rank R, the first R elements are 1.0, and the remaining elements 
        are 0.0. This format is required for computing the True CORAL loss.

        Args:
            rank (int): The 0-indexed ordinal rank of the target story point.

        Returns:
            torch.Tensor: A binary float32 tensor of shape (num_classes - 1). E.g., for 7 classes, rank 3 -> [1.0, 1.0, 1.0, 0.0, 0.0, 0.0].
        """
        num_classes = len(self.scale)
        target = torch.zeros(num_classes - 1, dtype=torch.float32)
        if rank > 0:
            target[:rank] = 1.0
        return target

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.user_stories[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        
        item = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
        }

        if self.story_points is not None:
            raw_point = self.story_points[idx]
            closest_point = min(self.scale, key=lambda x: abs(x - raw_point)) # Match to nearest scale point if exact match not present
            rank = self.point_to_rank[closest_point]
            # Custom key
            item["ordinal_labels"] = self._to_ordinal_target(rank)
            item["target_rank"] = torch.tensor(rank, dtype=torch.long)
            item["raw_point"] = torch.tensor(raw_point, dtype=torch.float32)

        return item


def make_dataset(
    stories: List[str],
    points: Optional[List[float]],
    model_cfg: ModelConfig,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
) -> StoryPointDataset:
    """Constructs a StoryPointDataset from raw text, optional point labels, and ModelConfig.

    Wraps the provided text strings and corresponding point values into a PyTorch-compatible Dataset.
    Automatically builds or injects the configured tokenizer, the sorted point-to-ordinal scale
    mapping, and the maximum sequence length constraints required by the transformer.

    Args:
        stories (List[str]): A list of raw text descriptions representing user stories or Jira tickets.
        points (Optional[List[float]]): A corresponding list of actual story points, or None for inference.
        model_cfg (ModelConfig): Model configuration supplying model_name, scale, and max_length.
        tokenizer (Optional[PreTrainedTokenizerBase], optional): Pre-built tokenizer to reuse. If None,
            a tokenizer is instantiated via `build_tokenizer(model_cfg.model_name)`.

    Returns:
        StoryPointDataset: A PyTorch dataset configured for training, evaluation, or inference.
    """
    tok = tokenizer if tokenizer is not None else build_tokenizer(model_cfg.model_name)
    return StoryPointDataset(
        user_stories=stories,
        story_points=points,
        tokenizer=tok,
        scale=sorted(model_cfg.scale),
        max_length=model_cfg.max_length,
    )

