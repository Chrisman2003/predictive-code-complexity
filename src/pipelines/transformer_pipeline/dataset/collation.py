import torch
from transformers import DataCollatorWithPadding


class OrdinalDataCollator:
    def __init__(self, tokenizer):
        self.padding_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, examples):
        """Dynamically pads and batches a list of dataset examples.

        Isolates the sequence inputs (`input_ids` and `attention_mask`) to utilize optimized Hugging Face dynamic padding, then manually stacks the custom 
        regression targets since the standard collator ignores unrecognized keys.

        Args:
            examples (List[Dict[str, Any]]): A list of processed dataset instances returned by `StoryPointDataset.__getitem__`.

        Returns:
            Dict[str, torch.Tensor]: A batched dictionary where sequence inputs are padded to the maximum length present in the current batch, and all target 
            values are stacked into contiguous PyTorch tensors.
        """
        # 1. Extract only the model inputs.
        inputs = [
            {
                "input_ids": example["input_ids"],
                "attention_mask": example["attention_mask"],
            }
            for example in examples
        ]

        # 2. Batch the model inputs.
        batch = self.padding_collator(inputs)

        # 3. Batch the targets if they are available.
        if "ordinal_labels" in examples[0]:
            batch["ordinal_labels"] = torch.stack(
                [example["ordinal_labels"] for example in examples]
            )

            batch["target_rank"] = torch.stack(
                [example["target_rank"] for example in examples]
            )

            batch["raw_point"] = torch.stack(
                [example["raw_point"] for example in examples]
            )

        return batch
