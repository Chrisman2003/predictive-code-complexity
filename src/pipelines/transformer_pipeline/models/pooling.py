import torch
import torch.nn as nn


class SequencePooler(nn.Module):
    """Aggregates token-level transformer hidden states into fixed-size sequence vectors."""

    def __init__(self, strategy, hidden_size):
        super().__init__()
        self.strategy = strategy
        if self.strategy == "self-attentive":
            self.attention = nn.Linear(hidden_size, 1)

    def forward(self, hidden, attention_mask):
        """Aggregates token-level hidden states into a single sequence-level embedding.

        Applies the pooling strategy configured during model initialization to compress the sequence of token representations into a single fixed-size vector per 
        sequence. It strictly utilizes the attention mask to ensure padding tokens do not influence the aggregated representation.

        Supported strategies:
            - 'self-attentive': Learns a linear projection to assign an importance score to each token. These scores are normalized into a probability distribution via 
            softmax (ignoring padding) to compute a dynamically weighted sum of the token embeddings.
            - 'mean': Averages the embeddings of all non-padding tokens.
            - 'max': Takes the element-wise maximum across all non-padding tokens.
            - 'eos': Selects the embedding of the last non-padding token (useful for GPT models).
            - 'cls' (default): Selects the embedding of the very first token (e.g., [CLS] in BERT).

        Example Attention Mask:
            [
              [1, 1, 1, 1, 0, 0],
              [1, 1, 1, 1, 1, 0],
              [1, 1, 1, 0, 0, 0]
            ]

        Args:
            hidden: The output hidden states from the transformer backbone of shape (batch_size, sequence_length, hidden_dim).
            attention_mask: A binary tensor of shape (batch_size, sequence_length) indicating real tokens (1) and padding tokens (0).

        Returns:
            The pooled sequence embeddings of shape (batch_size, hidden_dim).
        """
        if self.strategy == "self-attentive":
            # Transformer --> Self-Attentive Pooling (NN Layer) --> MLP Head
            # Self-Attentive Pooling (Backbone Output) = (batch_size, sequence_length, 768) --> (batch_size, sequence_length, 1)
            scores = self.attention(hidden).squeeze(-1) # Raw Attention scores for each token
            scores = scores.masked_fill(attention_mask == 0, float("-inf")) # Padding Tokens receive 0 attention
            weights = torch.softmax(scores, dim=1).unsqueeze(-1) # Probability Distribution on weights for final projection
            return (hidden * weights).sum(dim=1) # Linear Projection on (token, weights) 
        elif self.strategy == "mean":
            m = attention_mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        elif self.strategy == "max":
            m = attention_mask.unsqueeze(-1).bool()
            hidden_masked = hidden.masked_fill(~m, float("-inf")) # ~ = logical not --> where m is false replace hidden value with -1e9
            return hidden_masked.max(dim=1).values
        elif self.strategy == "eos":
            idx = (attention_mask.sum(dim=1) - 1).clamp(min=0) # Find the last non-padding token index per sequence
            positions = torch.arange(hidden.size(1), device=hidden.device).unsqueeze(0) # Create a tensor of positions for each token in the sequence
            bool_mask = (positions == idx.unsqueeze(1)) # Automatic broadcasting to create a boolean mask for the last token in each sequence
            return hidden[bool_mask] # Collapse tensor to 2D shape (batch, hidden_dim) by selecting only the last token for each sequence
        else:
            return hidden[:, 0, :] # "cls": first token ([CLS] | <TOKEN>)
