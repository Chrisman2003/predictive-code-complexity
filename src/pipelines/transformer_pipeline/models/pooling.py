import torch
import torch.nn as nn


def _resolve_num_heads(hidden_size, max_heads=4):
    """Picks the largest attention head count up to max_heads that divides hidden_size.

    Args:
        hidden_size (int): Embedding dimension of the transformer hidden states.
        max_heads (int): Upper bound on the number of attention heads.

    Returns:
        int: Head count guaranteed to evenly divide hidden_size.
    """
    for heads in range(min(max_heads, hidden_size), 0, -1):
        if hidden_size % heads == 0:
            return heads
    return 1


class QFormer(nn.Module):
    """Single-block Q-Former pooler that distills token states into learnable query vectors."""

    def __init__(self, hidden_size, num_queries=4, max_heads=4, dropout=0.0):
        super().__init__()
        heads = _resolve_num_heads(hidden_size, max_heads=max_heads)
        self.queries = nn.Parameter(torch.empty(1, num_queries, hidden_size))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.self_attn = nn.MultiheadAttention(hidden_size, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(hidden_size, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.norm3 = nn.LayerNorm(hidden_size)

    def forward(self, hidden, attention_mask):
        """Extracts a fixed-size sequence vector by cross-attending learnable queries over tokens.

        Runs one self-attention layer across the learned queries, one masked cross-attention layer
        into the backbone hidden states, and a lightweight feed-forward block, then averages the
        resulting query representations.

        Args:
            hidden: Token-level hidden states of shape (batch_size, sequence_length, hidden_dim).
            attention_mask: Binary mask of shape (batch_size, sequence_length) with 1 for real tokens.

        Returns:
            Pooled sequence embeddings of shape (batch_size, hidden_dim).
        """
        queries = self.queries.expand(hidden.size(0), -1, -1)
        self_out, _ = self.self_attn(queries, queries, queries, need_weights=False)
        queries = self.norm1(queries + self_out)

        pad_mask = attention_mask == 0
        if pad_mask.all(dim=1).any(): # Prevent NaN softmax if an entire row is masked out
            pad_mask = pad_mask.clone()
            pad_mask[pad_mask.all(dim=1), 0] = False

        cross_out, _ = self.cross_attn(queries, hidden, hidden, key_padding_mask=pad_mask, need_weights=False)
        queries = self.norm2(queries + cross_out)
        queries = self.norm3(queries + self.ffn(queries))
        return queries.mean(dim=1)


class SequencePooler(nn.Module):
    """Aggregates token-level transformer hidden states into fixed-size sequence vectors."""

    def __init__(self, strategy, hidden_size, dropout=0.0):
        super().__init__()
        self.strategy = strategy
        if self.strategy == "self-attentive":
            self.attention = nn.Linear(hidden_size, 1)
        elif self.strategy == "qformer":
            self.qformer = QFormer(hidden_size, dropout=dropout)

    def forward(self, hidden, attention_mask):
        """Aggregates token-level hidden states into a single sequence-level embedding.

        Applies the pooling strategy configured during model initialization to compress the sequence of token representations into a single fixed-size vector per 
        sequence. It strictly utilizes the attention mask to ensure padding tokens do not influence the aggregated representation.

        Supported strategies:
            - 'self-attentive': Learns a linear projection to assign an importance score to each token. These scores are normalized into a probability distribution via 
            softmax (ignoring padding) to compute a dynamically weighted sum of the token embeddings.
            - 'qformer': Uses a minimalist single-block Q-Former with learnable query vectors that cross-attend to non-padding tokens and are averaged into one embedding.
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
        elif self.strategy == "qformer":
            return self.qformer(hidden, attention_mask)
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
