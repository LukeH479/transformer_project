# A decoder-only transformer with learned embeddings, causal attention, pre-norm blocks, and vocabulary logits.

import torch
from torch import nn

from transformer.config import CONTEXT_LENGTH, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS

class AttentionHead(nn.Module):
    # Create query, key, and value projections and the attention scaling and softmax.
    def __init__(self, head_dim, embedding_dim=EMBEDDING_DIM):
        super().__init__()

        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)

        self.square_root_dimen = head_dim ** 0.5
        self.softmax = nn.Softmax(dim=-1)


    # Compute masked attention and return a weighted value vector at each position.
    def forward(self, x):
        sequence_length = x.shape[1]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        attention_scores = (q
            @ k.transpose(-2,-1)
        ) / self.square_root_dimen

        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=x.device
        ).triu(diagonal=1)

        attention_scores = attention_scores.masked_fill(
            causal_mask, float("-inf")
        )

        attention_weights = self.softmax(attention_scores)

        output = attention_weights @ v

        return output


class MultiHeadAttention(nn.Module):
    # Create independent attention heads and a projection to combine their features.
    def __init__(self, embedding_dim=EMBEDDING_DIM, num_heads=NUM_HEADS):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("EMBEDDING_DIM must be divisible by NUM_HEADS")

        head_dim = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(head_dim, embedding_dim=embedding_dim)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(embedding_dim, embedding_dim)

    # Concatenate head outputs along the feature dimension and project the result.
    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]
        combined = torch.cat(head_outputs, dim=-1)
        return self.projection(combined)



class TransformerBlock(nn.Module):
    # Create attention and feed-forward sublayers, each with its own layer normalization.
    def __init__(self, embedding_dim=EMBEDDING_DIM, num_heads=NUM_HEADS):
        super().__init__()

        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim=embedding_dim, num_heads=num_heads)

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.feed_forward_norm = nn.LayerNorm(embedding_dim)

    # Apply pre-norm attention and feed-forward transformations with residual additions.
    def forward(self,x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class LanguageModel(nn.Module):
    # Create token and position embeddings, stacked transformer blocks, and the output layers.
    def __init__(self, vocab_size, context_length=CONTEXT_LENGTH, embedding_dim=EMBEDDING_DIM,
                 num_layers=NUM_LAYERS, num_heads=NUM_HEADS):
        super().__init__()

        self.token_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(embedding_dim=embedding_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        self.finalnorm = nn.LayerNorm(embedding_dim)

        self.output_projection = nn.Linear(embedding_dim, vocab_size)


    # Map batched token IDs to next-token logits with shape (batch size, sequence length, vocabulary size).
    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        token_vectors = self.token_embeddings(token_ids)

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
        )
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.transformer_blocks(x)

        x = self.finalnorm(x)
        logits = self.output_projection(x)
        return logits


if __name__ == "__main__":
    model = LanguageModel(vocab_size=65)

    # Dummy token IDs for two sequences of eight tokens.
    token_ids = torch.randint(0, 65, (2, 8))

    output = model(token_ids)
    print(output.shape)  # (2, 8, 65)
