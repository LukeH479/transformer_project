# A decoder-only transformer with learned embeddings, causal attention, pre-norm blocks, and vocabulary logits.

import torch
from torch import nn

from config import CONTEXT_LENGTH, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS

class AttentionHead(nn.Module):
    # Create query, key, and value projections and the attention scaling and softmax.
    def __init__(self,head_dim):
        super().__init__()

        self.query = nn.Linear(EMBEDDING_DIM, head_dim, bias=False)
        self.key = nn.Linear(EMBEDDING_DIM, head_dim, bias=False)
        self.value = nn.Linear(EMBEDDING_DIM, head_dim, bias=False)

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
    def __init__(self):
        super().__init__()

        if EMBEDDING_DIM % NUM_HEADS != 0:
            raise ValueError("EMBEDDING_DIM must be divisible by NUM_HEADS")

        head_dim = EMBEDDING_DIM // NUM_HEADS

        self.heads = nn.ModuleList([
            AttentionHead(head_dim)
            for _ in range(NUM_HEADS)
        ])

        self.projection = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)

    # Concatenate head outputs along the feature dimension and project the result.
    def forward(self, x):
        head_outputs = [head(x) for head in self.heads]
        combined = torch.cat(head_outputs, dim=-1)
        return self.projection(combined)



class TransformerBlock(nn.Module):
    # Create attention and feed-forward sublayers, each with its own layer normalization.
    def __init__(self):
        super().__init__()

        self.attention_norm = nn.LayerNorm(EMBEDDING_DIM)
        self.attention = MultiHeadAttention()

        self.feed_forward = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM * 4),
            nn.GELU(),
            nn.Linear(EMBEDDING_DIM * 4, EMBEDDING_DIM),
        )
        self.feed_forward_norm = nn.LayerNorm(EMBEDDING_DIM)

    # Apply pre-norm attention and feed-forward transformations with residual additions.
    def forward(self,x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class LanguageModel(nn.Module):
    # Create token and position embeddings, stacked transformer blocks, and the output layers.
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embeddings = nn.Embedding(vocab_size, EMBEDDING_DIM)
        self.position_embedding = nn.Embedding(
            CONTEXT_LENGTH, EMBEDDING_DIM
        )

        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock()
            for _ in range(NUM_LAYERS)
        ])

        self.finalnorm = nn.LayerNorm(EMBEDDING_DIM)

        self.output_projection = nn.Linear(EMBEDDING_DIM, vocab_size)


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
