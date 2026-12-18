import torch
from torch import nn

from config import CONTEXT_LENGTH, EMBEDDING_DIM

class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__()

        self.query = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM, bias=False)
        self.key = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM, bias=False)
        self.value = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM, bias=False)

        self.square_root_dimen = EMBEDDING_DIM ** 0.5

        self.softmax = nn.Softmax(dim=-1)


    def forward(self, x):
        sequence_length = x.shape[1]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        attention_scores = (q
            @ k.transpose(-2,-1) 
        ) / self.square_root_dimen

        self.causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=x.device
        ).triu(diagonal=1)
        
        attention_scores = attention_scores.masked_fill(
            self.causal_mask, float("-inf")
        )

        attention_weights = self.softmax(attention_scores)

        output = attention_weights @ v

        return output

class LanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embeddings = nn.Embedding(vocab_size, EMBEDDING_DIM)
        self.position_embedding = nn.Embedding(
            CONTEXT_LENGTH, EMBEDDING_DIM
        )

        self.attention = AttentionHead()


    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        token_vectors = self.token_embeddings(token_ids)

        positions = torch.arange(
            sequence_length,
            device=token_ids.device,
        )
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = x + self.attention(x)

        return x



model = LanguageModel(vocab_size=65)

# Dummy token IDs for two sequences of eight tokens.
token_ids = torch.randint(0, 65, (2, 8))

output = model(token_ids)
print(output.shape)  # (2, 8, EMBEDDING_DIM)
