# Prepare training and validation splits and sample fixed-length next-token prediction batches.

from pathlib import Path
import torch
from config import BATCH_SIZE, CONTEXT_LENGTH
from tokenizer import generate_text_to_id_map, encode_sequence


# Sample aligned input and target chunks with shape (batch size, context length).
def sample_batch_from_split(input_data, target_data, num=BATCH_SIZE):
    starts = torch.randint(
        low=0,
        high=len(input_data) - CONTEXT_LENGTH + 1,
        size=(num,),
    )

    X = torch.stack([
        input_data[i : i + CONTEXT_LENGTH]
        for i in starts
    ])

    y = torch.stack([
        target_data[i : i + CONTEXT_LENGTH]
        for i in starts
    ])

    return X, y


# Split token IDs 90/10 and shift each split by one token to create prediction targets.
def create_splits(token_ids):
    data = torch.tensor(token_ids, dtype=torch.long)
    split = int(len(data) * 0.9)

    train_data = data[:split]
    val_data = data[split:]

    train_inputs = train_data[:-1]
    train_targets = train_data[1:]

    val_inputs = val_data[:-1]
    val_targets = val_data[1:]

    return train_inputs, train_targets, val_inputs, val_targets



# Load the corpus and print the shapes of a sample training batch.
def main():
    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")

    text_to_id = generate_text_to_id_map(text)
    token_ids = encode_sequence(text, text_to_id)

    train_inputs, train_targets, _, _ = create_splits(token_ids)

    X, y = sample_batch_from_split(train_inputs, train_targets)

    print(X.shape)
    print(y.shape)

if __name__ == "__main__":
    main()
