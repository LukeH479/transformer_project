# Prepare training and validation splits and sample fixed-length next-token prediction batches.

from pathlib import Path
import torch
from transformer.config import BATCH_SIZE, CONTEXT_LENGTH, SPLIT_SIZE
from transformer.tokenizer import byte_level_bpe, encode_sequence


# Sample aligned input and target chunks with shape (batch size, context length).
def sample_batch_from_split(input_data, target_data, num=BATCH_SIZE, generator=None,
                            context_length=CONTEXT_LENGTH):
    starts = torch.randint(
        low=0,
        high=len(input_data) - context_length + 1,
        size=(num,),
        generator=generator,
    )

    X = torch.stack([
        input_data[i : i + context_length]
        for i in starts
    ])

    y = torch.stack([
        target_data[i : i + context_length]
        for i in starts
    ])

    return X, y


# Split token IDs 90/10 and shift each split by one token to create prediction targets.
def create_splits(text, bytes_to_tokens):
    train_data = torch.tensor(encode_sequence(text[:get_split_pos(len(text))],bytes_to_tokens),dtype=torch.long)
    val_data = torch.tensor(encode_sequence(text[get_split_pos(len(text)):],bytes_to_tokens),dtype=torch.long)

    train_inputs = train_data[:-1]
    train_targets = train_data[1:]

    val_inputs = val_data[:-1]
    val_targets = val_data[1:]

    return train_inputs, train_targets, val_inputs, val_targets


def get_split_pos(size, type="train_val"):
    if type=="train_val":
        split = int(size * SPLIT_SIZE)

    return split

# Load the corpus and print the shapes of a sample training batch.
def main():
    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")[:10_000]

    bytes_to_tokens, _ = byte_level_bpe(text[:get_split_pos(len(text))])

    train_inputs, train_targets, _, _ = create_splits(text, bytes_to_tokens)

    X, y = sample_batch_from_split(train_inputs, train_targets)

    print(X.shape)
    print(y.shape)

if __name__ == "__main__":
    main()
