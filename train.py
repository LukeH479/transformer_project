import torch
from pathlib import Path

from model import LanguageModel
from tokenizer import generate_text_to_id_map, encode_sequence
from data import create_splits, sample_batch_from_split

from config import NUM_STEPS, NUM_EVAL_STEPS


@torch.no_grad()
def evaluate(model, inputs, targets, num_batches = NUM_EVAL_STEPS):
    model.eval()
    losses = []

    for _ in range(num_batches):
        X, y = sample_batch_from_split(inputs,targets)
        logits = model(X)

        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
        )

        losses.append(loss.item())

    model.train()
    return sum(losses)/ len(losses)


def main():
    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")
    text_to_id_map = generate_text_to_id_map(text)

    num_tokens = len(text_to_id_map)

    token_ids = encode_sequence(text,text_to_id_map)
    
    model = LanguageModel(num_tokens)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    train_inputs, train_targets, val_inputs, val_targets = create_splits(token_ids)

    model.train()

    for step in range(NUM_STEPS):
        X, y = sample_batch_from_split(train_inputs, train_targets)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, num_tokens),
            y.reshape(-1),
        )
        loss.backward()
        optimizer.step()

        if (step + 1) % 10 == 0:
            val_loss = evaluate(model, val_inputs, val_targets)

            print(
                f"Step {step + 1}: "
                f"train loss = {loss.item():.4f}, "
                f"validation loss = {val_loss:.4f}"
            )


if __name__ == "__main__":
    main()