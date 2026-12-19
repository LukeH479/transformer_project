# Train the language model on random text batches, evaluate validation loss, and save model weights.

import torch
from pathlib import Path

from model import LanguageModel
from tokenizer import byte_level_bpe, save_merge_rules
from data import create_splits, sample_batch_from_split, get_split_pos

from config import NUM_STEPS, NUM_EVAL_STEPS, EVAL_INTERVAL


# Average loss over sampled batches without gradients, then restore training mode.
@torch.no_grad()
def evaluate(model, inputs, targets, num_batches = NUM_EVAL_STEPS):
    device = next(model.parameters()).device
    model.eval()
    losses = []

    for _ in range(num_batches):
        X, y = sample_batch_from_split(inputs, targets)
        X = X.to(device)
        y = y.to(device)

        logits = model(X)

        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
        )

        losses.append(loss.item())

    model.train()
    return sum(losses)/ len(losses)


# Prepare data and the device, train with AdamW, report losses, and save the final weights.
def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")


    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")[0:10_000]
    bytes_to_tokens, num_tokens = byte_level_bpe(text[:get_split_pos(len(text))])
    

    train_inputs, train_targets, val_inputs, val_targets = create_splits(text,bytes_to_tokens)


    model = LanguageModel(num_tokens).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    

    model.train()

    for step in range(NUM_STEPS):
        X, y = sample_batch_from_split(train_inputs, train_targets)
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, num_tokens),
            y.reshape(-1),
        )
        loss.backward()
        optimizer.step()

        if (step + 1) % EVAL_INTERVAL == 0:
            val_loss = evaluate(model, val_inputs, val_targets)

            print(
                f"Step {step + 1}: "
                f"train loss = {loss.item():.4f}, "
                f"validation loss = {val_loss:.4f}"
            )

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/model.pt")
    save_merge_rules(bytes_to_tokens, "checkpoints/merge_rules.json")


if __name__ == "__main__":
    main()
