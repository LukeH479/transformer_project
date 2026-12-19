# Train the language model on random text batches, evaluate validation loss, and save model weights.

import torch
from pathlib import Path

from model import LanguageModel
from tokenizer import byte_level_bpe, save_merge_rules, load_merge_rules
from data import create_splits, sample_batch_from_split, get_split_pos
from experiment import create_run_directory, save_config, save_metrics, save_run_summary

from config import NUM_STEPS, NUM_EVAL_STEPS, EVAL_INTERVAL, LEARNING_RATE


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
def main(run_id, record_summary=True, tokenizer_path=None):
    run_directory = create_run_directory(run_id)
    save_config(run_directory)
    print(f"Run directory: {run_directory}")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")


    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")
    if tokenizer_path is None:
        bytes_to_tokens, num_tokens = byte_level_bpe(text[:get_split_pos(len(text))])
    else:
        bytes_to_tokens = load_merge_rules(tokenizer_path)
        num_tokens = 256 + len(bytes_to_tokens)
        print(f"Loaded tokenizer: {tokenizer_path}")
    

    train_inputs, train_targets, val_inputs, val_targets = create_splits(text,bytes_to_tokens)


    model = LanguageModel(num_tokens).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    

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

        if (step + 1) % EVAL_INTERVAL == 0 or (step + 1) == NUM_STEPS:
            val_loss = evaluate(model, val_inputs, val_targets)
            save_metrics(run_directory, step + 1, loss.item(), val_loss)

            print(
                f"Step {step + 1}: "
                f"train loss = {loss.item():.4f}, "
                f"validation loss = {val_loss:.4f}"
            )

    torch.save(model.state_dict(), run_directory / "model.pt")
    save_merge_rules(bytes_to_tokens, run_directory / "merge_rules.json")
    if record_summary:
        save_run_summary(run_directory)


if __name__ == "__main__":
    raise SystemExit("Start training with: python main.py train [--name NAME]")
