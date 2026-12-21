# Train the language model on random text batches, evaluate validation loss, and save model weights.

import torch
from pathlib import Path
from time import perf_counter

from transformer.model import LanguageModel
from transformer.tokenizer import byte_level_bpe, save_merge_rules, load_merge_rules
from transformer.data import create_splits, sample_batch_from_split, get_split_pos
from transformer.experiment import create_run_directory, save_config, save_metrics, save_run_summary, save_run_stats, save_run_metadata

from transformer.config import NUM_STEPS, NUM_EVAL_STEPS, EVAL_INTERVAL, PEAK_LEARNING_RATE, TRAIN_SEED, VALIDATION_SEED, WARMUP_PERCENT, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, CONTEXT_LENGTH, GRAD_CLIP_NORM, PATIENCE


# Average loss over sampled batches without gradients, then restore training mode.
@torch.no_grad()
def evaluate(model, inputs, targets, num_batches = NUM_EVAL_STEPS, context_length=CONTEXT_LENGTH):
    # Restart a separate random sequence so every evaluation uses the same batches.
    validation_generator = torch.Generator().manual_seed(VALIDATION_SEED)
    device = next(model.parameters()).device
    model.eval()
    losses = []

    for _ in range(num_batches):
        X, y = sample_batch_from_split(inputs, targets, generator=validation_generator,
                                       context_length=context_length)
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


# Optionally warm up from 10% of the peak rate, then decay back towards 10%.
def create_scheduler(optimizer, num_steps, warmup_percent, peak_learning_rate):
    # Round down to whole updates; very short runs can have zero warmup updates.
    warmup_steps = int(num_steps * warmup_percent / 100)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps - warmup_steps, eta_min=peak_learning_rate * 0.1
    )
    scheduler = decay
    if warmup_steps > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_steps
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, decay], milestones=[warmup_steps]
        )
    return scheduler


# Restore final weights, optimizer state, and batch sampling from a previous run.
def restore_training_state(model, optimizer, training_generator, restart_from, peak_learning_rate):
    previous_run = Path(restart_from)
    model.load_state_dict(torch.load(
        previous_run / "model.pt", map_location="cpu", weights_only=True,
    ))
    optimizer.load_state_dict(torch.load(
        previous_run / "optimizer.pt", map_location="cpu", weights_only=True,
    ))
    training_generator.set_state(torch.load(
        previous_run / "sampling_state.pt", map_location="cpu", weights_only=True,
    ))
    # Start a fresh schedule while keeping AdamW's accumulated state.
    for group in optimizer.param_groups:
        group["lr"] = peak_learning_rate
        group["initial_lr"] = peak_learning_rate


# Save the best validation checkpoint with its optimizer and batch sampling state.
def save_best_checkpoint(run_directory, model, optimizer, training_generator, step, val_loss):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "sampling_state": training_generator.get_state(),
        "step": step,
        "validation_loss": val_loss,
    }, run_directory / "best_checkpoint.pt")


# Prepare data and the device, train with AdamW, report losses, and save the final weights.
def main(run_id, record_summary=True, tokenizer_path=None, num_steps=NUM_STEPS,
         peak_learning_rate=PEAK_LEARNING_RATE, train_seed=TRAIN_SEED, warmup_percent=WARMUP_PERCENT,
         embedding_dim=EMBEDDING_DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
         context_length=CONTEXT_LENGTH, grad_clip_norm=GRAD_CLIP_NORM, restart_from=None,
         comment="", patience=PATIENCE):
    if embedding_dim <= 0 or embedding_dim % num_heads != 0:
        raise ValueError(f"embedding_dim must be positive and divisible by num_heads ({num_heads})")

    
    # Repeat model initialization and training batch sampling.
    torch.manual_seed(train_seed)
    training_generator = torch.Generator().manual_seed(train_seed)
    run_directory = create_run_directory(run_id)
    save_config(run_directory, num_steps=num_steps, peak_learning_rate=peak_learning_rate,
                train_seed=train_seed, warmup_percent=warmup_percent, embedding_dim=embedding_dim,
                num_heads=num_heads, num_layers=num_layers, context_length=context_length,
                grad_clip_norm=grad_clip_norm, restart_from=restart_from, comment=comment,
                patience=patience)
    print(f"Run directory: {run_directory}")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    if device.type == "mps":
        torch.mps.manual_seed(train_seed)
    print(f"Using device: {device}")


    dataset_path = Path("data/raw/shakespeare.txt")
    text = dataset_path.read_text(encoding="utf-8")
    if tokenizer_path is None:
        bytes_to_tokens, num_tokens = byte_level_bpe(text[:get_split_pos(len(text))])
    else:
        bytes_to_tokens = load_merge_rules(tokenizer_path)
        num_tokens = 256 + len(bytes_to_tokens)
        print(f"Loaded tokenizer: {tokenizer_path}")
    

    save_run_metadata(run_directory, text, dataset_path, bytes_to_tokens)
    train_inputs, train_targets, val_inputs, val_targets = create_splits(text,bytes_to_tokens)


    model = LanguageModel(num_tokens, embedding_dim=embedding_dim, num_heads=num_heads,
                          num_layers=num_layers, context_length=context_length).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    save_run_stats(run_directory, parameter_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_learning_rate)

    if restart_from is not None:
        restore_training_state(
            model, optimizer, training_generator, restart_from, peak_learning_rate
        )

    scheduler = create_scheduler(
        optimizer, num_steps, warmup_percent, peak_learning_rate
    )

    model.train()

    train_loss_sum = 0.0
    train_batch_count = 0
    training_tokens_processed = 0

    best_val_loss = float("inf")
    best_training_tokens_processed = None
    best_training_duration_seconds = None
    checks_without_improvement = 0

    checkpoint_duration_seconds = 0.0
    # Include training and validation, excluding setup and checkpoint saving.
    if device.type == "mps":
        torch.mps.synchronize()
    training_start = perf_counter()
    for step in range(num_steps):
        X, y = sample_batch_from_split(train_inputs, train_targets, generator=training_generator,
                                       context_length=context_length)
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, num_tokens),
            y.reshape(-1),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()
        scheduler.step()
        training_tokens_processed += X.numel()
        train_loss_sum += loss.item()
        train_batch_count += 1

        if (step + 1) % EVAL_INTERVAL == 0 or (step + 1) == num_steps:
            train_loss = train_loss_sum / train_batch_count
            val_loss = evaluate(model, val_inputs, val_targets, context_length=context_length)
            save_metrics(run_directory, step + 1, train_loss, val_loss)

            print(
                f"Step {step + 1}: "
                f"train loss = {train_loss:.4f}, "
                f"validation loss = {val_loss:.4f}"
                + (" (best so far)" if val_loss < best_val_loss else "")
            )
            train_loss_sum = 0.0
            train_batch_count = 0

            if val_loss < best_val_loss:
                checks_without_improvement = 0
                best_val_loss = val_loss
                best_training_tokens_processed = training_tokens_processed
                if device.type == "mps":
                    torch.mps.synchronize()
                best_training_duration_seconds = perf_counter() - training_start - checkpoint_duration_seconds
                checkpoint_start = perf_counter()
                save_best_checkpoint(
                    run_directory, model, optimizer, training_generator, step + 1, val_loss
                )
                checkpoint_duration_seconds += perf_counter() - checkpoint_start
            else:
                checks_without_improvement += 1
                if checks_without_improvement >= patience:
                    break


    if device.type == "mps":
        torch.mps.synchronize()
    training_duration_seconds = perf_counter() - training_start - checkpoint_duration_seconds
    completed_steps = step + 1
    save_run_stats(run_directory, parameter_count, training_tokens_processed,
                   training_duration_seconds,
                   best_training_tokens_processed=best_training_tokens_processed,
                   best_training_duration_seconds=best_training_duration_seconds,
                   completed_steps=completed_steps,
                   stopped_early=completed_steps < num_steps)
    torch.save(model.state_dict(), run_directory / "model.pt")
    torch.save(optimizer.state_dict(), run_directory / "optimizer.pt")
    torch.save(training_generator.get_state(), run_directory / "sampling_state.pt")
    save_merge_rules(bytes_to_tokens, run_directory / "merge_rules.json")
    if record_summary:
        save_run_summary(run_directory)


if __name__ == "__main__":
    raise SystemExit("Start training with: python main.py train [--name NAME]")
