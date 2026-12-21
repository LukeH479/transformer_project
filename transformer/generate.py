# Load saved model weights and generate characters from a prompt using temperature-based sampling.

import argparse
import json
from pathlib import Path

import torch

from transformer.tokenizer import encode_sequence, decode_sequence, load_merge_rules, build_decoder
from transformer.model import LanguageModel
from transformer.config import CONTEXT_LENGTH, EMBEDDING_DIM, NUM_LAYERS, NUM_HEADS, GENERATION_SEED


# Reconstruct the saved architecture and load its best checkpoint for evaluation.
def load_model(run_directory, num_tokens, device):
    run_directory = Path(run_directory)

    config_path = run_directory / "config.json"
    context_length = CONTEXT_LENGTH
    embedding_dim = EMBEDDING_DIM
    num_layers = NUM_LAYERS
    num_heads = NUM_HEADS
    generation_seed = GENERATION_SEED
    if config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        context_length = saved_config["CONTEXT_LENGTH"]
        embedding_dim = saved_config["EMBEDDING_DIM"]
        num_layers = saved_config["NUM_LAYERS"]
        num_heads = saved_config["NUM_HEADS"]
        generation_seed = saved_config.get("GENERATION_SEED", GENERATION_SEED)

    model = LanguageModel(
        num_tokens, context_length=context_length, embedding_dim=embedding_dim,
        num_layers=num_layers, num_heads=num_heads,
    )

    checkpoint = torch.load(
        run_directory / "best_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"Using best checkpoint from step {checkpoint['step']} "
        f"(validation loss = {checkpoint['validation_loss']:.4f})"
    )

    model.to(device)
    model.eval()
    return model, context_length, generation_seed, checkpoint


# Sample new tokens, restricting each model input to its context window.
def sample_tokens(model, output_ids, context_length, temperature, generated_tokens):
    for i in range(generated_tokens):
        current_prompt = output_ids[:, -context_length:]

        with torch.no_grad():
            logits = model(current_prompt)
            last_logits = logits[:, -1, :]
            probabilities = torch.softmax(last_logits / temperature, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )


            output_ids = torch.cat([output_ids, next_token],dim=1)
    return output_ids


# Save generated text with the settings and checkpoint that produced it.
def save_sample(output_path, output_text, prompt, temperature, generated_tokens,
                generation_seed, checkpoint):
    header = (
        f"Prompt: {json.dumps(prompt, ensure_ascii=False)}\n"
        f"Temperature: {temperature}\n"
        f"Requested new tokens: {generated_tokens}\n"
        f"Seed: {generation_seed}\n"
        "Checkpoint: best_checkpoint.pt\n"
        f"Checkpoint step: {checkpoint['step']}\n"
        f"Validation loss: {checkpoint['validation_loss']}\n"
        "\n--- Generated text ---\n\n"
    )
    Path(output_path).write_text(header + output_text, encoding="utf-8")


# Rebuild the vocabulary, load the model, sample new tokens within its context limit, and print text.
def main(run_directory="checkpoints", prompt="Is this a dagger which I see",
         temperature=0.8, generated_tokens=1000, output_path=None):
    
    run_directory = Path(run_directory)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    bytes_to_tokens = load_merge_rules(run_directory / "merge_rules.json")
    vocabulary = build_decoder(bytes_to_tokens)
    num_tokens = 256 + len(bytes_to_tokens)
    model, context_length, generation_seed, checkpoint = load_model(
        run_directory, num_tokens, device
    )

    # Reset after model construction so only token sampling uses this sequence.
    torch.manual_seed(generation_seed)
    if device.type == "mps":
        torch.mps.manual_seed(generation_seed)

    output_ids = torch.tensor(
        encode_sequence(prompt, bytes_to_tokens),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    output_ids = sample_tokens(
        model, output_ids, context_length, temperature, generated_tokens
    )
    output_text = decode_sequence(output_ids[0].tolist(), vocabulary)

    print(output_text)
    if output_path is not None:
        save_sample(
            output_path, output_text, prompt, temperature, generated_tokens,
            generation_seed, checkpoint,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from a saved run.")
    parser.add_argument("--run", default="checkpoints", help="Directory containing model.pt and merge_rules.json")
    parser.add_argument("--prompt", default="Is this a dagger which I see", help="Starting text")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (positive)")
    parser.add_argument("--tokens", type=int, default=500, help="Number of new tokens to generate")
    args = parser.parse_args()
    main(args.run, prompt=args.prompt, temperature=args.temperature, generated_tokens=args.tokens)
