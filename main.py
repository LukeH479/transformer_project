# Command-line entry point for training and generation: parse options, start training
# with its saved settings and results, or generate text from an existing run's best checkpoint.
# After training finishes, automatically generate and save a sample in the new run folder.
import argparse
import json
import math
from pathlib import Path

from transformer.config import NUM_STEPS, PEAK_LEARNING_RATE, TRAIN_SEED, WARMUP_PERCENT, EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, CONTEXT_LENGTH, GRAD_CLIP_NORM, PATIENCE
from transformer.experiment import get_next_run_id
from transformer.generate import main as generate
from transformer.train import main as train


def main():
    parser = argparse.ArgumentParser(description="Transformer command-line interface.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train a model using transformer/config.py")
    train_parser.add_argument("--name", help="Optional description appended to the sequential run number")
    train_parser.add_argument("--comment", default="", help="Purpose or hypothesis of this training run")
    train_parser.add_argument("--restart-from", help="Previous run directory")
    train_parser.add_argument("--no-summary", action="store_true", help="Skip adding this run to runs.csv")
    train_parser.add_argument("--num-steps", type=int, default=NUM_STEPS,
                              help="Number of training steps (default: config.NUM_STEPS)")
    train_parser.add_argument("--patience", type=int, default=PATIENCE,
                              help="Positive number of consecutive validation checks without improvement before stopping (default: config.PATIENCE)")
    train_parser.add_argument("--peak-learning-rate", type=float, default=PEAK_LEARNING_RATE,
                              help="Peak learning rate (default: config.PEAK_LEARNING_RATE)")
    train_parser.add_argument("--grad-clip-norm", type=float, default=GRAD_CLIP_NORM,
                              help="Maximum combined gradient norm (default: config.GRAD_CLIP_NORM)")
    train_parser.add_argument("--warmup-percent", type=float, default=WARMUP_PERCENT,
                              help="Percentage of training steps used for warmup, from 0 to below 100; 0 skips warmup (default: config.WARMUP_PERCENT)")
    train_parser.add_argument("--train-seed", type=int, default=TRAIN_SEED,
                              help="Model initialization and training sampling seed (default: config.TRAIN_SEED)")
    train_parser.add_argument("--embedding-dim", type=int, default=EMBEDDING_DIM,
                              help="Token embedding width (default: config.EMBEDDING_DIM)")
    train_parser.add_argument("--num-heads", type=int, default=NUM_HEADS,
                              help="Attention heads per block (default: config.NUM_HEADS)")
    train_parser.add_argument("--num-layers", type=int, default=NUM_LAYERS,
                              help="Number of transformer blocks (default: config.NUM_LAYERS)")
    train_parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH,
                              help="Maximum tokens per sequence (default: config.CONTEXT_LENGTH)")

    
    tokenizer_options = train_parser.add_mutually_exclusive_group()
    tokenizer_options.add_argument("--tokenizer", default="tokenizers/shakespeare.json",
                                   help="Saved tokenizer to reuse (default: tokenizers/shakespeare.json)")
    tokenizer_options.add_argument("--new-tokenizer", action="store_true",
                                   help="Learn new BPE rules for this run instead of loading saved rules")

    
    generate_parser = commands.add_parser("generate", help="Generate text from a saved run")
    generate_parser.add_argument("--run", default="checkpoints", help="Directory containing model.pt and merge_rules.json")
    generate_parser.add_argument("--prompt", default="Is this a dagger which I see", help="Starting text")
    generate_parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (positive)")
    generate_parser.add_argument("--tokens", type=int, default=500, help="Number of new tokens to generate")
    args = parser.parse_args()
    if args.command == "train":
        tokenizer_path = None if args.new_tokenizer else args.tokenizer
        if args.restart_from is not None:
            previous_run = Path(args.restart_from)
            saved_config = json.loads((previous_run / "config.json").read_text(encoding="utf-8"))
            args.embedding_dim = saved_config["EMBEDDING_DIM"]
            args.num_heads = saved_config["NUM_HEADS"]
            args.num_layers = saved_config["NUM_LAYERS"]
            args.context_length = saved_config["CONTEXT_LENGTH"]
            tokenizer_path = previous_run / "merge_rules.json"
        if tokenizer_path is not None and not Path(tokenizer_path).is_file():
            parser.error(
                f"Tokenizer not found: {tokenizer_path}. "
                "Use --tokenizer <path> to select saved rules or --new-tokenizer to learn new ones."
            )
        run_id = get_next_run_id()
        folder_name = f"{run_id:03d}"
        if args.name:
            folder_name += f"-{args.name}"
        train(folder_name, record_summary=not args.no_summary, tokenizer_path=tokenizer_path,
              num_steps=args.num_steps, peak_learning_rate=args.peak_learning_rate,
              train_seed=args.train_seed, warmup_percent=args.warmup_percent,
              embedding_dim=args.embedding_dim, num_heads=args.num_heads,
              num_layers=args.num_layers, context_length=args.context_length,
              grad_clip_norm=args.grad_clip_norm, restart_from=args.restart_from,
              comment=args.comment, patience=args.patience)
        run_directory = Path("runs") / folder_name
        generate(run_directory, generated_tokens=500,
                 output_path=run_directory / "sample.txt")
    elif args.command == "generate":
        generate(args.run, prompt=args.prompt, temperature=args.temperature, generated_tokens=args.tokens)


if __name__ == "__main__":
    main()
