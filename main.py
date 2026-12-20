import argparse
import math
from pathlib import Path

from config import NUM_STEPS, LEARNING_RATE, TRAIN_SEED
from experiment import get_next_run_id
from generate import main as generate
from train import main as train


def main():
    parser = argparse.ArgumentParser(description="Transformer command-line interface.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train a model using config.py")
    train_parser.add_argument("--name", help="Optional description appended to the sequential run number")
    train_parser.add_argument("--no-summary", action="store_true", help="Skip adding this run to runs.csv")
    train_parser.add_argument("--num-steps", type=int, default=NUM_STEPS,
                              help="Number of training steps (default: config.NUM_STEPS)")
    train_parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE,
                              help="Optimizer learning rate (default: config.LEARNING_RATE)")
    train_parser.add_argument("--train-seed", type=int, default=TRAIN_SEED,
                              help="Model initialization and training sampling seed (default: config.TRAIN_SEED)")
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
        if tokenizer_path is not None and not Path(tokenizer_path).is_file():
            parser.error(
                f"Tokenizer not found: {tokenizer_path}. "
                "Use --tokenizer <path> to select saved rules or --new-tokenizer to learn new ones."
            )
        run_id = get_next_run_id()
        folder_name = f"{run_id:03d}"
        if args.name:
            folder_name += f"_{args.name}"
        train(folder_name, record_summary=not args.no_summary, tokenizer_path=tokenizer_path,
              num_steps=args.num_steps, learning_rate=args.learning_rate, train_seed=args.train_seed)
        run_directory = Path("runs") / folder_name
        generate(run_directory, generated_tokens=500,
                 output_path=run_directory / "sample.txt")
    elif args.command == "generate":
        generate(args.run, prompt=args.prompt, temperature=args.temperature, generated_tokens=args.tokens)


if __name__ == "__main__":
    main()
