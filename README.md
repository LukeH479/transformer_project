# Transformer — Version 2

A personal learning project implementing a small decoder-only language model in PyTorch. Attention and transformer blocks are written explicitly so their behaviour can be understood and experimented with.

Version 1 used character-level tokenization and manually recorded experiments. Version 2 adds byte-level BPE tokenization and a repeatable workflow for training, selecting checkpoints, searching hyperparameters, and comparing runs.

This remains a small Shakespeare model for learning and experimentation. Generated text can reproduce dialogue structure and language patterns, but still contains invented words, repetition, and weak coherence.

## Setup

Run all commands from the project root. The code uses relative paths for datasets and run artifacts.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Training and generation automatically use Apple's MPS GPU backend when available, with CPU fallback. The current device selection does not use CUDA.

Download Tiny Shakespeare:

```bash
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o data/raw/shakespeare.txt
```

The dataset comes from [Andrej Karpathy's char-rnn repository](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). By default, the first 90% of the loaded text is used for training and the remaining 10% for validation. Each portion is tokenized separately before constructing next-token inputs and targets.

## Model and tokenizer

```text
BPE token IDs
    ↓
Token embeddings + learned position embeddings
    ↓
Transformer block × NUM_LAYERS
    ├── LayerNorm → causal multi-head attention → residual addition
    └── LayerNorm → Linear → GELU → Linear → residual addition
    ↓
Final LayerNorm → vocabulary logits
```

The feed-forward network expands to four times the embedding width and projects back. The model currently uses standard multi-head attention, LayerNorm, GELU, and learned positional embeddings.

The tokenizer starts with all 256 UTF-8 bytes and learns additional tokens by merging frequent adjacent pairs. Token pieces can span characters or cross word boundaries. Context length and generation length are measured in **tokens**, not characters.

Training loads the included `tokenizers/shakespeare.json` by default. To select another saved tokenizer, use `--tokenizer PATH`; to learn one from the training portion of the dataset, use `--new-tokenizer`. These options are mutually exclusive. The requested vocabulary limit applies when learning a tokenizer; loading saved rules determines the actual vocabulary independently of that limit.

Each finished run saves its own `merge_rules.json`. Generation uses those saved rules, so it does not need the original dataset. Unseen text can be encoded through base byte tokens; generated invalid UTF-8 sequences are decoded with replacement characters.

## Training

```bash
python main.py train --name baseline \
  --comment "Baseline model before further experiments"
```

A run receives the next global numeric ID and a new folder, such as `runs/001-baseline/`. Existing run folders are not reused. Use the actual folder printed by training in subsequent commands.

Defaults live in [transformer/config.py](transformer/config.py):

| Setting | Default |
| --- | --- |
| Batch size | 32 |
| Context length | 256 tokens |
| Requested tokenizer vocabulary limit | 1,024, including base bytes |
| Embedding width | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Maximum training steps | 5,000 |
| Peak learning rate | 0.0003 |
| Warmup | 5% of planned training steps |
| Gradient clipping norm | 1.0 |
| Evaluation interval | 250 steps |
| Validation batches per evaluation | 20 |
| Early-stopping patience | 4 validation checks |

CLI options override their corresponding defaults:

```bash
python main.py train --name wider \
  --embedding-dim 256 --num-layers 4 --num-heads 4 \
  --num-steps 4000 --peak-learning-rate 0.0003 \
  --warmup-percent 5 --patience 4
```

Embedding width must be divisible by the number of attention heads. Use positive training dimensions, step counts, and patience; warmup percentages should be from zero to below 100. Run `python main.py train --help` for the available options. Batch size and evaluation settings are currently configured in `transformer/config.py` rather than exposed as CLI flags.

Training samples random fixed-length chunks rather than iterating through complete epochs. AdamW updates the weights, with gradient clipping and a cosine learning-rate schedule. Warmup increases the rate from 10% of its peak; cosine decay then approaches 10% again. The warmup update count is rounded down, and zero skips warmup.

Validation uses a separate seeded generator that restarts at each evaluation. The checkpoint with the lowest recorded validation loss is saved. Training stops after `--patience` consecutive checks without improvement, or when it reaches `--num-steps`. At the default interval, patience four allows 1,000 updates without a new best loss. Early stopping does not shorten the planned learning-rate schedule in advance.

After successful training, the program records the summary and automatically generates 500 new tokens from the best checkpoint into the run's `sample.txt`. `--no-summary` skips the project-wide CSV entry while retaining the run artifacts and automatic sample.

### Quick smoke test

```bash
python main.py train --name v2-smoke \
  --num-steps 20 --embedding-dim 32 --num-layers 1 \
  --num-heads 2 --context-length 64 \
  --comment "Check training and automatic generation"
```

This checks the workflow; 20 updates will not train a useful language model.

### Continue an existing run

```bash
python main.py train --restart-from runs/001-baseline \
  --name continued --num-steps 2000
```

This creates a new run using the source run's **final** weights, optimizer state, batch-sampling state, architecture dimensions, and tokenizer. It starts a fresh learning-rate schedule for up to 2,000 additional updates; it does not reproduce an uninterrupted training schedule or restart from the best checkpoint. New run statistics count the new segment rather than cumulative training across both runs.

## Generation

```bash
python main.py generate --run runs/001-baseline \
  --prompt "Is this a dagger which I see" \
  --temperature 0.8 --tokens 500
```

Generation loads `best_checkpoint.pt`, its saved architecture settings, and the run's tokenizer. It prints the checkpoint step, validation loss, and generated text. The prompt must be nonempty and temperature positive. The model sees only its latest context window, while the full prompt and output are retained for decoding.

Manual CLI generation prints to the terminal; it does not automatically save a sample. Automatic post-training generation writes `sample.txt` with the prompt, temperature, requested new-token count, seed, checkpoint name, checkpoint step, validation loss, and text.

A run needs `best_checkpoint.pt` and `merge_rules.json` for generation. Older runs containing only `model.pt` are not supported by the current generation loader.

## Hyperparameter search

Edit [tune.json](tune.json) to define fixed values and lists of candidate values. Keys are exact training CLI flag names. For example:

```json
{
    "fixed": {
        "--num-steps": 1000,
        "--train-seed": 0,
        "--tokenizer": "tokenizers/shakespeare.json",
        "--warmup-percent": 5
    },
    "search": {
        "--peak-learning-rate": [0.0001, 0.0003, 0.001],
        "--num-layers": [2, 4],
        "--embedding-dim": [64, 128]
    }
}
```

The checked-in search settings may define a broader search than this example. Unspecified training options use their normal defaults.

Random search selects the requested number of unique configurations within that invocation:

```bash
python tune.py --search random --num-runs 12 \
  --comment "Explore learning rate, width, and depth"
```

Grid search trains every unique combination:

```bash
python tune.py --search grid --comment "Compare the complete search space"
```

Random is the default search method and requires `--num-runs`. Grid search does not accept that flag. Duplicate configurations are prevented within a session, but prior sessions are not excluded. Selected configurations are saved before training; the random-selection process itself currently has no configurable seed.

Runs execute sequentially through `main.py train`. Each session gets a numbered directory such as `tuning/001/`; its training runs use names such as `runs/016-tune-001/`. A session comment is saved once in its settings, separately from individual training-run comments.

A failed or cancelled training run stops the session and leaves the remaining entries pending. There is no session-resume command. Reports run automatically after all selected runs finish successfully, including runs that finish through early stopping.

## Reports and comparison

Regenerate reports without training again, including for a cancelled session:

```bash
python report.py --session tuning/001
```

| Session artifact | Contents |
| --- | --- |
| `settings.json` | Original search settings, search method, requested run count, and session comment |
| `runs.json` | Selected configurations, linked run directories, and pending/running/completed/failed statuses |
| `summary.csv` | Settings, completion details, model size, costs, best/final losses; completed runs ranked by best validation loss |
| `loss_curves.png` | Training and validation loss against step, with matching run colours across panels |
| `validation_loss_vs_duration.png` | Best validation loss against total training duration for completed runs |
| `validation_loss_vs_parameters.png` | Best validation loss against parameter count for completed runs |
| `samples.txt` | Existing run samples with run names and statuses; unavailable samples marked explicitly |

Reports retain failed and pending entries in the table. Loss curves include partial metrics when available; scatter plots use completed runs with the required measurements. Rerunning the report replaces its generated outputs and does not regenerate text.

Training loss is an average over the batches since the previous evaluation; validation loss evaluates the checkpoint at that step. They are not measurements of the same batches or exactly the same model state. Recorded training duration includes training and validation but excludes setup, checkpoint writing, and post-training generation.

Keep the tokenizer, dataset split, validation settings, and sampling settings consistent when comparing token losses and generated samples. Changing context length changes the validation windows even with the same seed. Different training budgets or model sizes also change the cost of a run. Historical character-level losses are not directly comparable to BPE losses.

Seeds make sampling repeatable, but do not guarantee identical results across devices or software versions. Reports do not currently enforce dataset/tokenizer compatibility. Metadata records a Git commit and a dirty-code flag, not a complete snapshot of uncommitted source code.

## Run artifacts

| File in `runs/<run-name>/` | Purpose |
| --- | --- |
| `config.json` | Effective defaults and overrides, maximum step budget, comment, and source run if continuing training |
| `metadata.json` | Loaded-text and ordered-tokenizer hashes, dataset path, split fraction/character position, actual vocabulary size, and Git commit/change flag |
| `metrics.csv` | Step, interval training loss, and sampled validation loss at each evaluation |
| `run_stats.json` | Parameter count, processed tokens, durations, best-checkpoint costs, completed steps, and early-stopping flag |
| `best_checkpoint.pt` | Best model weights, optimizer state, sampling state, step, and validation loss |
| `model.pt` | Final model weights, which may differ from the best checkpoint |
| `optimizer.pt` | Final optimizer state for continued training |
| `sampling_state.pt` | Final training batch-generator state |
| `merge_rules.json` | The tokenizer used by this run |
| `sample.txt` | Automatic best-checkpoint generation with its settings header |

Completed runs are also appended to the project-wide [runs.csv](runs.csv). New setting/statistic columns are added automatically; missing historical values remain blank. A cancelled run can retain partial metrics and a best checkpoint without having every final artifact listed above.

## Project layout

```text
main.py                  Training and generation CLI
tune.py                  Random/grid search and session tracking
report.py                Session summaries, plots, and combined samples
tune.json                Search space and fixed training flags
transformer/
  config.py              Shared model and training defaults
  model.py               Attention, transformer blocks, and language model
  tokenizer.py           BPE learning, encoding, decoding, and saved rules
  data.py                Text splits and random next-token batches
  train.py               Training, evaluation, scheduling, and checkpoint handling
  generate.py            Best-checkpoint loading, token sampling, and sample saving
  experiment.py          Run IDs, configuration, metadata, metrics, and CSV summaries
tests/                   Tokenizer correctness tests
tokenizers/              Reusable saved tokenizer rules
data/raw/                Downloaded training text
runs/                    Individual training artifacts
tuning/                  Session records and generated reports
runs.csv                 Project-wide run history
requirements.txt         Pinned dependencies
```

The virtual environment, downloaded data, run folders, tuning sessions, and legacy checkpoints are excluded from Git. A fresh checkout needs dependencies and the dataset before training, and a trained run before generation.

## Tests

```bash
python -m unittest discover -s tests
```

The current tests check tokenizer encoding against a reference implementation, merge priority, overlapping merges, and Unicode round trips.
