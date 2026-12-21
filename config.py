# Shared model dimensions, batch settings, and training and evaluation step counts.

BATCH_SIZE = 32
CONTEXT_LENGTH = 256
# Maximum tokenizer vocabulary, including the 256 base byte tokens.
VOCAB_SIZE = 1024
EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4


# Total training batches and optimizer updates in one run.
NUM_STEPS = 5000
# Validation batches to average for each evaluation; no weight updates.
NUM_EVAL_STEPS = 20
# Run validation and print losses every this many training steps.
EVAL_INTERVAL = 250
# Consecutive validation checks without improvement before stopping training.
PATIENCE = 4

PEAK_LEARNING_RATE = 3e-4
# Maximum combined gradient norm before each optimizer update.
GRAD_CLIP_NORM = 1.0
# Percentage of training updates spent increasing the learning rate; 0 skips warmup.
WARMUP_PERCENT = 5

# What fraction of the data is used for training
SPLIT_SIZE = 0.9

# Model initialization and training batch sampling.
TRAIN_SEED = 0
# Keep fixed when comparing runs so validation selects the same batches.
VALIDATION_SEED = 0
# Keep fixed for repeatable generated samples.
GENERATION_SEED = 0
