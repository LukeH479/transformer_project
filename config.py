# Shared model dimensions, batch settings, and training and evaluation step counts.

BATCH_SIZE = 32
CONTEXT_LENGTH = 256
# Maximum tokenizer vocabulary, including the 256 base byte tokens.
VOCAB_SIZE = 1024
EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4

NUM_STEPS = 50
NUM_EVAL_STEPS = 5
EVAL_INTERVAL = 10
