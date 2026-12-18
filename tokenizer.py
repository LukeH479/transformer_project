# Character-level tokenization: build a vocabulary and convert between text and token IDs.

from pathlib import Path


# Assign each distinct character a token ID using a sorted vocabulary.
def generate_text_to_id_map(text):
    chars = sorted(set(text))
    return {char: i for i, char in enumerate(chars)}


# Convert text to token IDs; characters outside the vocabulary raise a KeyError.
def encode_sequence(text, text_to_id):
    encoding = []
    for char in text:
        encoding.append(text_to_id[char])
    return encoding


# Convert token IDs back to a string using the reverse vocabulary mapping.
def decode_sequence(tokens, id_to_text):
    text = []
    for t in tokens:
        text.append(id_to_text[t])
    return "".join(text)


# Check that encoding and decoding the sample text recovers the original string.
def tokenize():
    text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")
    text = "hello world!"
    text_to_id = generate_text_to_id_map(text)
    tokens = encode_sequence(text, text_to_id)
    id_to_text = {value: key for key, value in text_to_id.items()}
    decoded_text = decode_sequence(tokens, id_to_text)
    assert decoded_text == text

if __name__ == "__main__":
    tokenize()
