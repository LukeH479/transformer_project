from pathlib import Path


def generate_text_to_id_map(text):
    chars = sorted(set(text))
    return {char: i for i, char in enumerate(chars)}


def encode_sequence(text, text_to_id):
    encoding = []
    for char in text:
        encoding.append(text_to_id[char])
    return encoding


def decode_sequence(tokens, id_to_text):
    text = []
    for t in tokens:
        text.append(id_to_text[t])
    return "".join(text)


def tokenize():
    # text = Path("data/raw/shakespeare.txt").read_text(encoding="utf-8")
    text = "hello world!"
    text_to_id = generate_text_to_id_map(text)
    tokens = encode_sequence(text, text_to_id)
    print(tokens)
    id_to_text = {value: key for key, value in text_to_id.items()}
    decoded_text = decode_sequence(tokens, id_to_text)
    print(decoded_text)
    assert decoded_text == text

if __name__ == "__main__":
    tokenize()
