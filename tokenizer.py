# Character-level tokenization: build a vocabulary and convert between text and token IDs.

from pathlib import Path
from collections import Counter
from itertools import pairwise


def byte_level_bpe(training_text):
    tokenised_sequence = list(training_text.encode("utf-8"))

    if len(tokenised_sequence) <= 1:
        return {}, 256

    neighbouring_tokens = [(left,right) for left,right in zip (tokenised_sequence,tokenised_sequence[1:])] 
    ordered_counts = Counter(neighbouring_tokens).most_common()
    merge_rules = {}
    new_token = 256
    i = 0


    while len(tokenised_sequence)> 1 and ordered_counts[0][1] > 1:
        merge_rules[ordered_counts[0][0]] = new_token + i
        new_sequence = []

        skip_next = False
        for j,(left_token, right_token) in enumerate(pairwise(tokenised_sequence)):
            if skip_next: 
                skip_next = False
                continue

            if ordered_counts[0][0][0] == left_token and ordered_counts[0][0][1] == right_token:
                new_sequence.append(new_token + i)
                skip_next = True
            else:
                new_sequence.append(left_token)

        if not skip_next:
            new_sequence.append(tokenised_sequence[-1])

        tokenised_sequence = new_sequence
        neighbouring_tokens = [(left,right) for left,right in zip (tokenised_sequence,tokenised_sequence[1:])]
        ordered_counts = Counter(neighbouring_tokens).most_common()
        i+=1


    return merge_rules, new_token + i 




# Convert text to token IDs; characters outside the vocabulary raise a KeyError.
def encode_sequence(text, byte_mapping):
    if text == "":
        return []

    tokenised_sequence = list(text.encode("utf-8"))

    for mapping in byte_mapping:
        new_sequence = []
        skip_next = False
        for j,(left_token, right_token) in enumerate(pairwise(tokenised_sequence)):
            if skip_next: 
                skip_next = False
                continue

            if mapping[0] == left_token and mapping[1] == right_token:
                new_sequence.append(byte_mapping[mapping])
                skip_next = True
            else:
                new_sequence.append(left_token)

        if not skip_next:
            new_sequence.append(tokenised_sequence[-1])

        tokenised_sequence = new_sequence

    return tokenised_sequence





# Convert token IDs back to a string using the reverse vocabulary mapping.
def decode_sequence(tokens, byte_mapping):
    for key, value in reversed(list(byte_mapping.items())):
        new_token_sequence = []
        for token in tokens:
            if value == token:
                new_token_sequence.extend([key[0],key[1]])
            else:
                new_token_sequence.append(token)

        tokens = new_token_sequence

    return bytes(tokens).decode("utf-8",errors="replace")

    


# Check that encoding and decoding the sample text recovers the original string.
def tokenize():
    training_text = "hello hello hello"
    merge_rules, _ = byte_level_bpe(training_text)

    # Reuse the learned rules on new text, including an unseen character.
    text = "hello café!"
    tokens = encode_sequence(text, merge_rules)
    decoded_text = decode_sequence(tokens, merge_rules)

    print("Merge rules:", merge_rules)
    print("Original:", text)
    print("Token IDs:", tokens)
    print("Decoded:", decoded_text)
    assert decoded_text == text

if __name__ == "__main__":
    tokenize()
