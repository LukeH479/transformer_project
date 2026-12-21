# Byte-level byte-pair encoding (BPE): learn reusable text pieces and map text to token IDs.
# Every UTF-8 byte has a base ID (0-255); training repeatedly merges frequent adjacent
# token pairs into new IDs (256 onwards). Pieces can cross word boundaries.
# byte_level_bpe learns the rules; encode_sequence applies saved rules to new text.
# build_decoder and decode_sequence turn IDs back into text; save/load preserve the rules.

from pathlib import Path
from collections import Counter
from itertools import pairwise
from collections import defaultdict

import json
import heapq

from transformer.config import VOCAB_SIZE

# Training helper: add or remove one adjacent-pair occurrence and update its count
# and heap priority in place. Positions identify the pair's left token.
def update_pair_occurrence(pair_counts, pair_heap, pair_positions, pair, left_index, change):
    if change == -1:
        pair_positions[pair].remove(left_index)
    elif change == 1:
        pair_positions[pair].add(left_index)
    else:
        raise ValueError("An occurrence change must be -1 or 1")

    # The dictionary holds the current count; heap entries can become outdated.
    new_count = pair_counts.get(pair, 0) + change

    if new_count == 0:
        # Old heap entries remain, but the selection loop will reject them.
        pair_counts.pop(pair,None)

    else:
        pair_counts[pair] = new_count
        # Push the new priority instead of searching the heap for the old one.
        heapq.heappush(pair_heap,(-new_count, pair))



# Training helper: replace one valid occurrence of the chosen pair with its new ID.
# Update the linked positions and neighbouring pair counts in place; skip occurrences
# invalidated by an earlier overlapping merge.
def merge_pair_occurrence(
    tokenised_sequence, active, previous_pos, next_pos,
    pair_counts, pair_heap, pair_positions, best_pair, left_index, next_token_id,
):
    left_token, right_token = best_pair
    # An earlier merge can invalidate an overlapping snapshot occurrence.
    if not active[left_index]:
        return
    right_index = next_pos[left_index]
    if right_index is None or not active[right_index]:
        return
    if (tokenised_sequence[left_index], tokenised_sequence[right_index]) != best_pair:
        return


    # Keep the merged token at the left slot and deactivate the right slot.
    tokenised_sequence[left_index] = next_token_id
    active[right_index] = False

    # Bypass the removed right slot, reconnect the following node, and
    # clear the removed node's links. The left node keeps its predecessor.
    following_index = next_pos[right_index]
    next_pos[left_index] = following_index
    if following_index is not None:
        previous_pos[following_index] = left_index
    previous_pos[right_index] = None
    next_pos[right_index] = None


    # Locally, L -> A -> B -> R becomes L -> M -> R.
    # Remove the A-B occurrence; saved left_token/right_token still hold A/B.
    update_pair_occurrence(
        pair_counts, pair_heap, pair_positions, best_pair, left_index, -1
    )

    # If L exists, replace edge L-A with L-M at L's stable position.
    pre_left_pos = previous_pos[left_index]
    if pre_left_pos is not None:
        L = tokenised_sequence[pre_left_pos]
        update_pair_occurrence(
            pair_counts, pair_heap, pair_positions,
            (L, left_token), pre_left_pos, -1
        )
        update_pair_occurrence(
            pair_counts, pair_heap, pair_positions,
            (L, next_token_id), pre_left_pos, 1
        )

    # If R exists, replace edge B-R with M-R, whose left position is now A's.
    if following_index is not None:
        R = tokenised_sequence[following_index]
        update_pair_occurrence(
            pair_counts, pair_heap, pair_positions,
            (right_token, R), right_index, -1
        )
        update_pair_occurrence(
            pair_counts, pair_heap, pair_positions,
            (next_token_id, R), left_index, 1
        )



# Learn merge rules by repeatedly merging the most frequent adjacent token pair.
# Stop at the vocabulary limit or when no pair occurs more than once. Return the
# (left ID, right ID) -> merged ID rules and the actual size, including 256 base bytes.
def byte_level_bpe(training_text, vocab_size=VOCAB_SIZE):
    # Start with UTF-8 bytes as token IDs 0-255. New merged IDs start at 256.
    tokenised_sequence = list(training_text.encode("utf-8"))
    # Increasing IDs record merge priority; insertion order also allows decoder construction.
    merge_rules = {}
    next_token_id = 256

    # Store each pair occurrence by its left position in the original array.
    # Positions stay fixed even when their tokens are merged or deactivated.
    pair_positions = defaultdict(set)

    for left_index, (left_token, right_token) in enumerate(pairwise(tokenised_sequence)):
        pair_positions[(left_token, right_token)].add(left_index)

    # Each stored position represents one adjacent occurrence, including overlaps.
    pair_counts = Counter({
        pair: len(positions)
        for pair, positions in pair_positions.items()
    })

    # A min-heap with negative counts returns the most frequent pair first.
    # Equal counts are resolved by the pair's token IDs.
    pair_heap = [
        (-count, pair)
        for pair, count in pair_counts.items()
    ]
    heapq.heapify(pair_heap)

    # Removed tokens keep their array slots but no longer belong to the sequence.
    active = [True for _ in range(len(tokenised_sequence))]

    # These arrays form a doubly linked list of active positions.
    # None marks the start/end; empty input produces empty link arrays.
    previous_pos = [i for i in range(len(tokenised_sequence)-1)]
    if tokenised_sequence:
        previous_pos.insert(0,None)

    next_pos = [i+1 for i in range(len(tokenised_sequence)-1)]
    if tokenised_sequence:
        next_pos.append(None)


    # Stop at the configured vocabulary limit, or earlier if pairs are too rare.
    while pair_heap and next_token_id < vocab_size:
        # Pop a candidate and restore its positive occurrence count.
        negative_count, best_pair = heapq.heappop(pair_heap)
        count = -negative_count

        # Count updates push new entries, so discard candidates with stale counts.
        if pair_counts.get(best_pair, 0) != count:
            continue

        # No remaining pair occurs often enough to learn another merge.
        if count <= 1:
            break

        # Every valid occurrence of this pair will use the same new token ID.
        merge_rules[best_pair] = next_token_id

        # Sort a snapshot to merge left to right while modifying the live sets.
        for left_index in sorted(pair_positions[best_pair]):
            merge_pair_occurrence(
                tokenised_sequence, active, previous_pos, next_pos,
                pair_counts, pair_heap, pair_positions,
                best_pair, left_index, next_token_id,
            )

        # Allocate a fresh ID for the next learned rule, not for each occurrence.
        next_token_id += 1


    # IDs are contiguous from zero, so the next unused ID is the vocabulary size.
    return merge_rules, next_token_id



# Encode text into a list of IDs using existing merge rules; do not learn new rules.
# Start with UTF-8 bytes and apply available merges in training-priority order.
# Bytes without a matching merge remain base tokens, so unseen text can still be encoded.
def encode_sequence(text, byte_mapping):
    if text == "":
        return []

    tokenised_sequence = list(text.encode("utf-8"))

    # Training allocates increasing token IDs, so smaller IDs mean earlier rules.
    # For the same rule, smaller positions merge first to handle overlaps.
    pair_heap = []
    for left_index, (left_token, right_token) in enumerate(pairwise(tokenised_sequence)):
        pair = (left_token, right_token)
        next_token_id = byte_mapping.get(pair)
        if next_token_id is not None:
            pair_heap.append((next_token_id, left_index, pair))
    heapq.heapify(pair_heap)

    # Keep stable array positions, just as in byte_level_bpe.
    active = [True for _ in range(len(tokenised_sequence))]
    previous_pos = [i for i in range(len(tokenised_sequence)-1)]
    previous_pos.insert(0,None)
    next_pos = [i+1 for i in range(len(tokenised_sequence)-1)]
    next_pos.append(None)

    while pair_heap:
        token_id, left_index, best_pair = heapq.heappop(pair_heap)

        # Neighbouring merges can leave outdated occurrences in the heap.
        if not active[left_index]:
            continue
        right_index = next_pos[left_index]
        if right_index is None or not active[right_index]:
            continue
        if (tokenised_sequence[left_index], tokenised_sequence[right_index]) != best_pair:
            continue

        # Keep the merged token at the left slot and bypass the right slot.
        tokenised_sequence[left_index] = token_id
        active[right_index] = False
        following_index = next_pos[right_index]
        next_pos[left_index] = following_index
        if following_index is not None:
            previous_pos[following_index] = left_index
        previous_pos[right_index] = None
        next_pos[right_index] = None

        # L -> A -> B -> R became L -> M -> R. Only L-M and M-R are new.
        pre_left_pos = previous_pos[left_index]
        for pair_left_index in (pre_left_pos, left_index):
            if pair_left_index is None:
                continue
            pair_right_index = next_pos[pair_left_index]
            if pair_right_index is None:
                continue
            pair = (
                tokenised_sequence[pair_left_index],
                tokenised_sequence[pair_right_index],
            )
            token_id = byte_mapping.get(pair)
            if token_id is not None:
                heapq.heappush(pair_heap,(token_id, pair_left_index, pair))

    return [
        token for index, token in enumerate(tokenised_sequence)
        if active[index]
    ]





# Build an ID -> bytes lookup by expanding each learned merge from earlier tokens.
# Keep bytes here because an individual token need not be a complete UTF-8 character.
def build_decoder(merge_rules):
    vocabulary = {i: bytes([i]) for i in range(256)}

    # Rules are stored in learning order, so their components already exist.
    for (left, right), token_id in merge_rules.items():
        vocabulary[token_id] = vocabulary[left] + vocabulary[right]

    return vocabulary


# Join token bytes before decoding UTF-8. Invalid byte sequences, which a model can
# generate, become replacement characters rather than raising a decoding error.
def decode_sequence(tokens, vocabulary):
    return b"".join(vocabulary[token] for token in tokens).decode(
        "utf-8", errors="replace"
    )

    


# Run a small demonstration: learn rules, encode new text, and check the decoded result.
# This runs when starting tokenizer.py directly, not when importing it for training.
def tokenize():
    training_text = "hello hello hello"
    merge_rules, _ = byte_level_bpe(training_text)

    # Reuse the learned rules on new text, including an unseen character.
    text = "hello café!"
    tokens = encode_sequence(text, merge_rules)
    decoded_text = decode_sequence(tokens, build_decoder(merge_rules))

    print("Merge rules:", merge_rules)
    print("Original:", text)
    print("Token IDs:", tokens)
    print("Decoded:", decoded_text)
    assert decoded_text == text


# Save ordered [left ID, right ID, merged ID] records as JSON so the same tokenizer
# can be reused without learning its vocabulary again.
def save_merge_rules(merge_rules, path):
    records = [
        [left, right, token_id]
        for (left,right), token_id in merge_rules.items()
    ]
    Path(path).write_text(json.dumps(records),encoding="utf-8")


# Restore the pair -> merged ID mapping from JSON, preserving its learning order.
def load_merge_rules(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        (left,right): token_id
        for left, right, token_id in records
    }

if __name__ == "__main__":
    tokenize()
