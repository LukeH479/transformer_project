# Character-level tokenization: build a vocabulary and convert between text and token IDs.

from pathlib import Path
from collections import Counter
from itertools import pairwise
from collections import defaultdict

import json
import heapq

from config import VOCAB_SIZE

def update_pair_occurrence(pair_counts, pair_heap, pair_positions, pair, left_index, change):
    # Keep occurrence positions and counts in sync for one added/removed edge.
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



def merge_pair_occurrence(
    tokenised_sequence, active, previous_pos, next_pos,
    pair_counts, pair_heap, pair_positions, best_pair, left_index, next_token_id,
):
    # Validate and merge one occurrence, updating only its local neighbourhood.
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



def byte_level_bpe(training_text, vocab_size=VOCAB_SIZE):
    # Start with UTF-8 bytes as token IDs 0-255. New merged IDs start at 256.
    tokenised_sequence = list(training_text.encode("utf-8"))
    # Insertion order records the priority in which encoding applies the rules.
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


def save_merge_rules(merge_rules, path):
    records = [
        [left, right, token_id]
        for (left,right), token_id in merge_rules.items()
    ]
    Path(path).write_text(json.dumps(records),encoding="utf-8")


def load_merge_rules(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        (left,right): token_id
        for left, right, token_id in records
    }

if __name__ == "__main__":
    tokenize()
