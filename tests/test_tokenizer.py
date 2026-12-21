import random
import unittest

from transformer.tokenizer import byte_level_bpe, build_decoder, decode_sequence, encode_sequence


def reference_encode(text, merge_rules):
    tokens = list(text.encode("utf-8"))
    for pair, token_id in merge_rules.items():
        new_sequence = []
        index = 0
        while index < len(tokens):
            if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                new_sequence.append(token_id)
                index += 2
            else:
                new_sequence.append(tokens[index])
                index += 1
        tokens = new_sequence
    return tokens


class EncoderTests(unittest.TestCase):
    def test_empty_single_byte_and_unseen_unicode(self):
        merge_rules, _ = byte_level_bpe("hello hello hello")
        for text in ("", "h", "hello café! 🐍", "aaaaaaa"):
            with self.subTest(text=text):
                tokens = encode_sequence(text, merge_rules)
                self.assertEqual(tokens, reference_encode(text, merge_rules))
                self.assertEqual(decode_sequence(tokens, build_decoder(merge_rules)), text)

    def test_overlapping_occurrences_merge_left_to_right(self):
        merge_rules = {(97, 97): 256, (256, 256): 257, (257, 256): 258}
        self.assertEqual(encode_sequence("aaaaaaa", merge_rules), [258, 97])

    def test_rule_priority_beats_position(self):
        merge_rules = {(98, 99): 256, (97, 98): 257, (97, 256): 258}
        self.assertEqual(encode_sequence("abc", merge_rules), [258])

    def test_matches_reference_with_learned_rules(self):
        rng = random.Random(0)
        for _ in range(200):
            training_text = "".join(rng.choices("aabc é🐍", k=150))
            merge_rules, _ = byte_level_bpe(training_text, vocab_size=300)
            text = "".join(rng.choices("aabc é🐍!", k=rng.randrange(100)))
            with self.subTest(training_text=training_text, text=text):
                tokens = encode_sequence(text, merge_rules)
                self.assertEqual(tokens, reference_encode(text, merge_rules))
                self.assertEqual(decode_sequence(tokens, build_decoder(merge_rules)), text)


if __name__ == "__main__":
    unittest.main()
