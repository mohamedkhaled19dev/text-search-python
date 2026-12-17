import unittest

from textsearch.tokenizer import tokenize


class TokenizerTests(unittest.TestCase):
    def test_splits_on_punctuation_and_lowercases(self):
        self.assertEqual(tokenize("Hello, World! 42 times"), ["hello", "world", "42", "times"])

    def test_empty_and_punctuation_only_input(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   ... !!! "), [])

    def test_underscore_separates_tokens(self):
        self.assertEqual(tokenize("binary_search_tree"), ["binary", "search", "tree"])

    def test_numbers_are_kept(self):
        self.assertEqual(tokenize("2027 intern"), ["2027", "intern"])


if __name__ == "__main__":
    unittest.main()
