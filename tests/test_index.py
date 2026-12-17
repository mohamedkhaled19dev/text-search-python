import unittest

from textsearch.index import InvertedIndex
from textsearch.tokenizer import tokenize


def sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(
        "trees.txt",
        "A binary search tree keeps keys in order. Searching a binary search "
        "tree visits one node per level.",
    )
    index.add_document("lists.txt", "A linked list stores nodes with pointers to the next node.")
    index.add_document(
        "sorting.txt", "Merge sort splits the array and merges the sorted halves. Sorting is stable."
    )
    index.add_document("hashing.txt", "A hash table maps keys to buckets using a hash function.")
    index.build()
    return index


class IndexTests(unittest.TestCase):
    def test_counts(self):
        index = sample_index()
        self.assertEqual(index.document_count, 4)
        self.assertGreater(index.term_count, 20)
        self.assertTrue(index.built)
        self.assertEqual(index.length(0), len(tokenize(index.text(0))))

    def test_query_must_match_every_term(self):
        index = sample_index()

        results = index.search("linked list")
        self.assertEqual(len(results), 1)
        self.assertEqual(index.label(results[0].doc), "lists.txt")

        # "linked" and "hash" never appear in the same document.
        self.assertEqual(index.search("linked hash"), [])

    def test_query_is_case_insensitive(self):
        index = sample_index()
        lower = index.search("binary tree")
        upper = index.search("BINARY TREE")
        self.assertTrue(lower)
        self.assertEqual([hit.doc for hit in lower], [hit.doc for hit in upper])
        self.assertAlmostEqual(lower[0].score, upper[0].score)

    def test_unknown_and_empty_queries_return_nothing(self):
        index = sample_index()
        self.assertEqual(index.search("quantum"), [])
        self.assertEqual(index.search("binary quantum"), [])
        self.assertEqual(index.search(""), [])
        self.assertEqual(index.search("   "), [])

    def test_repeated_term_ranks_higher(self):
        index = InvertedIndex()
        index.add_document("repeated.txt", "cache cache cache cache eviction policy")
        index.add_document("single.txt", "cache eviction policy and other notes")
        index.build()

        results = index.search("cache")
        self.assertEqual(len(results), 2)
        self.assertEqual(index.label(results[0].doc), "repeated.txt")
        self.assertGreater(results[0].score, results[1].score)
        self.assertLessEqual(results[0].score, 1.0 + 1e-9)

    def test_rare_term_has_higher_idf(self):
        index = InvertedIndex()
        index.add_document("common.txt", "the the the the the the the common word")
        index.add_document("rare.txt", "the rare word appears here")
        index.build()

        self.assertGreater(index.idf("rare"), index.idf("the"))

    def test_limit(self):
        index = InvertedIndex()
        for number in range(5):
            index.add_document(f"doc{number}.txt", "shared term in document")
        index.build()

        self.assertEqual(len(index.search("shared", limit=3)), 3)
        self.assertEqual(len(index.search("shared", limit=10)), 5)
        self.assertEqual(index.search("shared", limit=0), [])

    def test_snippet_shows_query_context(self):
        text = (
            "This document explains how a binary search tree keeps its keys sorted, and how "
            "insertion and lookup walk down the tree."
        )
        snippet = InvertedIndex.make_snippet(text, "search", width=40)
        self.assertTrue(snippet)
        self.assertIn("search", snippet)
        self.assertLess(len(snippet), len(text))

    def test_search_before_build_returns_nothing(self):
        index = InvertedIndex()
        index.add_document("a.txt", "binary search")
        self.assertEqual(index.search("binary"), [])

    def test_adding_a_document_requires_rebuild(self):
        index = InvertedIndex()
        index.add_document("a.txt", "binary search")
        index.build()
        self.assertEqual(len(index.search("binary")), 1)

        index.add_document("b.txt", "binary search again")
        self.assertFalse(index.built)
        index.build()
        self.assertEqual(len(index.search("binary")), 2)


if __name__ == "__main__":
    unittest.main()
