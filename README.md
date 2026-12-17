# Text Search Engine in Python

An in-memory search engine: it reads text files, builds an inverted index, and
ranks documents against a query with TF-IDF and cosine similarity. Python 3.10+,
standard library only.

## The problem

Searching by scanning every file is O(total text) per query. An inverted index
does the work once, at index time, so a query only touches the documents that
contain its words. This is the core idea behind every search engine, from
Lucene to the search box in a wiki.

## Design

Three stages:

**1. Tokenize** (`textsearch/tokenizer.py`)

Text is split on every character that is not a letter or a digit, and each token
is lowercased. `"Binary, search!"` becomes `["binary", "search"]`.

**2. Index** (`textsearch/index.py`)

For each document the tokenizer output is counted into a term frequency map.
Every distinct term gets a posting list: the documents that contain it, each
with its term frequency.

```
"binary" -> [Posting(doc=0, tf=2), Posting(doc=3, tf=1)]
"tree"   -> [Posting(doc=0, tf=3)]
```

`build()` then computes, for every term:

- `idf(t) = log((N + 1) / (df(t) + 1)) + 1` - smoothed inverse document
  frequency, so a term that appears in most documents counts for less.
- the weight of a term in a document: `(1 + log(tf)) * idf(t)` - sublinear term
  frequency, so the tenth occurrence of a word counts much less than the second.

It also stores the length of each document vector, `sqrt(sum(weight^2))`.

**3. Rank**

A query is tokenized the same way. Documents must contain **every** query term
(AND semantics), so the posting lists are intersected. Each surviving document
is scored with cosine similarity:

```
score(d, q) = sum over terms (q_weight * d_weight) / (|q| * |d|)
```

Results are sorted by score, best first, and truncated to the requested limit.
Cosine similarity is bounded by 1, and dividing by the document norm stops long
documents from winning just because they contain more words.

## Complexity

| Step | Cost |
| --- | --- |
| Index one document | O(tokens in document) |
| `build()` | O(number of postings) |
| Query with terms t1..tk | O(sum of df(ti)) plus sorting the matching documents |
| Snippet | O(document length) |

Memory is O(number of postings + total text), because document text is kept for
snippets.

## Usage

```bash
python3 -m textsearch <file-or-directory> [--top N] <query terms...>

python3 -m textsearch docs "binary search tree"
python3 -m textsearch docs --top 3 "sorting array"
```

Example output:

```
$ python3 -m textsearch docs "binary search tree"
Indexed 3 document(s), 130 distinct term(s)
Query: binary search tree

 1. score 0.3993  docs/trees.txt
    Binary search trees
===================

A binary search tree stores keys so that every key in the left subtree is
small...
```

The package can also be used as a library:

```python
from textsearch import InvertedIndex

index = InvertedIndex()
index.add_document("notes.txt", open("notes.txt").read())
index.build()

for hit in index.search("hash table", limit=5):
    print(hit.doc, hit.score)
```

## Tests

```bash
make check      # python3 -m unittest discover -s tests -t . -v
```

`tests/` covers:

- tokenizing: punctuation, digits, underscores, empty input, lowercasing
- document and term counts
- AND semantics: a document must contain every query term
- case-insensitive queries giving identical results
- unknown terms and empty queries returning nothing
- a document that repeats a term outranking one that mentions it once
- rare terms carrying a higher idf than common ones
- the result limit, including a limit of 0
- snippets containing the query term
- searching before `build()` returning nothing, and the rebuild requirement
  after adding a document

## Limits and possible next steps

- No stemming or stop-word list, so `search` and `searching` are different
  terms. Porter stemming would be the next addition.
- No positional index, so phrase queries (`"binary search tree"`) are treated as
  an AND of the words, not as an ordered phrase.
- The whole index lives in memory and is rebuilt on start. A real system would
  write segments to disk and merge them.
- Single-threaded; indexing could be parallelized per document with
  `concurrent.futures`.
