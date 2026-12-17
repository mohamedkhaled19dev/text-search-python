"""Turning raw text into lowercase word tokens."""

from __future__ import annotations

import re

# A token is a run of letters and digits. Underscores and punctuation separate
# tokens, so "binary_search!" gives {"binary", "search"}.
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens.

    >>> tokenize("Binary, search! 42 times")
    ['binary', 'search', '42', 'times']
    """
    return _TOKEN_PATTERN.findall(text.lower())
