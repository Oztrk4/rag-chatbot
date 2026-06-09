import sys
import os
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from helpers import FakeTextBlock, FakeToolUseBlock, FakeMessage  # noqa: F401 — re-exported for tests


@pytest.fixture
def mock_vector_store():
    from vector_store import SearchResults
    store = MagicMock()
    store.search.return_value = SearchResults(
        documents=["RAG stands for Retrieval-Augmented Generation..."],
        metadata=[{"course_title": "Introduction to RAG", "lesson_number": 1}],
        distances=[0.12],
    )
    store.get_lesson_link.return_value = "https://example.com/lesson/1"
    return store


@pytest.fixture
def mock_vector_store_empty():
    from vector_store import SearchResults
    store = MagicMock()
    store.search.return_value = SearchResults(documents=[], metadata=[], distances=[])
    store.get_lesson_link.return_value = None
    return store


@pytest.fixture
def mock_vector_store_error():
    from vector_store import SearchResults
    store = MagicMock()
    store.search.return_value = SearchResults(
        documents=[], metadata=[], distances=[],
        error="Search error: n_results must be a positive integer",
    )
    return store


@pytest.fixture
def mock_vector_store_no_course():
    from vector_store import SearchResults
    store = MagicMock()
    store.search.return_value = SearchResults(
        documents=[], metadata=[], distances=[],
        error="No course found matching 'nonexistent course'",
    )
    return store


@pytest.fixture
def mock_anthropic_client():
    return MagicMock()
