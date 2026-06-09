import sys
import os
from typing import List, Optional
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from helpers import FakeTextBlock, FakeToolUseBlock, FakeMessage  # noqa: F401


# ---------------------------------------------------------------------------
# VectorStore mock fixtures (used by unit tests)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Test data fixtures (used by API-level tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_query():
    return "What topics are covered in Python Basics?"


@pytest.fixture
def sample_session_id():
    return "session_test_1"


@pytest.fixture
def populated_analytics():
    return {
        "total_courses": 2,
        "course_titles": ["Python Basics", "FastAPI Course"],
    }


@pytest.fixture
def empty_analytics():
    return {
        "total_courses": 0,
        "course_titles": [],
    }


# ---------------------------------------------------------------------------
# RAGSystem mock (used by API-level tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_system(populated_analytics):
    mock = MagicMock()
    mock.session_manager.create_session.return_value = "session_1"
    mock.query.return_value = (
        "Python Basics covers variables, data types, and control flow.",
        ["python_basics.txt::lesson_1", "python_basics.txt::lesson_2"],
    )
    mock.get_course_analytics.return_value = populated_analytics
    return mock


# ---------------------------------------------------------------------------
# Test app — mirrors app.py routes without the ../frontend static-file mount
# ---------------------------------------------------------------------------

@pytest.fixture
def test_app(mock_rag_system):
    app = FastAPI(title="Course Materials RAG System")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[str]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id
            if not session_id:
                session_id = mock_rag_system.session_manager.create_session()
            answer, sources = mock_rag_system.query(request.query, session_id)
            return QueryResponse(answer=answer, sources=sources, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = mock_rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


@pytest.fixture
def client(test_app):
    with TestClient(test_app) as c:
        yield c
