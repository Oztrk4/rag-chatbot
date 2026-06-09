import pytest
from unittest.mock import MagicMock
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional


# ---------------------------------------------------------------------------
# Test data fixtures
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
# RAGSystem mock
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_system(populated_analytics):
    """
    Fully-mocked RAGSystem.  Route handlers in test_app close over this
    object, so tests can adjust return values / side_effects freely.
    """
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
    """
    Lightweight FastAPI app that replicates the /api/* route logic from
    backend/app.py but skips the StaticFiles mount so tests don't require
    the frontend directory to exist.

    Route handlers close over mock_rag_system, so individual tests can
    configure return values / side_effects before issuing requests.
    """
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


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

@pytest.fixture
def client(test_app):
    """Synchronous TestClient; lifespan events run inside the context manager."""
    with TestClient(test_app) as c:
        yield c
