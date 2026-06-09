"""
Integration-style tests for RAGSystem.query().

Mocked: anthropic.Anthropic, chromadb.PersistentClient, SentenceTransformerEmbeddingFunction.
No real API calls or disk I/O.

The critical test is test_max_results_zero_causes_search_error, which reproduces
the exact failure condition created by MAX_RESULTS=0 in config.py.
"""
import pytest
from unittest.mock import MagicMock, patch

from helpers import (
    make_tool_use_response, make_final_text_response,
    make_general_knowledge_response,
)


@pytest.fixture
def mock_config():
    cfg = MagicMock()
    cfg.AZURE_ENDPOINT = "https://fake.endpoint.com/anthropic/"
    cfg.AZURE_API_KEY = "fake-key"
    cfg.ANTHROPIC_MODEL = "claude-sonnet-4-6"
    cfg.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    cfg.CHUNK_SIZE = 800
    cfg.CHUNK_OVERLAP = 100
    cfg.MAX_RESULTS = 5
    cfg.MAX_HISTORY = 2
    cfg.CHROMA_PATH = "./test_chroma_db"
    return cfg


@pytest.fixture
def chroma_collection_with_content():
    col = MagicMock()
    col.query.return_value = {
        "documents": [["RAG stands for Retrieval-Augmented Generation..."]],
        "metadatas": [[{"course_title": "Introduction to RAG", "lesson_number": 1}]],
        "distances": [[0.12]],
    }
    col.get.return_value = {
        "ids": ["Introduction to RAG"],
        "metadatas": [{"title": "Introduction to RAG", "lesson_link": "https://example.com/1", "lessons_json": "[]", "lesson_count": 1, "instructor": "Test", "course_link": "https://example.com"}],
    }
    return col


@pytest.fixture
def chroma_collection_empty():
    col = MagicMock()
    col.query.return_value = {
        "documents": [[]], "metadatas": [[]], "distances": [[]]
    }
    col.get.return_value = {"ids": [], "metadatas": []}
    return col


def build_rag_system(mock_config, anthropic_client, chroma_collection):
    chroma_client = MagicMock()
    chroma_client.get_or_create_collection.return_value = chroma_collection

    with patch("ai_generator.anthropic.Anthropic", return_value=anthropic_client), \
         patch("vector_store.chromadb.PersistentClient", return_value=chroma_client), \
         patch("vector_store.chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
        import importlib
        import rag_system as rs_mod
        importlib.reload(rs_mod)
        return rs_mod.RAGSystem(mock_config)


class TestGeneralKnowledgeQueries:

    def test_general_query_returns_string(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.return_value = make_general_knowledge_response("4 courses.")
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        response, sources = system.query("What courses are available?")

        assert isinstance(response, str)
        assert len(response) > 0

    def test_general_query_returns_empty_sources(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.return_value = make_general_knowledge_response()
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        _, sources = system.query("What courses are available?")

        assert sources == []

    def test_general_query_does_not_touch_chroma(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.return_value = make_general_knowledge_response()
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        system.query("What is machine learning?")

        chroma_collection_empty.query.assert_not_called()

    def test_query_returns_str_and_list_tuple(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.return_value = make_general_knowledge_response()
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        result = system.query("test query")

        assert isinstance(result, tuple) and len(result) == 2
        assert isinstance(result[0], str)
        assert isinstance(result[1], list)


class TestContentQueryHappyPath:

    def test_content_query_makes_two_api_calls(self, mock_config, chroma_collection_with_content):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("RAG stands for..."),
        ]
        system = build_rag_system(mock_config, client, chroma_collection_with_content)

        response, _ = system.query("explain RAG")

        assert client.messages.create.call_count == 2
        assert isinstance(response, str)

    def test_content_query_returns_sources(self, mock_config, chroma_collection_with_content):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("RAG explanation"),
        ]
        system = build_rag_system(mock_config, client, chroma_collection_with_content)

        _, sources = system.query("explain RAG")

        assert len(sources) > 0
        assert "text" in sources[0]

    def test_sources_reset_between_queries(self, mock_config, chroma_collection_with_content):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("RAG answer"),
            make_general_knowledge_response("General answer"),
        ]
        system = build_rag_system(mock_config, client, chroma_collection_with_content)

        _, sources_first = system.query("explain RAG")
        _, sources_second = system.query("What is machine learning?")

        assert len(sources_first) > 0
        assert sources_second == []


class TestContentQueryFailurePaths:

    def test_max_results_zero_causes_search_error(self, mock_config, chroma_collection_empty):
        """
        PRIMARY ROOT CAUSE TEST.

        MAX_RESULTS=0 → VectorStore passes n_results=0 to ChromaDB
        → ChromaDB raises ValueError → caught as SearchResults.empty("Search error: ...")
        → CourseSearchTool returns that error string as the tool result
        → Claude receives the error and generates a failure message.

        This test reproduces the exact broken state from config.py.
        """
        mock_config.MAX_RESULTS = 0
        chroma_collection_empty.query.side_effect = ValueError(
            "n_results must be a positive integer"
        )

        client = MagicMock()
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("I was unable to find the requested content."),
        ]
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        response, _ = system.query("explain RAG")

        assert client.messages.create.call_count == 2
        second_kwargs = client.messages.create.call_args_list[1][1]
        tool_result_block = second_kwargs["messages"][2]["content"][0]
        assert "Search error" in tool_result_block["content"] or "n_results" in tool_result_block["content"]

    def test_empty_chroma_returns_graceful_response(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("I could not find content about that topic."),
        ]
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        response, _ = system.query("explain RAG")

        assert isinstance(response, str)
        assert client.messages.create.call_count == 2

    def test_query_with_session_id_returns_same_content(self, mock_config, chroma_collection_empty):
        client = MagicMock()
        client.messages.create.return_value = make_general_knowledge_response("4 courses.")
        system = build_rag_system(mock_config, client, chroma_collection_empty)

        response, _ = system.query("What courses exist?", session_id="session-abc")

        assert response == "4 courses."
