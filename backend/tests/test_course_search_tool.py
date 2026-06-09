"""
Unit tests for CourseSearchTool.execute().

VectorStore is fully mocked — no ChromaDB I/O.
The key diagnostic test is test_execute_returns_error_string_when_search_fails,
which documents that a SearchResults.error is silently forwarded to Claude
instead of being raised, masking the root cause of 'query failed' responses.
"""
import pytest
from search_tools import CourseSearchTool
from vector_store import SearchResults


class TestCourseSearchToolExecute:

    def test_execute_returns_formatted_string_on_success(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        result = tool.execute(query="explain RAG")

        assert isinstance(result, str)
        assert len(result) > 0
        assert "Search error" not in result
        assert "No relevant content found" not in result

    def test_execute_calls_store_search_with_correct_query(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        tool.execute(query="explain RAG")

        mock_vector_store.search.assert_called_once_with(
            query="explain RAG",
            course_name=None,
            lesson_number=None,
        )

    def test_execute_passes_course_name_filter(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        tool.execute(query="retrieval", course_name="Introduction to RAG")

        mock_vector_store.search.assert_called_once_with(
            query="retrieval",
            course_name="Introduction to RAG",
            lesson_number=None,
        )

    def test_execute_passes_lesson_number_filter(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        tool.execute(query="retrieval", lesson_number=3)

        mock_vector_store.search.assert_called_once_with(
            query="retrieval",
            course_name=None,
            lesson_number=3,
        )

    def test_execute_returns_no_content_message_when_empty(self, mock_vector_store_empty):
        tool = CourseSearchTool(mock_vector_store_empty)
        result = tool.execute(query="explain RAG")

        assert "No relevant content found" in result

    def test_execute_returns_error_string_when_search_fails(self, mock_vector_store_error):
        """
        ROOT CAUSE DIAGNOSTIC.

        When VectorStore.search() returns SearchResults with .error set
        (triggered by MAX_RESULTS=0 causing ChromaDB ValueError),
        CourseSearchTool.execute() returns the raw error string instead of raising.

        That string is forwarded to Claude as the tool result, and Claude
        responds with a failure message — this is the 'query failed' root cause.
        """
        tool = CourseSearchTool(mock_vector_store_error)
        result = tool.execute(query="explain RAG")

        assert isinstance(result, str)
        assert "Search error" in result

    def test_execute_returns_course_not_found_message(self, mock_vector_store_no_course):
        tool = CourseSearchTool(mock_vector_store_no_course)
        result = tool.execute(query="retrieval", course_name="nonexistent course")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_execute_populates_last_sources_on_success(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        tool.execute(query="explain RAG")

        assert len(tool.last_sources) > 0
        assert "text" in tool.last_sources[0]

    def test_execute_last_sources_empty_on_error(self, mock_vector_store_error):
        tool = CourseSearchTool(mock_vector_store_error)
        tool.execute(query="explain RAG")

        assert tool.last_sources == []

    def test_execute_formatted_output_contains_course_title(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        result = tool.execute(query="explain RAG")

        assert "Introduction to RAG" in result

    def test_execute_formatted_output_contains_lesson_number(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        result = tool.execute(query="explain RAG")

        assert "Lesson 1" in result

    def test_execute_sources_contain_url_from_store(self, mock_vector_store):
        tool = CourseSearchTool(mock_vector_store)
        tool.execute(query="explain RAG")

        source = tool.last_sources[0]
        assert source.get("url") == "https://example.com/lesson/1"
