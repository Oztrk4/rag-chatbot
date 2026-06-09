"""
API endpoint tests for the Course Materials RAG System.

Each test class targets one route; fixtures come from conftest.py.
mock_rag_system is function-scoped, so per-test overrides are isolated.
"""


class TestQueryEndpoint:
    def test_auto_creates_session_when_none_provided(self, client, mock_rag_system):
        response = client.post("/api/query", json={"query": "What is Python?"})

        assert response.status_code == 200
        assert response.json()["session_id"] == "session_1"
        mock_rag_system.session_manager.create_session.assert_called_once()

    def test_uses_caller_supplied_session_id(self, client, mock_rag_system):
        response = client.post(
            "/api/query",
            json={"query": "What is FastAPI?", "session_id": "session_existing"},
        )

        assert response.status_code == 200
        assert response.json()["session_id"] == "session_existing"
        mock_rag_system.session_manager.create_session.assert_not_called()

    def test_returns_answer_and_sources_from_rag_system(self, client, mock_rag_system):
        mock_rag_system.query.return_value = (
            "FastAPI is a modern, fast web framework.",
            ["fastapi_course.txt::lesson_1"],
        )

        response = client.post("/api/query", json={"query": "What is FastAPI?"})

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "FastAPI is a modern, fast web framework."
        assert data["sources"] == ["fastapi_course.txt::lesson_1"]

    def test_passes_query_and_session_id_to_rag_system(self, client, mock_rag_system):
        client.post(
            "/api/query",
            json={"query": "Explain decorators", "session_id": "session_42"},
        )

        mock_rag_system.query.assert_called_once_with("Explain decorators", "session_42")

    def test_returns_500_when_rag_system_raises(self, client, mock_rag_system):
        mock_rag_system.query.side_effect = RuntimeError("Vector DB connection failed")

        response = client.post("/api/query", json={"query": "Anything"})

        assert response.status_code == 500
        assert "Vector DB connection failed" in response.json()["detail"]

    def test_returns_500_when_session_creation_raises(self, client, mock_rag_system):
        mock_rag_system.session_manager.create_session.side_effect = RuntimeError(
            "Session store unavailable"
        )

        response = client.post("/api/query", json={"query": "Hello"})

        assert response.status_code == 500
        assert "Session store unavailable" in response.json()["detail"]

    def test_returns_422_when_query_field_is_missing(self, client):
        response = client.post("/api/query", json={})

        assert response.status_code == 422

    def test_response_schema_has_required_fields_with_correct_types(self, client):
        response = client.post("/api/query", json={"query": "Hello"})

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["answer"], str)
        assert isinstance(data["sources"], list)
        assert isinstance(data["session_id"], str)

    def test_sources_list_may_be_empty(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("No relevant content found.", [])

        response = client.post("/api/query", json={"query": "Unknown topic"})

        assert response.status_code == 200
        assert response.json()["sources"] == []


class TestCoursesEndpoint:
    def test_returns_course_count_and_titles(self, client, populated_analytics):
        response = client.get("/api/courses")

        assert response.status_code == 200
        data = response.json()
        assert data["total_courses"] == populated_analytics["total_courses"]
        assert data["course_titles"] == populated_analytics["course_titles"]

    def test_delegates_to_get_course_analytics(self, client, mock_rag_system):
        client.get("/api/courses")

        mock_rag_system.get_course_analytics.assert_called_once()

    def test_returns_zeros_when_catalog_is_empty(self, client, mock_rag_system, empty_analytics):
        mock_rag_system.get_course_analytics.return_value = empty_analytics

        response = client.get("/api/courses")

        assert response.status_code == 200
        data = response.json()
        assert data["total_courses"] == 0
        assert data["course_titles"] == []

    def test_returns_500_when_analytics_raises(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.side_effect = RuntimeError("DB error")

        response = client.get("/api/courses")

        assert response.status_code == 500
        assert "DB error" in response.json()["detail"]

    def test_response_schema_has_required_fields_with_correct_types(self, client):
        response = client.get("/api/courses")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["total_courses"], int)
        assert isinstance(data["course_titles"], list)
        assert all(isinstance(t, str) for t in data["course_titles"])
