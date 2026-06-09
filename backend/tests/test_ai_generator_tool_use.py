"""
Unit tests for AIGenerator.generate_response().

anthropic.Anthropic is fully mocked — no real API calls.
Tests verify external behavior: how many API calls are made, which tools are
executed, and what is returned. Internal state is not inspected directly.

1-round flow  (2 API calls): initial(tool_use) → round-2 check(end_turn) → return
2-round flow  (3 API calls): initial(tool_use) → round-2 check(tool_use) → synthesis(no tools)
"""
import pytest
from unittest.mock import MagicMock, patch

from helpers import (
    FakeTextBlock, FakeToolUseBlock, FakeMessage,
    make_tool_use_response, make_final_text_response,
    make_general_knowledge_response,
)


@pytest.fixture
def ai_gen(mock_anthropic_client):
    with patch("ai_generator.anthropic.Anthropic", return_value=mock_anthropic_client):
        from ai_generator import AIGenerator
        gen = AIGenerator(
            azure_endpoint="https://fake.endpoint.com/anthropic/",
            azure_api_key="fake-key",
            model="claude-sonnet-4-6",
        )
    return gen, mock_anthropic_client


@pytest.fixture
def tool_defs():
    return [{"name": "search_course_content", "description": "Search course content", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]


@pytest.fixture
def tool_manager_stub():
    manager = MagicMock()
    manager.execute_tool.return_value = (
        "[Introduction to RAG - Lesson 1]\nRAG stands for Retrieval-Augmented Generation..."
    )
    return manager


class TestDirectResponsePath:

    def test_general_query_returns_text_directly(self, ai_gen):
        gen, client = ai_gen
        client.messages.create.return_value = make_general_knowledge_response("4 courses available.")

        result = gen.generate_response(query="What courses are available?")

        assert result == "4 courses available."
        assert client.messages.create.call_count == 1

    def test_general_query_does_not_call_tool_manager(self, ai_gen, tool_defs):
        gen, client = ai_gen
        client.messages.create.return_value = make_general_knowledge_response()
        manager = MagicMock()

        gen.generate_response(query="What is ML?", tools=tool_defs, tool_manager=manager)

        manager.execute_tool.assert_not_called()

    def test_no_tools_arg_means_no_tools_in_api_params(self, ai_gen):
        gen, client = ai_gen
        client.messages.create.return_value = make_general_knowledge_response()

        gen.generate_response(query="Hello")

        kwargs = client.messages.create.call_args[1]
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs


class TestToolUsePath:

    def test_tool_use_triggers_two_api_calls(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("RAG explanation."),
        ]

        result = gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        assert client.messages.create.call_count == 2
        assert result == "RAG explanation."

    def test_first_call_includes_tools_and_tool_choice(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        first_kwargs = client.messages.create.call_args_list[0][1]
        assert "tools" in first_kwargs
        assert first_kwargs["tool_choice"] == {"type": "auto"}

    def test_round_two_check_call_includes_tools(self, ai_gen, tool_defs, tool_manager_stub):
        """After round 1 tool execution, the next API call must still include tools
        so Claude can decide whether to make a second tool call."""
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        second_kwargs = client.messages.create.call_args_list[1][1]
        assert "tools" in second_kwargs
        assert second_kwargs["tool_choice"] == {"type": "auto"}

    def test_second_call_messages_has_three_entries(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        second_kwargs = client.messages.create.call_args_list[1][1]
        messages = second_kwargs["messages"]
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[2]["role"] == "user"

    def test_assistant_message_contains_original_sdk_content(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        tool_use_resp = make_tool_use_response(query="explain RAG")
        client.messages.create.side_effect = [tool_use_resp, make_final_text_response()]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        second_kwargs = client.messages.create.call_args_list[1][1]
        assert second_kwargs["messages"][1]["content"] is tool_use_resp.content

    def test_tool_result_message_has_correct_structure(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        second_kwargs = client.messages.create.call_args_list[1][1]
        tool_result_block = second_kwargs["messages"][2]["content"][0]
        assert tool_result_block["type"] == "tool_result"
        assert tool_result_block["tool_use_id"] == "toolu_01"

    def test_tool_manager_called_with_correct_name_and_query(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        tool_manager_stub.execute_tool.assert_called_once_with(
            "search_course_content", query="explain RAG"
        )

    def test_tool_manager_called_with_course_name_when_provided(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="retrieval", course_name="RAG Course"),
            make_final_text_response(),
        ]

        gen.generate_response(query="retrieval in RAG Course", tools=tool_defs, tool_manager=tool_manager_stub)

        tool_manager_stub.execute_tool.assert_called_once_with(
            "search_course_content", query="retrieval", course_name="RAG Course"
        )

    def test_tool_result_content_forwarded_to_second_call(self, ai_gen, tool_defs):
        gen, client = ai_gen
        manager = MagicMock()
        manager.execute_tool.return_value = "TOOL_OUTPUT_STRING"
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=manager)

        second_kwargs = client.messages.create.call_args_list[1][1]
        tool_result_block = second_kwargs["messages"][2]["content"][0]
        assert tool_result_block["content"] == "TOOL_OUTPUT_STRING"

    def test_error_string_from_tool_forwarded_silently(self, ai_gen, tool_defs):
        """
        SILENT ERROR PROPAGATION DIAGNOSTIC.

        When CourseSearchTool returns an error string (e.g. because MAX_RESULTS=0
        caused a ChromaDB exception), AIGenerator forwards it unchanged to Claude.
        Claude receives "Search error: n_results must be..." and generates a failure
        message. No Python exception is raised — the 500 comes from Claude's words.
        """
        manager = MagicMock()
        manager.execute_tool.return_value = "Search error: n_results must be a positive integer"

        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="explain RAG"),
            make_final_text_response("I was unable to find the requested content."),
        ]

        result = gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=manager)

        assert client.messages.create.call_count == 2
        second_kwargs = client.messages.create.call_args_list[1][1]
        tool_result_block = second_kwargs["messages"][2]["content"][0]
        assert "Search error" in tool_result_block["content"]

    def test_second_call_system_prompt_matches_first_call(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        first_system = client.messages.create.call_args_list[0][1]["system"]
        second_system = client.messages.create.call_args_list[1][1]["system"]
        assert first_system == second_system


class TestTwoRoundToolUse:
    """
    Tests for the 2-round sequential tool-call flow.

    Flow: initial(tool_use) → round-2 check(tool_use) → synthesis(no tools) = 3 API calls
    """

    def test_two_round_flow_makes_three_api_calls(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(query="outline of course X", tool_id="toolu_01"),
            make_tool_use_response(query="lesson 4 topic search", tool_id="toolu_02"),
            make_final_text_response("Complete answer using both results."),
        ]

        result = gen.generate_response(query="outline of course X", tools=tool_defs, tool_manager=tool_manager_stub)

        assert client.messages.create.call_count == 3
        assert result == "Complete answer using both results."

    def test_two_rounds_executes_tool_twice(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(tool_id="toolu_01"),
            make_tool_use_response(tool_id="toolu_02"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        assert tool_manager_stub.execute_tool.call_count == 2

    def test_synthesis_call_has_no_tools(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(tool_id="toolu_01"),
            make_tool_use_response(tool_id="toolu_02"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        synthesis_kwargs = client.messages.create.call_args_list[2][1]
        assert "tools" not in synthesis_kwargs
        assert "tool_choice" not in synthesis_kwargs

    def test_synthesis_call_messages_has_five_entries(self, ai_gen, tool_defs, tool_manager_stub):
        """After 2 rounds: [user, assistant, user-result, assistant, user-result] = 5 messages."""
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(tool_id="toolu_01"),
            make_tool_use_response(tool_id="toolu_02"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        synthesis_kwargs = client.messages.create.call_args_list[2][1]
        assert len(synthesis_kwargs["messages"]) == 5

    def test_all_calls_share_same_system_prompt(self, ai_gen, tool_defs, tool_manager_stub):
        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(tool_id="toolu_01"),
            make_tool_use_response(tool_id="toolu_02"),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=tool_manager_stub)

        systems = [call[1]["system"] for call in client.messages.create.call_args_list]
        assert len(set(systems)) == 1

    def test_tool_exception_stops_loop_and_goes_to_synthesis(self, ai_gen, tool_defs):
        """When execute_tool raises, the loop terminates immediately and synthesis is called."""
        manager = MagicMock()
        manager.execute_tool.side_effect = RuntimeError("ChromaDB unavailable")

        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(),
            make_final_text_response("I could not complete the search."),
        ]

        result = gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=manager)

        # No round-2 check call — went straight to synthesis
        assert client.messages.create.call_count == 2
        assert result == "I could not complete the search."

    def test_tool_exception_error_message_in_synthesis_context(self, ai_gen, tool_defs):
        """The error from a failed tool call is included in the synthesis call's messages."""
        manager = MagicMock()
        manager.execute_tool.side_effect = RuntimeError("ChromaDB unavailable")

        gen, client = ai_gen
        client.messages.create.side_effect = [
            make_tool_use_response(),
            make_final_text_response(),
        ]

        gen.generate_response(query="explain RAG", tools=tool_defs, tool_manager=manager)

        synthesis_kwargs = client.messages.create.call_args_list[1][1]
        tool_result_block = synthesis_kwargs["messages"][2]["content"][0]
        assert "Tool execution failed" in tool_result_block["content"]
