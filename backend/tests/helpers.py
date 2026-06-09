"""Shared test dataclasses and factory functions for Anthropic SDK response mocks."""
from dataclasses import dataclass, field
from typing import List, Any


@dataclass
class FakeTextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class FakeToolUseBlock:
    type: str = "tool_use"
    id: str = "toolu_01"
    name: str = "search_course_content"
    input: dict = field(default_factory=dict)


@dataclass
class FakeMessage:
    content: List[Any]
    stop_reason: str = "end_turn"


def make_tool_use_response(query="explain RAG", course_name=None, lesson_number=None, tool_id="toolu_01"):
    tool_input = {"query": query}
    if course_name is not None:
        tool_input["course_name"] = course_name
    if lesson_number is not None:
        tool_input["lesson_number"] = lesson_number
    return FakeMessage(
        content=[FakeToolUseBlock(id=tool_id, name="search_course_content", input=tool_input)],
        stop_reason="tool_use",
    )


def make_final_text_response(text="RAG uses retrieval to augment generation."):
    return FakeMessage(content=[FakeTextBlock(text=text)], stop_reason="end_turn")


def make_general_knowledge_response(text="There are 4 courses available."):
    return FakeMessage(content=[FakeTextBlock(text=text)], stop_reason="end_turn")
