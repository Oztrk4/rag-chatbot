import anthropic
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""

    MAX_ROUNDS = 2

    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to a comprehensive search tool for course information.

Tool Usage:
- Use **search_course_content** only for questions about specific course content or detailed educational materials
- Use **get_course_outline** for any question asking for a course outline, structure, lesson list, or overview of what a course covers
- You may make up to 2 sequential tool calls when a follow-up search would improve the answer — for example, retrieve a course outline first to find a lesson title, then search for related content using that title
- Stop calling tools as soon as you have enough information to answer
- Synthesize tool results into accurate, fact-based responses
- If a tool yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using any tool
- **Course-specific content questions**: Use search_course_content, then answer
- **Course outline / structure questions**: Use get_course_outline, then present the result as:
  - Course title
  - Course link
  - Each lesson as "Lesson <number>: <title>"
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, tool explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""

    def __init__(self, azure_endpoint: str, azure_api_key: str, model: str):
        self.client = anthropic.Anthropic(
            base_url=azure_endpoint,
            api_key=azure_api_key,
            default_headers={"api-key": azure_api_key}
        )
        self.model = model
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 1500
        }

    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        messages = [{"role": "user", "content": query}]

        api_params = {
            **self.base_params,
            "messages": messages,
            "system": system_content
        }
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}

        response = self.client.messages.create(**api_params)

        # Fast path: no tool use
        if response.stop_reason != "tool_use" or not tool_manager:
            return response.content[0].text

        # Sequential tool-use loop — up to MAX_ROUNDS
        for round_num in range(self.MAX_ROUNDS):
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            had_error = False
            for block in response.content:
                if block.type == "tool_use":
                    try:
                        result = tool_manager.execute_tool(block.name, **block.input)
                    except Exception as e:
                        result = f"Tool execution failed: {e}"
                        had_error = True
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })
                    if had_error:
                        break

            messages.append({"role": "user", "content": tool_results})

            if had_error or round_num == self.MAX_ROUNDS - 1:
                break

            # Check for another round — tools remain available
            response = self.client.messages.create(**{
                **self.base_params,
                "messages": messages,
                "system": system_content,
                "tools": tools,
                "tool_choice": {"type": "auto"}
            })

            if response.stop_reason != "tool_use":
                return response.content[0].text

        # Synthesis call — no tools, Claude reasons over all accumulated results
        final_response = self.client.messages.create(**{
            **self.base_params,
            "messages": messages,
            "system": system_content
        })
        return final_response.content[0].text
