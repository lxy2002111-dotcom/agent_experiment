import argparse
import os
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


BASE_URL = os.getenv(
    "API_BASE_URL",
    os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
)
API_KEY = os.getenv(
    "API_KEY",
    os.getenv("SILICONFLOW_API_KEY", os.getenv("YINLI_API_KEY", "")),
)
MODEL = os.getenv(
    "API_MODEL",
    os.getenv("SILICONFLOW_MODEL", "Pro/Qwen/Qwen2.5-7B-Instruct"),
)


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def echo(text: str) -> str:
    """Return the input text."""
    return text


def build_agent(debug: bool = False):
    if not API_KEY:
        raise ValueError("Missing env: API_KEY or SILICONFLOW_API_KEY")

    llm = ChatOpenAI(
        model=MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.2,
    )
    tools = [add, echo]
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a concise agent. Use tools when needed, and do not invent tool names."
        ),
        debug=debug,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain agent demo for SiliconFlow")
    parser.add_argument(
        "--query",
        default="Use the add tool to calculate 19 + 23, then answer briefly.",
        help="User query for the agent.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable debug logs.",
    )
    args = parser.parse_args()

    agent = build_agent(debug=not args.quiet)
    result: dict[str, Any] = agent.invoke(
        {"messages": [{"role": "user", "content": args.query}]}
    )

    messages = result.get("messages", [])
    final_text = ""
    steps: list[dict[str, Any]] = []
    pending_tools: dict[str, dict[str, Any]] = {}

    for msg in messages:
        msg_type = getattr(msg, "type", "")

        if msg_type == "ai":
            text = getattr(msg, "content", "")
            if text:
                final_text = text
            tool_calls = getattr(msg, "tool_calls", []) or []
            for call in tool_calls:
                call_id = call.get("id", "")
                pending_tools[call_id] = {
                    "tool": call.get("name", ""),
                    "tool_input": call.get("args", {}),
                }

        elif msg_type == "tool":
            tool_call_id = getattr(msg, "tool_call_id", "")
            meta = pending_tools.pop(tool_call_id, {})
            steps.append(
                {
                    "step": len(steps) + 1,
                    "tool": meta.get("tool", getattr(msg, "name", "")),
                    "tool_input": meta.get("tool_input", {}),
                    "observation": getattr(msg, "content", ""),
                }
            )

    print("Answer:", final_text)
    print("Intermediate Steps:")
    for step in steps:
        print(step)


if __name__ == "__main__":
    main()
