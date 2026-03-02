import os
import json
import re
from typing import Callable, Dict, Any, List, Tuple

import requests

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

SYSTEM_PROMPT = """You are a ReAct-style agent.
Available tools:
- add: input {"a": number, "b": number}
- echo: input {"text": string}

Do not invent new tool names.
In one response, output either a tool action or a final answer, never both.

When you need a tool, output exactly:
Action: <tool_name>
Action Input: <json>

When finished, output exactly:
Final Answer: <text>
"""


def tool_add(x: Dict[str, Any]) -> Any:
    return x["a"] + x["b"]


def tool_echo(x: Dict[str, Any]) -> Any:
    return x["text"]


TOOLS: Dict[str, Callable[[Dict[str, Any]], Any]] = {
    "add": tool_add,
    "echo": tool_echo,
}

TOOL_ALIASES: Dict[str, str] = {
    "add_tool": "add",
    "calculate": "add",
}


def llm_call(messages: List[Dict[str, str]]) -> str:
    if not API_KEY:
        raise ValueError("Missing env: API_KEY or SILICONFLOW_API_KEY")

    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.2,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


ACTION_RE = re.compile(r"Action:\s*(.+)")
INPUT_RE = re.compile(r"Action Input:\s*(.+)")
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)


def parse_response(text: str) -> Tuple[str, Dict[str, Any], str]:
    action_m = ACTION_RE.search(text)
    input_m = INPUT_RE.search(text)
    final_m = FINAL_RE.search(text)

    if action_m:
        tool_name = action_m.group(1).strip()
        tool_input = {}
        if input_m:
            raw = input_m.group(1).strip()
            try:
                tool_input = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                tool_input = {"raw": raw}
        # If model outputs both Action and Final Answer, prioritize Action.
        return tool_name, tool_input, ""

    if final_m:
        return "", {}, final_m.group(1).strip()

    return "", {}, text.strip()

def normalize_tool_call(tool_name: str, tool_input: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    normalized_name = TOOL_ALIASES.get(tool_name, tool_name)

    # Accept a common generic shape for calculate-style actions.
    if normalized_name == "add" and "operation" in tool_input:
        op = str(tool_input.get("operation", "")).lower()
        if op in {"add", "sum", "+"} and "a" in tool_input and "b" in tool_input:
            return "add", {"a": tool_input["a"], "b": tool_input["b"]}

    return normalized_name, tool_input


def run_agent(user_query: str, max_steps: int = 8) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    trace: List[Dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        model_text = llm_call(messages)
        tool_name, tool_input, final_answer = parse_response(model_text)

        trace.append({"step": step, "assistant": model_text})

        if final_answer:
            return {"answer": final_answer, "trace": trace}

        if not tool_name:
            return {"answer": model_text, "trace": trace}

        tool_name, tool_input = normalize_tool_call(tool_name, tool_input)

        if tool_name not in TOOLS:
            observation = f"ToolError: unknown tool '{tool_name}'"
        else:
            try:
                observation = TOOLS[tool_name](tool_input)
            except Exception as exc:
                observation = f"ToolError: {exc}"

        messages.append({"role": "assistant", "content": model_text})
        messages.append({"role": "user", "content": f"Observation: {observation}"})
        trace[-1]["observation"] = observation

    return {"answer": "Stopped: reached max_steps", "trace": trace}


if __name__ == "__main__":
    result = run_agent("Use add tool to calculate 19 + 23, then answer briefly.")
    print("Answer:", result["answer"])
    print("Trace:")
    for item in result["trace"]:
        print(item)
