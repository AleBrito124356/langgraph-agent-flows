"""Flow 02 — tool-calling agent (create_react_agent, built by hand).

Topology
--------

        +-------+
        | START |
        +---+---+
            |
       +----v----+
   +--->  agent  |  LLM with tools bound
   |   +----+----+
   |        |
   |  should_continue
   |   +----+--------+
   |   | tool_calls  | no tool_calls
   |   |             |
   | +-v-------+  +--v--+
   +-|  tools  |  | END |
     +---------+  +-----+

What this teaches
-----------------
`langgraph.prebuilt.create_react_agent` builds exactly this graph for you.
Building it manually once demystifies the whole thing — it is three pieces:

1. **agent node**: the LLM with `bind_tools(...)`. When the model decides a
   tool is needed, its AIMessage carries a `tool_calls` list instead of
   (or alongside) text.
2. **conditional edge**: inspect the last message. Tool calls pending ->
   go to "tools". None -> the model produced its final answer -> END.
3. **ToolNode**: prebuilt executor that runs each requested tool and
   appends a ToolMessage with the result, then loops back to the agent so
   it can use the results (or call more tools).

The loop terminates when the model stops asking for tools. That emergent
stop condition — not a hardcoded step count — is what makes it an agent.

When to use this pattern
------------------------
The default choice for a single agent that needs capabilities beyond text:
calculators, database lookups, APIs, file access.

Run it:  python main.py 02
"""

from __future__ import annotations

import ast
import operator as op
from datetime import datetime, timezone
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# --------------------------------------------------------------------------
# Tools. @tool turns a typed, docstringed function into a schema the model
# can call. The docstring IS the prompt — write it for the model.
# --------------------------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _eval_arithmetic(node: ast.AST) -> float:
    """Recursively evaluate an AST limited to arithmetic — no eval(), no names."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](
            _eval_arithmetic(node.left), _eval_arithmetic(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_arithmetic(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression. Supports + - * / // % ** and
    parentheses. Numbers only — no variables or function calls.
    Example: "(1234 * 5678) % 97"
    """
    try:
        result = _eval_arithmetic(ast.parse(expression, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return f"error: could not evaluate {expression!r}: {exc}"
    # Render integers without a trailing .0 for cleaner model consumption.
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@tool
def utc_now() -> str:
    """Return the current date and time in UTC, ISO-8601 formatted."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@tool
def text_stats(text: str) -> str:
    """Count words, characters, and sentences in the given text."""
    words = len(text.split())
    characters = len(text)
    sentences = sum(text.count(mark) for mark in (".", "!", "?")) or 1
    return f"words={words}, characters={characters}, sentences={sentences}"


TOOLS = [calculator, utc_now, text_stats]


def build_graph(llm):
    """Wire agent node + ToolNode + the conditional edge between them."""
    llm_with_tools = llm.bind_tools(TOOLS)

    def agent(state: AgentState) -> dict:
        response = llm_with_tools.invoke(
            [
                SystemMessage(
                    content="You are a precise assistant. Use the provided tools "
                    "for any arithmetic, time, or text-statistics question "
                    "instead of guessing. Then give a short final answer."
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        """The heart of the ReAct loop: pending tool calls -> keep going."""
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder.compile()


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.0)
    graph = build_graph(llm)

    question = (
        "What is (1234 * 5678) % 97? Also, how many words are in this "
        "sentence: 'LangGraph turns agent loops into explicit graphs.'"
    )
    print(f"user: {question}\n")

    for update in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        for node, delta in update.items():
            for message in delta.get("messages", []):
                calls = getattr(message, "tool_calls", None)
                if calls:
                    for call in calls:
                        print(f"[{node}] -> tool call: {call['name']}({call['args']})")
                elif message.content:
                    print(f"[{node}] {message.content.strip()}")


if __name__ == "__main__":
    main()
