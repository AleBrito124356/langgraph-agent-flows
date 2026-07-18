"""Flow 01 — basic StateGraph: state, reducers, and a conditional edge.

Topology
--------

            +-------+
            | START |
            +---+---+
                |
          +-----v------+
          |  classify  |   writes `kind` (overwrite reducer)
          +-----+------+   may append a canned reply (add_messages)
                |
        route_after_classify
          +-----+---------+
          | question      | smalltalk
    +-----v------+    +---v---+
    |   answer   |    |  END  |
    +-----+------+    +-------+
          |
       +--v--+
       | END |
       +-----+

What this teaches
-----------------
This is the "hello world" that actually explains the part everyone trips
over: **reducers**. Every key in the state schema has a reducer that decides
how a node's returned value merges into the existing state.

- `kind` has no annotation, so it gets the default reducer: **overwrite**.
  Whatever the node returns replaces the previous value.
- `messages` is annotated with `add_messages`, so returned messages are
  **appended** (and messages with a matching `id` replace the original —
  that trick powers the human-in-the-loop edit path in flow 05).

Nodes never mutate state. They receive the current state and return a
partial update; LangGraph applies the reducers. Once that clicks, every
other flow in this repo is just topology.

When to use this pattern
------------------------
Any pipeline where an LLM step decides which branch runs next: triage,
intent routing, cheap-model-first escalation.

Run it:  python main.py 01
"""

from __future__ import annotations

from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm


class FlowState(TypedDict):
    """Graph state.

    messages: conversation history, merged with the add_messages reducer.
    kind: latest classification, merged with the default overwrite reducer.
    """

    messages: Annotated[list, add_messages]
    kind: str


class Classification(BaseModel):
    """Structured routing decision produced by the classify node."""

    kind: Literal["question", "smalltalk"] = Field(
        description=(
            "'question' if the user wants information or help with a task, "
            "'smalltalk' for greetings and chit-chat."
        )
    )


def build_graph(llm):
    """Build and compile the two-node graph."""
    classifier = llm.with_structured_output(Classification, method="function_calling")

    def classify(state: FlowState) -> dict:
        """Classify the latest user message; short-circuit smalltalk."""
        last_user = state["messages"][-1]
        decision = classifier.invoke(
            [
                SystemMessage(
                    content="Classify the user's message. Respond via the tool call only."
                ),
                last_user,
            ]
        )
        if decision.kind == "smalltalk":
            # This node can both set `kind` AND append a reply — each key in
            # the returned dict is merged by its own reducer.
            return {
                "kind": decision.kind,
                "messages": [
                    AIMessage(
                        content="Hey! Ask me a real question and I'll route it "
                        "through the answer node."
                    )
                ],
            }
        return {"kind": decision.kind}

    def answer(state: FlowState) -> dict:
        """Answer the question using the full conversation history."""
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are a concise technical assistant. "
                    "Answer in at most three sentences."
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    def route_after_classify(state: FlowState) -> str:
        """Conditional edge: read state, return the name of the next node."""
        return "answer" if state["kind"] == "question" else END

    builder = StateGraph(FlowState)
    builder.add_node("classify", classify)
    builder.add_node("answer", answer)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_after_classify, ["answer", END])
    builder.add_edge("answer", END)
    return builder.compile()


def _print_update(node: str, delta: dict) -> None:
    """Pretty-print a single node's state update."""
    parts = []
    if "kind" in delta:
        parts.append(f"kind={delta['kind']!r}")
    for message in delta.get("messages", []):
        text = message.content.strip().replace("\n", " ")
        if len(text) > 160:
            text = text[:157] + "..."
        parts.append(f'reply="{text}"')
    print(f"  [{node}] {' | '.join(parts) if parts else '(no update)'}")


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.2)
    graph = build_graph(llm)

    demos = [
        "hey there!",
        "Why do database indexes speed up reads but slow down writes?",
    ]
    for user_input in demos:
        print(f"\n=== user: {user_input}")
        # stream_mode="updates" yields {node_name: partial_update} per step —
        # the clearest way to watch reducers do their job.
        for update in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            stream_mode="updates",
        ):
            for node, delta in update.items():
                _print_update(node, delta)


if __name__ == "__main__":
    main()
