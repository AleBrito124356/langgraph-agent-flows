"""Flow 07 — parallel fan-out with the Send API (map-reduce over subtopics).

Topology
--------

                  +-------+
                  | START |
                  +---+---+
                      |
                  +---v----+
                  |  plan  |  structured output: 3-5 subtopics
                  +---+----+
                      |  fan_out returns [Send(...), Send(...), ...]
        +-------------+-------------+
        |             |             |
+-------v-----+ +-----v-------+ +--v----------+
| research_   | | research_   | | research_   |   one task per subtopic,
| subtopic    | | subtopic    | | subtopic    |   executed in parallel
+-------+-----+ +-----+-------+ +--+----------+
        |             |            |
        +-------------+------------+
                      |  notes merge via operator.add reducer
                +-----v-------+
                | synthesize  |  fan-in: waits for ALL branches
                +-----+-------+
                      |
                   +--v--+
                   | END |
                   +-----+

What this teaches
-----------------
Static edges cannot express "run this node N times, where N is decided at
runtime". `Send` can: the fan-out function returns a list of
`Send("node_name", payload)` objects, and LangGraph schedules one task per
Send — same node, different inputs, executed concurrently in one superstep.

Three details carry the pattern:

1. **Branch-local state.** Each Send carries its own payload (SubtopicState),
   not the full graph state. Branches cannot trample each other.
2. **An accumulating reducer.** `notes: Annotated[list, operator.add]` —
   parallel branches append concurrently without a lost-update race. With
   the default overwrite reducer this pattern would silently drop results.
3. **Implicit barrier.** `synthesize` runs only after every branch task
   finishes. The fan-in is free; you write no join logic.

When to use this pattern
------------------------
Map-reduce shapes: research N subtopics, grade N essays, process N
documents, query N sources — then aggregate. For I/O-bound LLM calls the
wall-clock win over a sequential loop is roughly Nx.

Run it:  python main.py 07
"""

from __future__ import annotations

import operator
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm


class ResearchPlan(BaseModel):
    """Structured plan produced by the planner node."""

    subtopics: list[str] = Field(
        min_length=3,
        max_length=5,
        description="3 to 5 focused, non-overlapping subtopics that together "
        "cover the main topic.",
    )


class FanoutState(TypedDict):
    """Top-level graph state."""

    topic: str
    subtopics: list[str]
    # operator.add concatenates lists — each parallel branch contributes
    # its own single-element list and they merge without conflicts.
    notes: Annotated[list, operator.add]
    report: str


class SubtopicState(TypedDict):
    """Branch-local state: exactly what one Send payload carries."""

    topic: str
    subtopic: str


def build_graph(llm):
    planner = llm.with_structured_output(ResearchPlan, method="function_calling")

    def plan(state: FanoutState) -> dict:
        result = planner.invoke(
            [
                SystemMessage(
                    content="Break the topic into 3-5 focused subtopics for "
                    "parallel research."
                ),
                HumanMessage(content=state["topic"]),
            ]
        )
        print(f"[plan] {len(result.subtopics)} subtopics:")
        for subtopic in result.subtopics:
            print(f"  - {subtopic}")
        return {"subtopics": result.subtopics}

    def fan_out(state: FanoutState) -> list[Send]:
        """The Send API in one line: one task per subtopic, all parallel."""
        return [
            Send("research_subtopic", {"topic": state["topic"], "subtopic": s})
            for s in state["subtopics"]
        ]

    def research_subtopic(state: SubtopicState) -> dict:
        response = llm.invoke(
            [
                SystemMessage(
                    content="Write 3-4 dense factual bullet points about the "
                    "subtopic, in the context of the main topic. Bullets only."
                ),
                HumanMessage(
                    content=f"Main topic: {state['topic']}\n"
                    f"Subtopic: {state['subtopic']}"
                ),
            ]
        )
        print(f"[research] done: {state['subtopic']}")
        return {"notes": [f"### {state['subtopic']}\n{response.content.strip()}"]}

    def synthesize(state: FanoutState) -> dict:
        response = llm.invoke(
            [
                SystemMessage(
                    content="Merge the research notes into a coherent ~200-word "
                    "briefing with a one-sentence takeaway at the end. "
                    "No bullet lists in the final text."
                ),
                HumanMessage(
                    content=f"Topic: {state['topic']}\n\nNotes:\n\n"
                    + "\n\n".join(state["notes"])
                ),
            ]
        )
        return {"report": response.content.strip()}

    builder = StateGraph(FanoutState)
    builder.add_node("plan", plan)
    builder.add_node("research_subtopic", research_subtopic)
    builder.add_node("synthesize", synthesize)
    builder.add_edge(START, "plan")
    # Conditional edge returning Send objects = dynamic fan-out.
    builder.add_conditional_edges("plan", fan_out, ["research_subtopic"])
    # Static edge from the mapped node = automatic fan-in barrier.
    builder.add_edge("research_subtopic", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.3)
    graph = build_graph(llm)

    argv = list(argv or [])
    topic = " ".join(argv) if argv else "vector databases for production RAG systems"
    print(f"topic: {topic}\n")

    result = graph.invoke({"topic": topic, "subtopics": [], "notes": [], "report": ""})

    print(f"\n--- report ({len(result['notes'])} branches merged) ---\n")
    print(result["report"])


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
