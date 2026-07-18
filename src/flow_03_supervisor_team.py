"""Flow 03 — supervisor team: one router LLM, three specialist workers.

Topology
--------

                    +-------+
                    | START |
                    +---+---+
                        |
                 +------v-------+
        +-------->  supervisor  <--------+
        |        +------+-------+        |
        |               | structured     |
        |               | RouteDecision  |
        |   +-----------+-----------+----+------+
        |   |           |           |           |
   +----+---v--+  +-----v----+  +--v-------+  +-v---+
   | researcher|  |  writer  |  |  critic  |  | END |  (FINISH)
   +----^------+  +-----^----+  +----^-----+  +-----+
        |               |            |
        +---------------+------------+
          every worker reports back to the supervisor

What this teaches
-----------------
The supervisor pattern: a routing LLM that owns the control flow and a set
of narrow workers that own the actual work. Two details matter in practice:

1. **Structured routing.** The supervisor emits a `RouteDecision` via
   structured output (function calling under the hood), not free text you
   have to regex. `next_worker` is a Literal, so an invalid route fails
   loudly at parse time instead of silently dropping into a wrong branch.
2. **A hard iteration budget.** LLM routers loop. `visits` lives in graph
   state and force-finishes the run after MAX_VISITS supervisor turns, so
   a chatty critic can never spin the team forever.

Workers prefix their output with their name so the shared transcript stays
readable to both humans and the router.

When to use this pattern
------------------------
Multi-step deliverables where distinct skills apply in a non-fixed order:
research -> draft -> review pipelines, tiered support, code-gen + test +
fix teams. If the order is always the same, skip the supervisor and just
chain the nodes with plain edges — routers add latency and failure modes.

Run it:  python main.py 03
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

MAX_VISITS = 6

WORKER_PROMPTS = {
    "researcher": (
        "You are the researcher. Produce a compact bullet list of the key "
        "facts, angles, and constraints relevant to the user's request. "
        "No prose, no drafting — facts only."
    ),
    "writer": (
        "You are the writer. Using the conversation so far (especially the "
        "researcher's notes and any critic feedback), produce the requested "
        "deliverable. Output only the deliverable itself."
    ),
    "critic": (
        "You are the critic. Review the writer's latest draft against the "
        "user's request. List concrete problems, or state 'No blocking "
        "issues.' if it is ready to ship. Never rewrite the draft yourself."
    ),
}


class RouteDecision(BaseModel):
    """The supervisor's structured verdict on who acts next."""

    next_worker: Literal["researcher", "writer", "critic", "FINISH"] = Field(
        description="Which team member should act next, or FINISH when the "
        "deliverable is complete and approved."
    )
    reason: str = Field(description="One sentence explaining the routing choice.")


class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    next_worker: str
    visits: int


def build_graph(llm):
    router = llm.with_structured_output(RouteDecision, method="function_calling")

    def supervisor(state: TeamState) -> dict:
        visits = state.get("visits", 0)
        if visits >= MAX_VISITS:
            print(f"[supervisor] visit budget ({MAX_VISITS}) exhausted -> FINISH")
            return {"next_worker": "FINISH", "visits": visits}

        decision = router.invoke(
            [
                SystemMessage(
                    content="You manage a team: researcher (gathers facts), "
                    "writer (drafts the deliverable), critic (reviews drafts). "
                    "Typical sequence: researcher -> writer -> critic, then "
                    "FINISH once the critic reports no blocking issues. Route "
                    "back to the writer only if the critic raised real problems."
                ),
                *state["messages"],
            ]
        )
        print(f"[supervisor] -> {decision.next_worker} ({decision.reason})")
        return {"next_worker": decision.next_worker, "visits": visits + 1}

    def make_worker(name: str, prompt: str):
        def worker(state: TeamState) -> dict:
            response = llm.invoke([SystemMessage(content=prompt), *state["messages"]])
            # Name-prefixing keeps the shared transcript legible for the
            # router (and for you, when debugging).
            return {"messages": [AIMessage(content=f"[{name}] {response.content}")]}

        worker.__name__ = name
        return worker

    def route(state: TeamState) -> str:
        return END if state["next_worker"] == "FINISH" else state["next_worker"]

    builder = StateGraph(TeamState)
    builder.add_node("supervisor", supervisor)
    for name, prompt in WORKER_PROMPTS.items():
        builder.add_node(name, make_worker(name, prompt))
        builder.add_edge(name, "supervisor")
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor", route, [*WORKER_PROMPTS.keys(), END]
    )
    return builder.compile()


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.3)
    graph = build_graph(llm)

    task = (
        "Write a 120-word product brief for a smart bike lock aimed at "
        "urban commuters. Tone: practical, no hype."
    )
    print(f"user: {task}\n")

    result = graph.invoke(
        {"messages": [HumanMessage(content=task)], "next_worker": "", "visits": 0},
        # recursion_limit counts graph steps, a second safety net besides
        # the visits budget in state.
        config={"recursion_limit": 30},
    )

    print("\n--- final transcript (worker outputs) ---")
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            print(f"\n{message.content.strip()}")


if __name__ == "__main__":
    main()
