"""Flow 04 — reflection loop: generate, critique, revise, with a hard cap.

Topology
--------

        +-------+
        | START |
        +---+---+
            |
      +-----v------+
   +-->  generate  |  drafts (or revises using feedback)
   |  +-----+------+  increments `revision`
   |        |
   |  +-----v------+
   |  |  reflect   |  structured Verdict: approved + feedback
   |  +-----+------+
   |        |
   |   quality_gate
   |  +-----+---------------------+
   |  | not approved              | approved OR
   |  | AND revision < MAX        | revision >= MAX
   +--+                       +---v---+
                              |  END  |
                              +-------+

What this teaches
-----------------
Self-critique measurably improves output quality — one revision pass buys
most of the gain. The two components that make the loop safe:

1. **A structured quality gate.** The reflector returns `Verdict(approved,
   feedback)` via function calling. The conditional edge branches on a
   boolean, never on fuzzy string matching against "looks good to me".
2. **A max-revisions counter in state.** LLM critics are picky and will
   happily demand a fourth rewrite of a limerick. `revision` is incremented
   by the generator and checked by the gate: approved OR budget exhausted
   -> END. An unbounded reflection loop is a bug, not a feature.

The generator sees only the task, its previous draft, and the latest
feedback — not the whole loop history. Reflection converges faster on a
clean context than on an ever-growing transcript.

When to use this pattern
------------------------
Anything with an explicit quality bar: marketing copy against a style
guide, code against a linter or tests, answers against a rubric. Skip it
for latency-critical paths — each revision is two extra LLM calls.

Run it:  python main.py 04
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm

MAX_REVISIONS = 3


class Verdict(BaseModel):
    """The reflector's structured judgment of the current draft."""

    approved: bool = Field(
        description="True only if the draft fully satisfies the task and rubric."
    )
    feedback: str = Field(
        description="If not approved: specific, actionable revision notes. "
        "If approved: one short sentence saying why."
    )


class ReflectionState(TypedDict):
    task: str
    draft: str
    feedback: str
    revision: int
    approved: bool


RUBRIC = (
    "Rubric: (1) respects the requested length within ~10%; (2) concrete — "
    "no filler phrases or empty adjectives; (3) plain language a busy "
    "developer would not roll their eyes at; (4) has a clear hook in the "
    "first sentence."
)


def build_graph(llm, judge_llm):
    reflector = judge_llm.with_structured_output(Verdict, method="function_calling")

    def generate(state: ReflectionState) -> dict:
        revision = state.get("revision", 0) + 1
        prompt = [
            SystemMessage(
                content="You are a sharp copywriter. Output only the requested "
                "text — no preamble, no explanations."
            ),
            HumanMessage(content=f"Task: {state['task']}\n\n{RUBRIC}"),
        ]
        if state.get("draft"):
            prompt.append(
                HumanMessage(
                    content=f"Your previous draft:\n{state['draft']}\n\n"
                    f"Reviewer feedback:\n{state['feedback']}\n\n"
                    "Produce a revised draft that addresses every point."
                )
            )
        response = llm.invoke(prompt)
        print(f"\n[generate] draft v{revision}:\n{response.content.strip()}")
        return {"draft": response.content.strip(), "revision": revision}

    def reflect(state: ReflectionState) -> dict:
        verdict = reflector.invoke(
            [
                SystemMessage(
                    content="You are a demanding but fair editor. Judge the "
                    "draft strictly against the task and rubric."
                ),
                HumanMessage(
                    content=f"Task: {state['task']}\n\n{RUBRIC}\n\n"
                    f"Draft:\n{state['draft']}"
                ),
            ]
        )
        status = "APPROVED" if verdict.approved else "NEEDS WORK"
        print(f"[reflect] {status}: {verdict.feedback}")
        return {"approved": verdict.approved, "feedback": verdict.feedback}

    def quality_gate(state: ReflectionState) -> str:
        if state["approved"]:
            return END
        if state["revision"] >= MAX_REVISIONS:
            print(f"[gate] revision budget ({MAX_REVISIONS}) reached — shipping as-is")
            return END
        return "generate"

    builder = StateGraph(ReflectionState)
    builder.add_node("generate", generate)
    builder.add_node("reflect", reflect)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", "reflect")
    builder.add_conditional_edges("reflect", quality_gate, ["generate", END])
    return builder.compile()


def main(argv: list[str] | None = None) -> None:
    # Warmer generator, colder judge — a common and effective split.
    generator_llm = get_llm(temperature=0.7)
    judge_llm = get_llm(temperature=0.0)
    graph = build_graph(generator_llm, judge_llm)

    task = (
        "Write a 60-word landing-page hero blurb for a CLI tool that finds "
        "and deletes unused feature flags in large codebases."
    )
    print(f"task: {task}")

    result = graph.invoke(
        {"task": task, "draft": "", "feedback": "", "revision": 0, "approved": False}
    )

    print("\n--- final draft ---")
    print(result["draft"])
    print(
        f"\n(approved={result['approved']}, revisions={result['revision']}, "
        f"budget={MAX_REVISIONS})"
    )


if __name__ == "__main__":
    main()
