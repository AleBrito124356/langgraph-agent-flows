"""Flow 08 — streaming: live tokens and node progress via astream_events.

Topology
--------

        +-------+
        | START |
        +---+---+
            |
      +-----v-----+
      |  outline  |  plans the article        event stream (v2):
      +-----+-----+                             on_chain_start   (node began)
            |                                   on_chat_model_stream (token)
      +-----v-----+                             on_chain_end     (node done)
      |   write   |  writes it
      +-----+-----+
            |
         +--v--+
         | END |
         +-----+

What this teaches
-----------------
`graph.invoke()` blocks until the whole graph finishes — for a multi-node
graph that can mean staring at a dead terminal for 30 seconds. Users
tolerate latency they can see and hate latency they cannot.

`astream_events(version="v2")` yields a typed event for everything
happening inside the graph. This flow consumes three:

- `on_chain_start` / `on_chain_end` where the event name is a node name
  -> render node-progress banners ("which stage am I in?").
- `on_chat_model_stream` -> individual token chunks, printed as they
  arrive -> the familiar typewriter effect.

Nodes here are async and call `await llm.ainvoke(...)`; callbacks then
propagate reliably from the model up through the graph on every Python
version. The same event stream is exactly what you would forward over SSE
or WebSockets in a real backend — this terminal renderer is a stand-in
for your frontend.

(Simpler alternatives when you need less: `stream_mode="updates"` for
per-node state deltas — used in flows 01 and 02 — or
`stream_mode="messages"` for tokens only.)

When to use this pattern
------------------------
Any user-facing agent. Progressive rendering is the difference between an
app that feels broken and the same app feeling fast.

Run it:  python main.py 08
"""

from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm

NODE_NAMES = {"outline", "write"}


class ArticleState(TypedDict):
    topic: str
    outline: str
    article: str


def build_graph(llm):
    async def outline(state: ArticleState) -> dict:
        response = await llm.ainvoke(
            [
                SystemMessage(
                    content="Produce a 3-point outline for a short article on "
                    "the topic. Numbered points, one line each, nothing else."
                ),
                HumanMessage(content=state["topic"]),
            ]
        )
        return {"outline": response.content.strip()}

    async def write(state: ArticleState) -> dict:
        response = await llm.ainvoke(
            [
                SystemMessage(
                    content="Write a ~150-word article following the outline "
                    "exactly. No headings, flowing prose."
                ),
                HumanMessage(
                    content=f"Topic: {state['topic']}\n\nOutline:\n{state['outline']}"
                ),
            ]
        )
        return {"article": response.content.strip()}

    builder = StateGraph(ArticleState)
    builder.add_node("outline", outline)
    builder.add_node("write", write)
    builder.add_edge(START, "outline")
    builder.add_edge("outline", "write")
    builder.add_edge("write", END)
    return builder.compile()


async def run(topic: str) -> None:
    llm = get_llm(temperature=0.4, streaming=True)
    graph = build_graph(llm)

    print(f"topic: {topic}")
    token_count = 0

    async for event in graph.astream_events(
        {"topic": topic, "outline": "", "article": ""},
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")

        if kind == "on_chain_start" and name in NODE_NAMES:
            print(f"\n\n--- node: {name} " + "-" * (40 - len(name)))
        elif kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                token_count += 1
                print(chunk.content, end="", flush=True)
        elif kind == "on_chain_end" and name in NODE_NAMES:
            print(f"\n--- node done: {name}")

    print(f"\ndone — {token_count} streamed chunks across {len(NODE_NAMES)} nodes")


def main(argv: list[str] | None = None) -> None:
    argv = list(argv or [])
    topic = " ".join(argv) if argv else "why boring technology wins in production"
    asyncio.run(run(topic))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
