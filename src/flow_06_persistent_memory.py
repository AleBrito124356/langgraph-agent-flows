"""Flow 06 — persistent memory: SQLite checkpoints that survive restarts.

Topology
--------

        +-------+
        | START |
        +---+---+
            |
        +---v----+          +--------------------+
        |  chat  | <------> | checkpoints.sqlite |
        +---+----+          |  (SqliteSaver)     |
            |               +--------------------+
         +--v--+
         | END |              one checkpoint row per superstep,
         +-----+              keyed by thread_id

What this teaches
-----------------
A checkpointer snapshots the full graph state after every superstep, keyed
by `thread_id`. Swap MemorySaver (flow 05) for SqliteSaver and you get
conversations that survive process restarts for free — no session code,
no manual history management, no schema to design.

The demo makes this concrete:

    python main.py 06 --thread alice
    you > my favorite language is Rust
    you > quit
    # ...kill the process, reboot the machine, come back tomorrow...
    python main.py 06 --thread alice
    thread 'alice' resumed: 2 prior messages
    you > what's my favorite language?
    assistant > Rust ...

Everything hangs on `config={"configurable": {"thread_id": ...}}`. Same
thread_id -> same conversation. New thread_id -> blank slate. This exact
mechanism also powers flow 05's interrupts (a pause is just a checkpoint
you haven't resumed yet).

For Postgres-backed production deployments, `langgraph-checkpoint-postgres`
ships a PostgresSaver with the same interface.

When to use this pattern
------------------------
Any agent users return to: support bots, coding assistants, anything
multi-session. Also the foundation for time travel — `graph.get_state_history`
lets you rewind and fork any earlier checkpoint.

Run it:  python main.py 06 --thread alice
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

try:
    from src.llm import get_llm
except ImportError:  # running the file directly from inside src/
    from llm import get_llm

# Lives in the repo root; .gitignore keeps it out of version control.
DB_PATH = Path(__file__).resolve().parent.parent / "checkpoints.sqlite"


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(llm):
    def chat(state: ChatState) -> dict:
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are a concise assistant with perfect recall of "
                    "this conversation. Answer in at most three sentences."
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    builder = StateGraph(ChatState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)

    # check_same_thread=False: LangGraph may touch the connection from
    # worker threads; SqliteSaver serializes access internally.
    connection = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    return builder.compile(checkpointer=SqliteSaver(connection))


def _parse_thread(argv: list[str] | None) -> str:
    argv = list(argv or [])
    if "--thread" in argv:
        index = argv.index("--thread")
        if index + 1 < len(argv):
            return argv[index + 1]
    return "default"


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.3)
    graph = build_graph(llm)

    thread = _parse_thread(argv)
    config = {"configurable": {"thread_id": thread}}

    # The resume proof: read state BEFORE sending anything new.
    snapshot = graph.get_state(config)
    prior = snapshot.values.get("messages", []) if snapshot.values else []
    if prior:
        print(f"thread '{thread}' resumed: {len(prior)} prior messages")
        for message in prior[-4:]:
            role = "you" if isinstance(message, HumanMessage) else "assistant"
            text = message.content.strip().replace("\n", " ")
            if len(text) > 100:
                text = text[:97] + "..."
            print(f"  {role} > {text}")
    else:
        print(f"thread '{thread}' is new — say something, quit, run again.")
    print(f"(checkpoints: {DB_PATH.name} | switch sessions with --thread NAME)\n")

    while True:
        try:
            user_input = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]}, config
        )
        reply = result["messages"][-1]
        if isinstance(reply, AIMessage):
            print(f"assistant > {reply.content.strip()}\n")

    print(f"bye — thread '{thread}' is saved; run again to resume.")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
