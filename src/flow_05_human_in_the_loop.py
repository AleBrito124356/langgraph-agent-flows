"""Flow 05 — human-in-the-loop: interrupt before a sensitive tool runs.

Topology
--------

        +-------+
        | START |
        +---+---+
            |
       +----v----+
   +--->  agent  <-------------------+
   |   +----+----+                   |
   |        | route_tools            |
   |  +-----+-----------+-------+    |
   |  | safe            | sensitive  |
   |  |                 |       |    |
   | +v-----------+  ===X===    |    |
   | | safe_tools |  INTERRUPT  |    |
   | +------+-----+  (human)    |    |
   |        |           |       |    |
   |        |    +------v-----------++
   +--------+    | sensitive_tools   |
                 +-------------------+
       (no tool calls -> END)

What this teaches
-----------------
`interrupt_before=["sensitive_tools"]` pauses the graph *before* that node
executes. The pending tool call sits in checkpointed state, fully
inspectable, until a human decides. Three resume paths:

- **approve**: `graph.invoke(None, config)` — resume exactly where paused.
- **edit**: write a replacement AIMessage with the *same id* but modified
  tool-call args via `graph.update_state(...)`. The add_messages reducer
  swaps it in place; then resume. The human corrected the agent's action
  without touching the model.
- **reject**: inject a ToolMessage with `as_node="sensitive_tools"`, so the
  graph believes the tool ran and returned a refusal. The agent then
  explains to the user that the action was denied.

Interrupts require a checkpointer — the pause IS a checkpoint. This flow
uses MemorySaver; flow 06 shows durable SQLite checkpoints. (LangGraph
also offers the dynamic `interrupt()` function + `Command(resume=...)` for
raising pauses from inside node code; `interrupt_before` is the
static-topology variant and the simplest to reason about.)

When to use this pattern
------------------------
Any tool with real-world side effects: refunds, deletes, emails, deploys.
Ship agents that *propose* dangerous actions and let humans hold the pen.

Run it:  python main.py 05
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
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
# A mock order system. In production these tools would hit your real API —
# the interrupt mechanics are identical.
# --------------------------------------------------------------------------

ORDERS = {
    "A-1001": {"customer": "Dana Reyes", "total": 129.99, "status": "delivered"},
    "A-1002": {"customer": "Luis Chen", "total": 54.50, "status": "in transit"},
}
REFUND_LOG: list[dict] = []


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id. Returns customer, total, and status."""
    order = ORDERS.get(order_id)
    if order is None:
        return f"No order found with id {order_id}."
    return (
        f"Order {order_id}: customer={order['customer']}, "
        f"total=${order['total']:.2f}, status={order['status']}"
    )


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for an order. SENSITIVE: moves real money in
    production — always look the order up first and refund at most its total.
    """
    if order_id not in ORDERS:
        return f"Refund failed: no order with id {order_id}."
    REFUND_LOG.append({"order_id": order_id, "amount": amount})
    return f"Refund of ${amount:.2f} issued for order {order_id}."


SAFE_TOOLS = [lookup_order]
SENSITIVE_TOOLS = [issue_refund]
SENSITIVE_NAMES = {t.name for t in SENSITIVE_TOOLS}


def build_graph(llm):
    llm_with_tools = llm.bind_tools(SAFE_TOOLS + SENSITIVE_TOOLS)

    def agent(state: AgentState) -> dict:
        response = llm_with_tools.invoke(
            [
                SystemMessage(
                    content="You are a support agent. Look orders up before "
                    "refunding. Refund the order total unless told otherwise. "
                    "After a refund result (or a rejection), summarize the "
                    "outcome for the customer."
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    def route_tools(state: AgentState) -> str:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None)
        if not calls:
            return END
        if any(call["name"] in SENSITIVE_NAMES for call in calls):
            return "sensitive_tools"
        return "safe_tools"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("safe_tools", ToolNode(SAFE_TOOLS))
    builder.add_node("sensitive_tools", ToolNode(SENSITIVE_TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", route_tools, ["safe_tools", "sensitive_tools", END]
    )
    builder.add_edge("safe_tools", "agent")
    builder.add_edge("sensitive_tools", "agent")

    # The two lines that make this flow what it is:
    return builder.compile(
        checkpointer=MemorySaver(),
        interrupt_before=["sensitive_tools"],
    )


def _ask(prompt: str) -> str:
    """input() that degrades to auto-approve when stdin is closed (CI runs)."""
    try:
        return input(prompt).strip().lower()
    except EOFError:
        print("(stdin closed — auto-approving)")
        return "a"


def main(argv: list[str] | None = None) -> None:
    llm = get_llm(temperature=0.0)
    graph = build_graph(llm)
    config = {"configurable": {"thread_id": "hitl-demo"}}

    request = "Please refund order A-1001 for the full amount."
    print(f"user: {request}\n")
    graph.invoke({"messages": [HumanMessage(content=request)]}, config)

    while True:
        snapshot = graph.get_state(config)
        if not snapshot.next:  # nothing pending -> the run is complete
            break

        ai_message = snapshot.values["messages"][-1]
        call = ai_message.tool_calls[0]
        print("=== INTERRUPT: sensitive tool call pending ===")
        print(f"    tool: {call['name']}")
        print(f"    args: {call['args']}")

        choice = _ask("[a]pprove / [e]dit amount / [r]eject > ")

        if choice == "e":
            raw = _ask("new amount > ")
            try:
                new_amount = float(raw)
            except ValueError:
                print("not a number — keeping original args")
                new_amount = call["args"].get("amount", 0.0)
            new_args = dict(call["args"])
            new_args["amount"] = new_amount
            # Same message id -> add_messages REPLACES the original message,
            # so the graph resumes with the human-corrected tool call.
            edited = AIMessage(
                content=ai_message.content,
                tool_calls=[
                    {
                        "name": call["name"],
                        "args": new_args,
                        "id": call["id"],
                        "type": "tool_call",
                    }
                ],
                id=ai_message.id,
            )
            graph.update_state(config, {"messages": [edited]})
            print("(edited — resuming)\n")
            graph.invoke(None, config)

        elif choice == "r":
            # Pretend the tool ran and refused: write its result ourselves,
            # attributed to the sensitive_tools node, then resume.
            rejection = ToolMessage(
                content="Action rejected by human operator. Do not retry; "
                "apologize and tell the customer a human will follow up.",
                tool_call_id=call["id"],
            )
            graph.update_state(
                config, {"messages": [rejection]}, as_node="sensitive_tools"
            )
            print("(rejected — resuming)\n")
            graph.invoke(None, config)

        else:
            print("(approved — resuming)\n")
            graph.invoke(None, config)

    final = graph.get_state(config).values["messages"][-1]
    print(f"agent: {final.content.strip()}")
    if REFUND_LOG:
        print(f"\nrefund log: {REFUND_LOG}")
    else:
        print("\nrefund log: empty (no refund was executed)")


if __name__ == "__main__":
    main()
