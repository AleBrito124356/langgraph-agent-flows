"""CLI runner for the 8 LangGraph flows.

Usage:
    python main.py            # list all flows
    python main.py 03         # run flow 03 (supervisor team)
    python main.py 06 --thread alice   # extra args pass through to the flow
"""

from __future__ import annotations

import importlib
import sys

FLOWS: dict[str, tuple[str, str]] = {
    "01": ("src.flow_01_basic_graph", "State, reducers, and a conditional edge"),
    "02": ("src.flow_02_tool_agent", "ReAct tool loop built by hand (agent + ToolNode)"),
    "03": ("src.flow_03_supervisor_team", "Supervisor routing researcher/writer/critic"),
    "04": ("src.flow_04_reflection_loop", "Generate <-> reflect with a quality gate"),
    "05": ("src.flow_05_human_in_the_loop", "Interrupt before a sensitive tool; approve/edit/reject"),
    "06": ("src.flow_06_persistent_memory", "SQLite checkpoints; conversations survive restarts"),
    "07": ("src.flow_07_parallel_fanout", "Send API fan-out/fan-in (map-reduce)"),
    "08": ("src.flow_08_streaming", "Token + node-progress streaming via astream_events"),
}


def print_usage() -> None:
    print(__doc__.strip())
    print("\nAvailable flows:")
    for key, (_, description) in FLOWS.items():
        print(f"  {key}  {description}")


def main() -> None:
    if len(sys.argv) < 2:
        print_usage()
        return

    key = sys.argv[1].zfill(2)
    if key not in FLOWS:
        print(f"Unknown flow {sys.argv[1]!r}.\n")
        print_usage()
        sys.exit(1)

    module_name, description = FLOWS[key]
    print(f"flow {key}: {description}")
    print("=" * 60)
    module = importlib.import_module(module_name)
    module.main(sys.argv[2:])


if __name__ == "__main__":
    main()
