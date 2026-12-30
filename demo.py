"""
BridgeIQ — Bridge Infrastructure Analytics Assistant
Interactive CLI demo

Usage:
    # With Anthropic Claude (recommended):
    ANTHROPIC_API_KEY=sk-... python demo.py

    # With OpenAI:
    OPENAI_API_KEY=sk-... python demo.py --openai

    # With a specific NBI data file:
    python demo.py --data data/nbi_2022.csv
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.WARNING)  # Suppress info logs in demo


def parse_args():
    parser = argparse.ArgumentParser(description="BridgeIQ — Bridge Infrastructure Assistant")
    parser.add_argument("--openai", action="store_true", help="Use OpenAI instead of Anthropic")
    parser.add_argument("--data", type=str, default=None, help="Path to NBI CSV file to auto-load")
    parser.add_argument("--verbose", action="store_true", default=True, help="Show ReAct reasoning steps")
    parser.add_argument("--max-iter", type=int, default=20, help="Max ReAct iterations per query")
    return parser.parse_args()


def create_client(use_openai: bool):
    if use_openai:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: OPENAI_API_KEY environment variable not set.")
            sys.exit(1)
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
            sys.exit(1)
        from anthropic import Anthropic
        return Anthropic(api_key=api_key)


BANNER = """
╔══════════════════════════════════════════════════════════════════════════╗
║          BridgeIQ — U.S. Bridge Infrastructure Analytics Assistant       ║
║     Powered by the 2022 National Bridge Inventory (NBI) Dataset          ║
╚══════════════════════════════════════════════════════════════════════════╝

Type your question in plain English. Examples:
  • Load the NBI dataset from data/nbi_2022.csv
  • Which is the riskiest bridge in Georgia?
  • What are the top 10 highest-risk bridges in Georgia?
  • Show me structurally deficient bridges with the highest traffic
  • Show me a chart of bridge condition by material type
  • How does bridge age affect condition ratings?
  • Plot a map of bridge risk scores across Georgia

Commands:
  clear    — Clear conversation memory
  quit     — Exit

"""

EXAMPLE_QUERIES = [
    "Load the NBI dataset from data/nbi_2022.csv",
    "Compute risk scores for all bridges",
    "Which is the riskiest bridge in Georgia?",
    "What are the top 10 highest-risk bridges in Georgia?",
    "How many structurally deficient bridges are in Georgia?",
    "What is the average condition rating by bridge material?",
    "Show a bar chart of bridge condition ratings by material type",
    "Plot the distribution of bridge condition ratings",
    "How does bridge age affect condition? Analyze by decade built.",
    "Which failing bridges carry the most traffic? Show top 10 by impact.",
    "Show a scatter map of bridge risk scores across Georgia",
    "Do some exploratory analysis on the Georgia bridge dataset",
]


def print_result(result: dict) -> None:
    """Print the agent result to the console."""
    print("\n" + "─" * 80)
    if result.get("status") == "success":
        print("\nANSWER:")
        print(result["answer"])
        if result.get("visualizations"):
            print(f"\nCharts saved ({len(result['visualizations'])}):")
            for viz in result["visualizations"]:
                print(f"  • {viz['filepath']} ({viz['chart_type']})")
    else:
        print(f"\nERROR: {result.get('error_message', 'Unknown error')}")
    print(f"\n[Completed in {result.get('iterations', '?')} iterations]")
    print("─" * 80)


def main():
    args = parse_args()
    print(BANNER)

    # Create LLM client
    client = create_client(args.openai)
    provider = "OpenAI" if args.openai else "Anthropic Claude"
    print(f"Using LLM provider: {provider}\n")

    # Create agent
    from bridge_assistant import BridgeInfrastructureAgent
    agent = BridgeInfrastructureAgent(
        llm_client=client,
        max_iterations=args.max_iter,
        verbose=args.verbose,
    )

    # Auto-load data if provided
    if args.data:
        print(f"Auto-loading NBI data from: {args.data}")
        result = agent.run(f"Load the NBI dataset from {args.data}")
        print_result(result)
        print()

    # Main interaction loop
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            agent.clear_memory()
            print("Conversation memory cleared.")
            continue

        if user_input.lower() == "examples":
            print("\nExample queries:")
            for i, q in enumerate(EXAMPLE_QUERIES, 1):
                print(f"  {i:2}. {q}")
            continue

        if user_input.lower() == "help":
            print(BANNER)
            continue

        result = agent.run(user_input)
        print_result(result)


if __name__ == "__main__":
    main()
