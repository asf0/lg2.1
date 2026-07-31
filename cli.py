"""Command-line interface for the documentation RAG agent."""

import argparse

from agent import create_agent
from index import build_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about LangChain docs.")
    parser.add_argument("question", help="Question to ask the documentation agent.")
    args = parser.parse_args()
    graph = create_agent(build_vector_store())
    result = graph.invoke({"question": args.question})
    print(result["answer"])


if __name__ == "__main__":
    main()
