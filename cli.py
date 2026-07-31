"""Command-line interface for the documentation RAG agent."""

import argparse

from langchain.messages import HumanMessage

from agent import create_agent
from index import build_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about LangChain docs.")
    parser.add_argument("question", help="Question to ask the documentation agent.")
    args = parser.parse_args()
    agent = create_agent(build_vector_store())
    result = agent.invoke({"messages": [HumanMessage(content=args.question)]})
    print(result["messages"][-1].text)


if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [HumanMessage(content=EXAMPLE_QUERY)]}
    )

    for msg in result.get("messages", []):
        if msg.text:
            print(msg.text)