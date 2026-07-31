import os

import pytest

from agent import build_graph
from index import build_vector_store


@pytest.mark.integration
def test_live_documentation_rag():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is required for the live integration test")
    graph = build_graph(build_vector_store())
    result = graph.invoke({"question": "How do LangGraph agents use tools?"})
    assert result["answer"].strip()
    assert result["sources"]
