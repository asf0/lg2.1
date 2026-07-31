from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from agent import QueryPlan, build_graph


class FakePlanner:
    def invoke(self, messages):
        return QueryPlan(search_query="streaming subagent", source_family="deepagents")


class FakeModel:
    def with_structured_output(self, schema):
        assert schema is QueryPlan
        return FakePlanner()

    def invoke(self, prompt):
        return AIMessage(content="Use the documented streaming API.\n")


class FakeStore:
    def __init__(self):
        self.calls = []

    def similarity_search(self, query, k=4, filter=None):
        self.calls.append((query, k, filter))
        documents = [
            Document(
                "Streaming documentation",
                metadata={
                    "source": "https://docs.example/deepagents/streaming",
                    "source_family": "deepagents",
                },
            )
        ]
        return [doc for doc in documents if filter is None or filter(doc)]


def test_graph_has_explicit_rag_nodes():
    graph = build_graph(FakeStore(), model=FakeModel())
    assert {"analyze_query", "retrieve_documents", "analyze_chunks", "generate_answer"}.issubset(
        graph.get_graph().nodes
    )


def test_graph_retrieves_and_generates_with_source():
    store = FakeStore()
    result = build_graph(store, model=FakeModel()).invoke(
        {"question": "How do I stream a subagent?"}
    )
    assert result["query_plan"].source_family == "deepagents"
    assert result["analyst_reports"]
    assert "documented streaming API" in result["answer"]
    assert result["sources"] == ["https://docs.example/deepagents/streaming"]


def test_filtered_retrieval_falls_back_when_empty():
    class EmptyFilteredStore(FakeStore):
        def similarity_search(self, query, k=4, filter=None):
            self.calls.append((query, k, filter))
            if filter is not None:
                return []
            return [
                Document(
                    "Fallback content",
                    metadata={"source": "https://docs.example/fallback"},
                )
            ]

    result = build_graph(EmptyFilteredStore(), model=FakeModel()).invoke(
        {"question": "How do I stream a subagent?"}
    )
    assert result["filter_fallback"] is True
    assert result["retrieved_documents"]
