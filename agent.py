"""Explicit LangGraph workflow for the documentation RAG agent."""

from __future__ import annotations

import os
from typing import Any, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    """Structured interpretation of a user's documentation question."""

    search_query: str = Field(description="The focused semantic search query.")
    source_family: str = Field(
        default="any",
        description="One of langchain, deepagents, langgraph, or any.",
    )


class RAGState(TypedDict, total=False):
    question: str
    query_plan: QueryPlan
    retrieved_documents: list[Document]
    analyst_reports: list[str]
    sources: list[str]
    answer: str
    filter_fallback: bool


QUERY_ANALYSIS_PROMPT = """Analyze the user's documentation question for retrieval.

Return a focused search query and choose the most relevant source family:
langchain, deepagents, langgraph, or any. Choose any when the question spans
multiple projects or the family is unclear. Do not answer the question yet."""

CHUNK_ANALYSIS_PROMPT = """Summarize the following retrieved documentation for the user's question.
Use only the documentation text. Return a concise, answer-relevant report and
preserve the source URL exactly.

User question: {question}
Source URL: {source}
Documentation:
{content}"""

ANSWER_PROMPT = """Answer the user's question using only the retrieved documentation reports.
Be concise but include actionable details when available. Include the relevant
source URLs as Markdown links. If the reports do not establish an answer, say
that the indexed documentation was insufficient instead of inventing facts.

User question: {question}

Retrieved reports:
{reports}"""


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content)


def _normalize_family(value: str) -> str:
    value = value.strip().lower()
    return value if value in {"langchain", "deepagents", "langgraph"} else "any"


def build_graph(vector_store: VectorStore, model: Any | None = None):
    """Build and compile the explicit LangGraph RAG graph.

    The model is injectable so tests can run without contacting an API.
    """
    chat_model = model or init_chat_model(os.getenv("CHAT_MODEL", "openai:gpt-5.5"))

    def analyze_query(state: RAGState) -> dict[str, QueryPlan]:
        planner = chat_model.with_structured_output(QueryPlan)
        result = planner.invoke(
            [
                SystemMessage(content=QUERY_ANALYSIS_PROMPT),
                HumanMessage(content=state["question"]),
            ]
        )
        plan = result if isinstance(result, QueryPlan) else QueryPlan.model_validate(result)
        plan.source_family = _normalize_family(plan.source_family)
        return {"query_plan": plan}

    def retrieve_documents(state: RAGState) -> dict[str, Any]:
        plan = state["query_plan"]
        family = _normalize_family(plan.source_family)
        document_filter = (
            None
            if family == "any"
            else lambda document: document.metadata.get("source_family") == family
        )
        documents = vector_store.similarity_search(
            plan.search_query, k=4, filter=document_filter
        )
        fallback = bool(family != "any" and not documents)
        if fallback:
            documents = vector_store.similarity_search(plan.search_query, k=4)
        sources = [str(document.metadata.get("source", "unknown")) for document in documents]
        return {
            "retrieved_documents": documents,
            "sources": sources,
            "filter_fallback": fallback,
        }

    def analyze_chunks(state: RAGState) -> dict[str, list[str]]:
        reports: list[str] = []
        for document in state.get("retrieved_documents", []):
            source = str(document.metadata.get("source", "unknown"))
            response = chat_model.invoke(
                CHUNK_ANALYSIS_PROMPT.format(
                    question=state["question"],
                    source=source,
                    content=document.page_content,
                )
            )
            reports.append(f"Source: {source}\n{_message_text(response)}")
        return {"analyst_reports": reports}

    def generate_answer(state: RAGState) -> dict[str, str]:
        reports = "\n\n".join(state.get("analyst_reports", []))
        response = chat_model.invoke(
            ANSWER_PROMPT.format(question=state["question"], reports=reports)
        )
        return {"answer": _message_text(response)}

    graph = StateGraph(RAGState)
    graph.add_node("analyze_query", analyze_query)
    graph.add_node("retrieve_documents", retrieve_documents)
    graph.add_node("analyze_chunks", analyze_chunks)
    graph.add_node("generate_answer", generate_answer)
    graph.add_edge(START, "analyze_query")
    graph.add_edge("analyze_query", "retrieve_documents")
    graph.add_edge("retrieve_documents", "analyze_chunks")
    graph.add_edge("analyze_chunks", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


def create_agent(vector_store: VectorStore):
    """Backward-compatible name for callers that expect the old factory."""
    return build_graph(vector_store)
