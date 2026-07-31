"""Download, chunk, and index the LangChain documentation corpus."""

import os

import requests
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_BASE = "https://docs.langchain.com"
DOC_PATHS = [
    "oss/python/langchain/agents", "oss/python/deepagents/rag",
    "oss/python/langchain/tools", "oss/python/langchain/models",
    "oss/python/deepagents/retrieval", "oss/python/langchain/knowledge-base",
    "oss/python/langchain/middleware", "oss/python/deepagents/overview",
    "oss/python/deepagents/subagents", "oss/python/deepagents/streaming",
    "oss/python/deepagents/frontend/subagent-streaming", "oss/python/deepagents/backends",
    "oss/python/langgraph/overview", "oss/python/langgraph/quickstart",
]


def source_family(path: str) -> str:
    """Return the top-level documentation family for a path."""
    for family in ("langchain", "deepagents", "langgraph"):
        if f"/{family}/" in f"/{path}/":
            return family
    return "unknown"


def load_langchain_docs(doc_paths: list[str] | None = None) -> list[Document]:
    """Fetch selected documentation pages with retrieval metadata."""
    docs: list[Document] = []
    for path in doc_paths or DOC_PATHS:
        url = f"{DOCS_BASE}/{path}.md"
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Skipping {url}: {exc}")
            continue
        docs.append(
            Document(
                response.text,
                metadata={
                    "source": f"{DOCS_BASE}/{path}",
                    "path": path,
                    "source_family": source_family(path),
                },
            )
        )
    return docs


def build_vector_store() -> InMemoryVectorStore:
    """Build an in-memory vector store from the curated documentation pages."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before indexing the documentation.")
    docs = load_langchain_docs()
    if not docs:
        raise RuntimeError("No documentation pages could be downloaded.")
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vector_store = InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-large"))
    vector_store.add_documents(splits)
    print(f"Indexed {len(splits)} chunks from {len(docs)} documentation pages.")
    return vector_store
