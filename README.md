# Docs RAG Agent

This project implements an explicit LangGraph RAG workflow over selected LangChain documentation. It analyzes the question, retrieves metadata-filtered chunks, summarizes the chunks, and generates an answer with source links.

## Run it with UV

```bash
uv sync
export OPENAI_API_KEY="..."
uv run docs-rag-agent "How do I stream intermediate tool results from a subagent?"
```

Set `CHAT_MODEL` to use a model other than the default `openai:gpt-5.5`.
Keep the exports in the same terminal session used to run the commands. Never
commit API keys to the repository.


The direct module entrypoint is also supported:

```bash
uv run python cli.py "What is a LangGraph state?"
```

## Workflow

The compiled graph contains four nodes:

1. `analyze_query` creates a structured search query and selects a documentation family.
2. `retrieve_documents` searches the vector store with metadata filtering and falls back to an unfiltered search when needed.
3. `analyze_chunks` creates source-preserving reports for retrieved chunks.
4. `generate_answer` combines the reports into a concise answer with Markdown source links.

`index.py` downloads, chunks, embeds, and indexes documentation. `agent.py` defines the graph. `cli.py` is the command-line entry point.

## Testing

Run the offline tests with:

```bash
uv run pytest
```

The live integration test downloads the documentation and uses OpenAI embeddings and chat completion:

```bash
uv run pytest -m integration -s
```

To test the application manually:

```bash
uv run docs-rag-agent "How do LangGraph agents use tools?"
uv run python cli.py "What is a LangGraph state?"
```

Successful answers should include relevant documentation source links.

## LangSmith tracing

Tracing is optional:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="..."
export LANGSMITH_PROJECT="docs-rag-agent"
```

After running a query, open the `docs-rag-agent` project in LangSmith and
verify that the trace includes query analysis, retrieval, chunk analysis, and
answer generation.
