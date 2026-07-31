# Docs RAG Agent

This project follows LangChain's [Deep Agents RAG tutorial](https://docs.langchain.com/oss/python/deepagents/rag). It retrieves relevant documentation chunks and uses a subagent to analyze them before answering.

## Run it with UV

```bash
uv sync
export OPENAI_API_KEY="..."
uv run docs-rag-agent "How do I stream intermediate tool results from a subagent?"
```

Set `CHAT_MODEL` to use a model other than the default `openai:gpt-5.5`.

- `index.py`: download, chunk, and embed documentation.
- `agent.py`: retrieval tool and Deep Agent.
- `cli.py`: command-line entry point.
