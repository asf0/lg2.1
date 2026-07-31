from index import source_family


def test_source_family_from_documentation_path():
    assert source_family("oss/python/langchain/agents") == "langchain"
    assert source_family("oss/python/deepagents/rag") == "deepagents"
    assert source_family("oss/python/langgraph/overview") == "langgraph"
