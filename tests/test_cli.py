import cli


def test_cli_main_invokes_graph(monkeypatch, capsys):
    class FakeGraph:
        def invoke(self, state):
            assert state == {"question": "test question"}
            return {"answer": "test answer"}

    monkeypatch.setattr(cli, "build_vector_store", lambda: object())
    monkeypatch.setattr(cli, "create_agent", lambda store: FakeGraph())
    monkeypatch.setattr("sys.argv", ["cli.py", "test question"])
    cli.main()
    assert capsys.readouterr().out.strip() == "test answer"
