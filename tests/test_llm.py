import json
import subprocess

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.providers.llm import ClaudeCLIChatModel


def fake_run(calls, stdout=None, returncode=0, stderr=""):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        out = json.dumps({"is_error": False, "result": "pong"}) if stdout is None else stdout
        return subprocess.CompletedProcess(command, returncode, out, stderr)

    return run


@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setattr("app.providers.llm.shutil.which", lambda name: f"/bin/{name}")
    return ClaudeCLIChatModel(model="haiku")


def test_chain_with_prompt_and_parser_returns_cli_text(llm, monkeypatch):
    calls = []
    monkeypatch.setattr("app.providers.llm.subprocess.run", fake_run(calls))
    chain = ChatPromptTemplate.from_messages([("system", "Be brief."), ("human", "{q}")]) | llm
    answer = (chain | StrOutputParser()).invoke({"q": "ping?"})

    command, kwargs = calls[0]
    assert answer == "pong"
    assert command[:2] == ["/bin/claude", "-p"]
    assert command[command.index("--system-prompt") + 1] == "Be brief."
    assert command[command.index("--tools") + 1] == ""  # no tool access
    assert kwargs["input"] == "ping?"


def test_multi_turn_history_is_sent_as_a_transcript(llm, monkeypatch):
    calls = []
    monkeypatch.setattr("app.providers.llm.subprocess.run", fake_run(calls))
    llm.invoke([HumanMessage("hi"), AIMessage("hello"), HumanMessage("and you?")])
    assert calls[0][1]["input"] == "Human: hi\n\nAssistant: hello\n\nHuman: and you?\n\nAssistant:"
    assert "--system-prompt" not in calls[0][0]


def test_cli_error_is_raised_with_its_message(llm, monkeypatch):
    bad = json.dumps({"is_error": True, "result": "Not logged in"})
    monkeypatch.setattr("app.providers.llm.subprocess.run", fake_run([], stdout=bad, returncode=1))
    with pytest.raises(RuntimeError, match="Not logged in"):
        llm.invoke([SystemMessage("x"), HumanMessage("y")])


def test_missing_cli_gives_install_hint(monkeypatch):
    monkeypatch.setattr("app.providers.llm.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="not found on PATH"):
        ClaudeCLIChatModel().invoke("hi")


def test_timeout_is_reported(llm, monkeypatch):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr("app.providers.llm.subprocess.run", run)
    with pytest.raises(TimeoutError):
        llm.invoke("hi")
