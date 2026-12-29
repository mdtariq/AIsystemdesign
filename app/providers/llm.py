"""
The chat model: the local `claude -p` CLI wrapped as a LangChain BaseChatModel.

Because it is a real BaseChatModel, `prompt | llm | StrOutputParser()` chains and
LangGraph nodes work unchanged. Auth is whatever the `claude` CLI is logged in with,
so no Anthropic API key is needed here.
"""

import json
import shutil
import subprocess
import tempfile
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings


class ClaudeCLIChatModel(BaseChatModel):
    """Chat model that shells out to `claude -p` (print mode, no tools, no session saved)."""

    model: str = "haiku"  # alias ("haiku", "sonnet") or a full model name
    timeout: float = 120.0  # seconds per call
    claude_path: str = "claude"
    # The CLI has no temperature flag; the field is kept so settings stay in one shape.
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "claude_path": self.claude_path}

    @staticmethod
    def _split(messages: list[BaseMessage]) -> tuple[str, str]:
        """Return (system_prompt, conversation_text) for the CLI."""
        system = "\n\n".join(m.text for m in messages if isinstance(m, SystemMessage))
        turns = [m for m in messages if not isinstance(m, SystemMessage)]
        if len(turns) == 1:
            return system, turns[0].text
        labels = {"human": "Human", "ai": "Assistant"}
        transcript = "\n\n".join(f"{labels.get(m.type, m.type.title())}: {m.text}" for m in turns)
        return system, f"{transcript}\n\nAssistant:"

    def _command(self, system: str) -> list[str]:
        exe = shutil.which(self.claude_path)
        if exe is None:
            raise RuntimeError(
                f"`{self.claude_path}` not found on PATH. "
                "Install Claude Code and run `claude` once to log in."
            )
        cmd = [
            exe, "-p",
            "--model", self.model,
            "--output-format", "json",
            "--tools", "",  # plain text in, plain text out: no file or shell access
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--no-session-persistence",
        ]  # fmt: skip
        if system:
            cmd += ["--system-prompt", system]
        return cmd

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = self._split(messages)
        command = self._command(system)
        try:
            with tempfile.TemporaryDirectory() as cwd:  # keeps project CLAUDE.md out of the prompt
                proc = subprocess.run(
                    command,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=cwd,
                )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"`claude -p` timed out after {self.timeout:.0f}s") from error

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            payload = {}
        if proc.returncode != 0 or payload.get("is_error") or "result" not in payload:
            detail = payload.get("result") or proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"`claude -p` failed (exit {proc.returncode}): {detail}")

        text = payload["result"]
        for s in stop or []:  # the CLI has no stop sequences; apply them afterwards
            text = text.split(s, 1)[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def get_llm(settings: Settings) -> ClaudeCLIChatModel:
    """The chat model used everywhere in DocuMind."""
    return ClaudeCLIChatModel(
        model=settings.llm_model,
        temperature=settings.temperature,
        timeout=settings.llm_timeout,
        claude_path=settings.claude_path,
    )
