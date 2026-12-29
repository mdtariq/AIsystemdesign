import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.llm import get_llm


def test_defaults(settings):
    assert settings.app_name == "DocuMind"
    assert settings.llm_model == "haiku"
    assert settings.temperature == 0.0


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("TEMPERATURE", "0.5")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "claude-sonnet-5-5"
    assert settings.temperature == 0.5


def test_bad_values_fail_early(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "very hot")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)



def test_get_llm_uses_settings(settings):
    llm = get_llm(settings)  # builds the wrapper only; the CLI is not run
    assert llm.model == settings.llm_model
    assert llm.timeout == settings.llm_timeout
    assert llm.claude_path == settings.claude_path
