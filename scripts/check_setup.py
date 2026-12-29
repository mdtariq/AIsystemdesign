"""
Check your setup before you start. Nothing secret is printed.

Run:  uv run python scripts/check_setup.py
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "app" importable
sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles

from app.config import ROOT, get_settings  # noqa: E402
from app.providers.embeddings import get_embeddings  # noqa: E402
from app.providers.llm import get_llm  # noqa: E402


def check_python() -> tuple[bool, str]:
    version = ".".join(map(str, sys.version_info[:3]))
    return sys.version_info >= (3, 11), f"Python {version} (need 3.11+)"


def check_env_file() -> tuple[bool, str]:
    if (ROOT / ".env").exists():
        return True, ".env found"
    return False, ".env missing. Run: cp .env.example .env"


def check_claude_cli() -> tuple[bool, str]:
    path = shutil.which(get_settings().claude_path)
    if path is None:
        return False, "`claude` not found on PATH. Install Claude Code and log in once."
    return True, f"claude CLI found at {path}"


def check_embeddings() -> tuple[bool, str]:
    settings = get_settings()
    try:
        size = len(get_embeddings(settings).embed_query("ready"))
    except Exception as error:  # first run downloads the model, so show network errors too
        return False, f"{settings.embedding_model} failed: {type(error).__name__}: {error}"
    return True, f"{settings.embedding_model} works ({size}-dim vectors)"


def check_llm() -> tuple[bool, str]:
    settings = get_settings()
    try:
        reply = get_llm(settings).invoke("Reply with the single word: ready")
    except Exception as error:  # show any failure (bad key, no network, wrong model...)
        return False, f"{settings.llm_model} call failed: {type(error).__name__}: {error}"
    return True, f"{settings.llm_model} replied: {reply.content!r}"


def main() -> int:
    all_ok = True
    for check in (check_python, check_env_file, check_claude_cli, check_embeddings, check_llm):
        ok, message = check()
        print(f"{'✅' if ok else '❌'} {message}")
        if not ok:
            all_ok = False
            break  # later checks depend on earlier ones
    print("\nAll good, you're ready! 🚀" if all_ok else "\nFix the ❌ above and run again.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
