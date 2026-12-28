"""Minimal repo-root `.env` fallback for direct Python runs outside `make`.

`make` already exports `.env`; these helpers let `python -m ...` read the same
values without overriding variables explicitly set in the shell environment.
Values (especially API keys) are never logged.
"""

from __future__ import annotations

import os
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def dotenv_path() -> pathlib.Path:
    override = os.environ.get("RTLCODINGAGENT_DOTENV", "").strip()
    return pathlib.Path(override) if override else REPO_ROOT / ".env"


def read_dotenv(path: pathlib.Path | None = None) -> dict[str, str]:
    target = path or dotenv_path()
    out: dict[str, str] = {}
    if not target.is_file():
        return out
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def env_value(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    if val:
        return val
    dotenv_val = read_dotenv().get(name, "")
    return dotenv_val if dotenv_val else default
