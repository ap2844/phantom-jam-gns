"""Config loading. All dataset and baseline choices live in TOML files under Configs/."""
from __future__ import annotations

import tomllib
from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """Return the nearest parent directory containing pyproject.toml."""
    p = (start or Path(__file__)).resolve()
    for d in [p, *p.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise FileNotFoundError("pyproject.toml not found above " + str(p))


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root() / path
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path from a config file."""
    path = Path(path)
    return path if path.is_absolute() else repo_root() / path
