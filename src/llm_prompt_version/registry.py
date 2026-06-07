"""Core PromptRegistry implementation.

Tracks prompt template versions over time. Each prompt has a stable name and
a content-hash version. When the template content changes (even by a single
whitespace character), a new monotonic version is assigned so cache keys,
telemetry, and A/B experiments can attribute differences to specific prompt
versions.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PromptNotFoundError(KeyError):
    """Raised when a prompt name or specific version cannot be found.

    Attributes:
        name: the prompt name that was requested
        version: the specific version requested, or None if the lookup was for
                 the latest version of an unknown name
    """

    def __init__(self, name: str, version: int | None = None):
        self.name = name
        self.version = version
        if version is None:
            msg = f"prompt not found: {name!r}"
        else:
            msg = f"prompt {name!r} has no version {version}"
        super().__init__(msg)


@dataclass(frozen=True)
class Prompt:
    """An immutable record of a registered prompt at a specific version.

    Attributes:
        name: stable identifier for the prompt
        version: monotonic per-name version number, starting at 1
        content: the prompt template text
        content_hash: hex sha256 of the content, prefixed with "sha256:"
        created_at: ISO 8601 UTC timestamp of when this version was recorded
    """

    name: str
    version: int
    content: str
    content_hash: str
    created_at: str


def _hash_content(content: str) -> str:
    """Return a `sha256:<hex>` digest of `content` (UTF-8 encoded)."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _now_iso() -> str:
    """Return current UTC time as an ISO 8601 string (seconds precision)."""
    # use timezone-aware UTC; isoformat() ends in +00:00 which is valid ISO 8601
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class _PromptHistory:
    """Internal: ordered list of versions for one prompt name."""

    versions: list[Prompt] = field(default_factory=list)

    @property
    def next_version(self) -> int:
        return self.versions[-1].version + 1 if self.versions else 1

    @property
    def latest(self) -> Prompt | None:
        return self.versions[-1] if self.versions else None


class PromptRegistry:
    """In-memory registry of prompts and their versions.

    The registry is keyed by prompt name. Each name has an independent
    monotonic version counter starting at 1. Registering identical content
    twice is a no-op (the existing latest is returned). Registering different
    content increments the per-name version counter and records a new Prompt.

    Versions are never reused even when content reverts to an earlier hash,
    so reverting v3 back to the v1 string still produces a fresh v4.
    """

    def __init__(self) -> None:
        self._prompts: dict[str, _PromptHistory] = {}

    # ---- mutation ----

    def register(self, name: str, content: str) -> Prompt:
        """Register `content` under `name`.

        If `content` matches the current latest version's content (by hash),
        return that existing Prompt unchanged. Otherwise create a new Prompt
        at `latest.version + 1` (or version 1 if the name is new) and return
        it.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(content, str):
            raise TypeError("content must be a string")

        history = self._prompts.setdefault(name, _PromptHistory())
        new_hash = _hash_content(content)
        latest = history.latest
        if latest is not None and latest.content_hash == new_hash:
            return latest

        prompt = Prompt(
            name=name,
            version=history.next_version,
            content=content,
            content_hash=new_hash,
            created_at=_now_iso(),
        )
        history.versions.append(prompt)
        return prompt

    def delete(self, name: str) -> None:
        """Remove all versions of `name`. Raises PromptNotFoundError if the
        name was never registered."""
        if name not in self._prompts:
            raise PromptNotFoundError(name)
        del self._prompts[name]

    # ---- lookup ----

    def get(self, name: str, version: int | None = None) -> Prompt:
        """Return the prompt for `name`. With no `version`, returns the
        latest. With a `version`, returns that specific historical version.

        Raises PromptNotFoundError if the name is unknown or the requested
        version was never recorded.
        """
        history = self._prompts.get(name)
        if history is None or not history.versions:
            raise PromptNotFoundError(name, version)
        if version is None:
            # latest is non-None here because versions is non-empty
            latest = history.latest
            assert latest is not None
            return latest
        for p in history.versions:
            if p.version == version:
                return p
        raise PromptNotFoundError(name, version)

    def history(self, name: str) -> list[Prompt]:
        """Return all versions of `name`, ordered ascending by version.
        Raises PromptNotFoundError if the name is unknown."""
        history = self._prompts.get(name)
        if history is None or not history.versions:
            raise PromptNotFoundError(name)
        # return a copy so callers can't mutate internal state
        return list(history.versions)

    def names(self) -> list[str]:
        """Return all registered prompt names (insertion order)."""
        return list(self._prompts.keys())

    def has(self, name: str) -> bool:
        """Return True if at least one version of `name` is registered."""
        history = self._prompts.get(name)
        return history is not None and bool(history.versions)

    # ---- diffing ----

    def diff(self, name: str, v1: int, v2: int) -> str:
        """Return a unified diff between two versions of `name`.

        The diff is produced by `difflib.unified_diff` and includes a header
        with the version labels (e.g. `--- name@v1`, `+++ name@v2`). Returns
        an empty string when the two versions have identical content.
        """
        p1 = self.get(name, v1)
        p2 = self.get(name, v2)
        # splitlines(keepends=True) preserves trailing newlines so the diff
        # output matches the source byte-for-byte where possible.
        lines = difflib.unified_diff(
            p1.content.splitlines(keepends=True),
            p2.content.splitlines(keepends=True),
            fromfile=f"{name}@v{v1}",
            tofile=f"{name}@v{v2}",
        )
        return "".join(lines)

    # ---- persistence ----

    def save(self, path: str | Path) -> None:
        """Write the full registry to `path` as JSON.

        The on-disk format is `{"prompts": {name: [Prompt, ...], ...}}`. This
        is a stable shape that `load` can round-trip.
        """
        payload: dict[str, Any] = {
            "version": 1,
            "prompts": {
                name: [asdict(p) for p in hist.versions] for name, hist in self._prompts.items()
            },
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, sort_keys=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> PromptRegistry:
        """Load a registry previously written by `save`. Unknown fields are
        ignored to allow forward-compatible additions."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("registry file must contain a JSON object")
        prompts_obj = raw.get("prompts", {})
        if not isinstance(prompts_obj, dict):
            raise ValueError("'prompts' field must be a JSON object")
        reg = cls()
        for name, versions in prompts_obj.items():
            if not isinstance(versions, list):
                raise ValueError(f"versions for {name!r} must be a list")
            history = _PromptHistory()
            for entry in versions:
                if not isinstance(entry, dict):
                    raise ValueError(f"version entries for {name!r} must be objects")
                missing = {"version", "content", "content_hash", "created_at"} - entry.keys()
                if missing:
                    raise ValueError(
                        f"version entry for {name!r} missing fields: {sorted(missing)}"
                    )
                history.versions.append(
                    Prompt(
                        # the outer dict key is authoritative for the name
                        name=name,
                        version=int(entry["version"]),
                        content=entry["content"],
                        content_hash=entry["content_hash"],
                        created_at=entry["created_at"],
                    )
                )
            # sort defensively so on-disk order doesn't break version ordering
            history.versions.sort(key=lambda p: p.version)
            reg._prompts[name] = history
        return reg
