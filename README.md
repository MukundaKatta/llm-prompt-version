# llm-prompt-version

[![PyPI](https://img.shields.io/pypi/v/llm-prompt-version.svg)](https://pypi.org/project/llm-prompt-version/)
[![Python](https://img.shields.io/pypi/pyversions/llm-prompt-version.svg)](https://pypi.org/project/llm-prompt-version/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Version and content-hash prompt templates over time.**

You ship a prompt. You tweak the wording. Cache hit rate drops, your eval
score moves, a user reports a regression. Now you need to know which exact
version of which prompt was live when that happened.

This library keeps a small in-memory (or JSON-backed) registry of prompt
templates. Every change gets a fresh monotonic version and a sha256 content
hash, so you can tag traces, build cache keys, and run A/B experiments that
attribute outcomes to specific prompt versions.

Zero dependencies. Stdlib only.

## Install

```bash
pip install llm-prompt-version
```

## Basic use

```python
from llm_prompt_version import PromptRegistry

reg = PromptRegistry()

# first call -> version 1
reg.register("classify_email", "You are an email classifier. Tag spam or ham.")

# different content -> version 2
reg.register("classify_email", "You are an email classifier. Reply spam/ham.")

# identical content -> still version 2 (no churn)
reg.register("classify_email", "You are an email classifier. Reply spam/ham.")

p = reg.get("classify_email")
print(p.version)        # 2
print(p.content_hash)   # "sha256:..."
print(p.created_at)     # "2026-05-24T18:42:11+00:00"
```

## History

```python
for v in reg.history("classify_email"):
    print(v.version, v.content_hash, v.created_at)

# pick a specific historical version
v1 = reg.get("classify_email", version=1)
```

Versions are monotonic per name and never reused. If you revert a prompt
back to an earlier exact string, you get a new version with the same
`content_hash` as the older one. That distinction lets you tell "rolled
back to the original copy" apart from "still on v1".

## Diff between two versions

```python
print(reg.diff("classify_email", 1, 2))
# --- classify_email@v1
# +++ classify_email@v2
# @@ -1 +1 @@
# -You are an email classifier. Tag spam or ham.
# +You are an email classifier. Reply spam/ham.
```

Standard `difflib.unified_diff` output. If the two versions share content,
the diff is empty.

## Save / load

```python
reg.save("prompts.json")

# later, in another process
reg = PromptRegistry.load("prompts.json")
assert reg.get("classify_email").version == 2
```

JSON only, no schema migration headaches. Files written by `save` round-trip
through `load`.

## Other things you can do

```python
reg.names()                    # ["classify_email", ...]
reg.has("classify_email")      # True
reg.delete("classify_email")   # remove all versions
```

Errors raise `PromptNotFoundError` (a subclass of `KeyError`) with `name`
and `version` attributes.

## Sibling libraries

- [`llm-message-hash-py`](https://pypi.org/project/llm-message-hash-py/) -
  canonical hash over a whole LLM request (messages, tools, params), useful
  for cache keys that include the user input, not just the system prompt.
- [`cachebench`](https://pypi.org/project/cachebench/) - prompt cache hit
  / miss observability and miss-aware retry.
- [`agentprompt-rs`](https://crates.io/crates/agentprompt-rs) - Rust
  Jinja2-based template engine with a role-aware Messages builder. Pair its
  rendered output with `llm-prompt-version` to track which version of the
  template fed into which call.

## License

MIT
