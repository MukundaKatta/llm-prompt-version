"""llm-prompt-version - version + content-hash prompt templates over time.

Track prompt template versions across iterations of an agent or app. Each
prompt has a stable name and a content-hash version. When the template
content changes (even whitespace), a new monotonic version is recorded, so
cache keys, telemetry, and A/B experiments can attribute differences to
specific prompt versions.

    from llm_prompt_version import PromptRegistry

    reg = PromptRegistry()
    reg.register("classify_email", "You are an email classifier. Tag spam or ham.")
    reg.register("classify_email", "You are an email classifier. Reply spam/ham.")

    p = reg.get("classify_email")
    # p.version == 2, p.content_hash starts with "sha256:"

    print(reg.diff("classify_email", 1, 2))   # unified diff
    reg.save("prompts.json")
    reg = PromptRegistry.load("prompts.json")

Sibling libraries:
- `llm-message-hash-py` (PyPI): canonical hash of a whole LLM request
- `cachebench` (PyPI): prompt-cache hit/miss observability
- `agentprompt-rs` (crates.io): Rust Jinja2 template engine for LLM prompts
"""

from llm_prompt_version.registry import (
    Prompt,
    PromptNotFoundError,
    PromptRegistry,
)

__version__ = "0.1.0"

__all__ = [
    "Prompt",
    "PromptNotFoundError",
    "PromptRegistry",
    "__version__",
]
