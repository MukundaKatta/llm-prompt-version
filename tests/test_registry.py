import dataclasses
import hashlib
import json
import re
from pathlib import Path

import pytest

from llm_prompt_version import Prompt, PromptNotFoundError, PromptRegistry

# ---------- register: versioning ----------


def test_register_once_assigns_version_one():
    reg = PromptRegistry()
    p = reg.register("classify", "v1 body")
    assert p.name == "classify"
    assert p.version == 1
    assert p.content == "v1 body"


def test_register_identical_content_does_not_increment():
    reg = PromptRegistry()
    p1 = reg.register("classify", "same body")
    p2 = reg.register("classify", "same body")
    assert p1.version == 1
    assert p2.version == 1
    # exact same object semantics (no new Prompt created)
    assert p1 is p2
    assert len(reg.history("classify")) == 1


def test_register_different_content_increments_version():
    reg = PromptRegistry()
    p1 = reg.register("classify", "first")
    p2 = reg.register("classify", "second")
    assert p1.version == 1
    assert p2.version == 2
    assert p1.content != p2.content


def test_register_increments_monotonically_many_times():
    reg = PromptRegistry()
    for i in range(1, 6):
        p = reg.register("seq", f"body-{i}")
        assert p.version == i


def test_whitespace_change_creates_new_version():
    reg = PromptRegistry()
    reg.register("p", "hello world")
    p2 = reg.register("p", "hello world ")  # trailing space
    assert p2.version == 2


def test_multiple_names_have_independent_counters():
    reg = PromptRegistry()
    reg.register("a", "a1")
    reg.register("a", "a2")
    reg.register("b", "b1")
    assert reg.get("a").version == 2
    assert reg.get("b").version == 1


def test_reverted_content_gets_new_version_not_v1():
    reg = PromptRegistry()
    reg.register("p", "alpha")  # v1
    reg.register("p", "beta")  # v2
    p3 = reg.register("p", "alpha")  # content matches v1 but is fresh v3
    assert p3.version == 3
    # the v1 record still exists and is unchanged
    assert reg.get("p", 1).content == "alpha"
    assert reg.get("p", 1).version == 1
    # v3 has identical content + hash as v1 but distinct version/created_at
    v1 = reg.get("p", 1)
    v3 = reg.get("p", 3)
    assert v1.content_hash == v3.content_hash
    assert v1.version != v3.version


# ---------- get / history / has / names ----------


def test_get_latest_returns_most_recent_version():
    reg = PromptRegistry()
    reg.register("p", "one")
    reg.register("p", "two")
    reg.register("p", "three")
    assert reg.get("p").version == 3
    assert reg.get("p").content == "three"


def test_get_by_version_returns_historical():
    reg = PromptRegistry()
    reg.register("p", "one")
    reg.register("p", "two")
    p = reg.get("p", version=1)
    assert p.version == 1
    assert p.content == "one"


def test_get_missing_name_raises():
    reg = PromptRegistry()
    with pytest.raises(PromptNotFoundError) as exc:
        reg.get("missing")
    assert exc.value.name == "missing"


def test_get_missing_version_raises():
    reg = PromptRegistry()
    reg.register("p", "one")
    with pytest.raises(PromptNotFoundError) as exc:
        reg.get("p", version=99)
    assert exc.value.version == 99


def test_history_returns_ascending_order():
    reg = PromptRegistry()
    reg.register("p", "a")
    reg.register("p", "b")
    reg.register("p", "c")
    versions = reg.history("p")
    assert [v.version for v in versions] == [1, 2, 3]
    assert [v.content for v in versions] == ["a", "b", "c"]


def test_history_missing_name_raises():
    reg = PromptRegistry()
    with pytest.raises(PromptNotFoundError):
        reg.history("nope")


def test_history_returns_copy_not_internal_list():
    reg = PromptRegistry()
    reg.register("p", "a")
    h = reg.history("p")
    h.clear()
    # internal state untouched
    assert len(reg.history("p")) == 1


def test_names_lists_all_registered():
    reg = PromptRegistry()
    reg.register("first", "x")
    reg.register("second", "y")
    assert set(reg.names()) == {"first", "second"}


def test_has_reports_presence():
    reg = PromptRegistry()
    assert reg.has("x") is False
    reg.register("x", "body")
    assert reg.has("x") is True


# ---------- delete ----------


def test_delete_removes_all_versions():
    reg = PromptRegistry()
    reg.register("p", "a")
    reg.register("p", "b")
    reg.delete("p")
    assert reg.has("p") is False
    with pytest.raises(PromptNotFoundError):
        reg.get("p")
    with pytest.raises(PromptNotFoundError):
        reg.history("p")


def test_delete_missing_raises():
    reg = PromptRegistry()
    with pytest.raises(PromptNotFoundError):
        reg.delete("ghost")


# ---------- hashing / metadata ----------


def test_content_hash_is_sha256_of_utf8_content():
    reg = PromptRegistry()
    body = "hello prompt"
    p = reg.register("p", body)
    expected = "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert p.content_hash == expected


def test_content_hash_stable_across_registrations():
    reg1 = PromptRegistry()
    reg2 = PromptRegistry()
    body = "same body string"
    p1 = reg1.register("a", body)
    p2 = reg2.register("b", body)
    # same content -> same hash even across registries and names
    assert p1.content_hash == p2.content_hash


def test_created_at_populated_iso8601_utc():
    reg = PromptRegistry()
    p = reg.register("p", "body")
    assert isinstance(p.created_at, str)
    # cheap ISO 8601 sanity check; should parse and have a TZ suffix
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", p.created_at)
    assert p.created_at.endswith("+00:00")


def test_prompt_is_frozen():
    reg = PromptRegistry()
    p = reg.register("p", "body")
    # frozen dataclasses raise FrozenInstanceError on attempted mutation
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.version = 99  # type: ignore[misc]


# ---------- diff ----------


def test_diff_returns_unified_diff_format():
    reg = PromptRegistry()
    reg.register("p", "line one\nline two\n")
    reg.register("p", "line one\nline TWO\n")
    out = reg.diff("p", 1, 2)
    # unified diff hallmark: ---, +++, @@ hunk header
    assert "--- p@v1" in out
    assert "+++ p@v2" in out
    assert "@@" in out
    assert "-line two" in out
    assert "+line TWO" in out


def test_diff_identical_versions_is_empty():
    reg = PromptRegistry()
    reg.register("p", "alpha")  # v1
    reg.register("p", "beta")  # v2
    reg.register("p", "alpha")  # v3 - same content as v1
    assert reg.diff("p", 1, 3) == ""


def test_diff_missing_version_raises():
    reg = PromptRegistry()
    reg.register("p", "a")
    with pytest.raises(PromptNotFoundError):
        reg.diff("p", 1, 5)


# ---------- save / load ----------


def test_save_load_round_trip(tmp_path: Path):
    reg = PromptRegistry()
    reg.register("classify", "v1 body")
    reg.register("classify", "v2 body")
    reg.register("summarize", "only one")
    p_v1 = reg.get("classify", 1)
    p_v2 = reg.get("classify", 2)

    path = tmp_path / "prompts.json"
    reg.save(path)

    loaded = PromptRegistry.load(path)
    assert set(loaded.names()) == {"classify", "summarize"}
    assert loaded.get("classify").version == 2
    assert loaded.get("classify").content == "v2 body"
    # round-tripped Prompt records compare equal to originals
    assert loaded.get("classify", 1) == p_v1
    assert loaded.get("classify", 2) == p_v2
    assert loaded.get("summarize").content == "only one"


def test_save_writes_well_formed_json(tmp_path: Path):
    reg = PromptRegistry()
    reg.register("p", "body")
    path = tmp_path / "out.json"
    reg.save(path)
    parsed = json.loads(path.read_text())
    assert "prompts" in parsed
    assert "p" in parsed["prompts"]
    versions = parsed["prompts"]["p"]
    assert isinstance(versions, list)
    assert versions[0]["name"] == "p"
    assert versions[0]["version"] == 1
    assert versions[0]["content"] == "body"
    assert versions[0]["content_hash"].startswith("sha256:")


def test_load_rejects_bad_payload(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError):
        PromptRegistry.load(bad)


def test_load_rejects_entry_missing_required_field(tmp_path: Path):
    # an entry missing 'content_hash' should raise ValueError, not a bare KeyError
    payload = {
        "version": 1,
        "prompts": {
            "p": [
                {
                    "name": "p",
                    "version": 1,
                    "content": "a",
                    # content_hash and created_at intentionally omitted
                }
            ],
        },
    }
    path = tmp_path / "bad_entry.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        PromptRegistry.load(path)


def test_load_uses_outer_name_as_authoritative(tmp_path: Path):
    # the per-entry 'name' disagrees with the dict key; the dict key wins
    payload = {
        "version": 1,
        "prompts": {
            "real_name": [
                {
                    "name": "stale_name",
                    "version": 1,
                    "content": "a",
                    "content_hash": "sha256:deadbeef",
                    "created_at": "2026-05-23T00:00:00+00:00",
                }
            ],
        },
    }
    path = tmp_path / "name_mismatch.json"
    path.write_text(json.dumps(payload))
    reg = PromptRegistry.load(path)
    assert reg.names() == ["real_name"]
    assert reg.get("real_name").name == "real_name"


def test_load_sorts_versions_defensively(tmp_path: Path):
    # write file with versions in non-ascending order; load should fix
    payload = {
        "version": 1,
        "prompts": {
            "p": [
                {
                    "name": "p",
                    "version": 2,
                    "content": "second",
                    "content_hash": "sha256:deadbeef",
                    "created_at": "2026-05-24T00:00:00+00:00",
                },
                {
                    "name": "p",
                    "version": 1,
                    "content": "first",
                    "content_hash": "sha256:cafebabe",
                    "created_at": "2026-05-23T00:00:00+00:00",
                },
            ],
        },
    }
    path = tmp_path / "out.json"
    path.write_text(json.dumps(payload))
    reg = PromptRegistry.load(path)
    assert [p.version for p in reg.history("p")] == [1, 2]
    # latest should now correctly be v2
    assert reg.get("p").version == 2


# ---------- input validation ----------


def test_register_empty_name_raises():
    reg = PromptRegistry()
    with pytest.raises(ValueError):
        reg.register("", "body")


def test_register_non_string_content_raises():
    reg = PromptRegistry()
    with pytest.raises(TypeError):
        reg.register("p", 123)  # type: ignore[arg-type]


# ---------- isinstance / structural checks ----------


def test_get_returns_prompt_instance():
    reg = PromptRegistry()
    reg.register("p", "body")
    assert isinstance(reg.get("p"), Prompt)
