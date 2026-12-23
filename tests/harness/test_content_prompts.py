"""soliton_harness.content_prompts: the content-type prompt sets (ADR-042, plan step 2.5)."""
import hashlib
import json
import pathlib
import re
import subprocess

import pytest

from soliton_harness import content_prompts, schemas, workloads

# A set never changes once records cite it: S-1's record (EXP-0051) cites this revision.
PINNED = {"content-v1": "soliton-prompts/content-v1@sha256:f61a5db897b8857a"}
# The revision covers the definition, not the random-id rule, which is pinned here at the 27B's vocabulary
# (checkpoints.vocab_size).
RANDOM_IDS = {"content-v1": (248320, "f54fb86706e07bb8")}
# content-v1 names the commit its code copies were taken at by an id from before the repository's history was
# published; the same tree is this commit in the published history (prompt_data/README.md).
PUBLISHED = {"25379bca039dfc32871eaea242460520d69e9343": "de520eeddd7dbe5e3b3a26ea915c965e8d493571"}


class FakeTokenizer:
    """Records how prompts reach it; ids are character codes."""

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append(("encode", add_special_tokens))
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking):
        self.calls.append(("template", add_generation_prompt, tokenize, enable_thinking))
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


@pytest.mark.parametrize("name", sorted(PINNED))
def test_a_cited_set_keeps_its_revision(name):
    assert content_prompts.revision(name) == PINNED[name]


@pytest.mark.parametrize("name", sorted(RANDOM_IDS))
def test_a_cited_set_keeps_its_random_ids(name):
    vocab, digest = RANDOM_IDS[name]
    ids = [content_prompts.tokens(e, None, vocab) for e in content_prompts.prompts(name, kind="random")]
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] == digest


def test_every_set_with_a_definition_is_pinned():
    assert content_prompts.names() == sorted(PINNED) == sorted(RANDOM_IDS)


@pytest.mark.parametrize("name", content_prompts.names())
def test_every_set_holds_out_every_fourth_prompt_of_each_type(name):
    for kind in content_prompts.TYPES:
        of_kind = content_prompts.prompts(name, kind=kind)
        assert [e["split"] for e in of_kind] == ["held_out" if i % 4 == 3 else "main" for i in range(len(of_kind))]
        assert [e["id"] for e in of_kind] == [f"{kind.replace('_', '-')}-{i:02d}" for i in range(1, len(of_kind) + 1)]


def test_content_v1_has_sixteen_prompts_per_type_with_thinking_off():
    entries = content_prompts.prompts("content-v1")
    assert len({e["id"] for e in entries}) == len(entries) == 64
    for kind in content_prompts.TYPES:
        assert len(content_prompts.prompts("content-v1", kind=kind)) == 16
    assert len(content_prompts.prompts("content-v1", split="main")) == 48
    assert len(content_prompts.prompts("content-v1", split="held_out")) == 16
    assert all(e["thinking"] is False for e in entries if e["mode"] == "chat")
    assert all(e["length"] == 512 for e in entries if e["mode"] == "random")


@pytest.mark.parametrize("name", content_prompts.names())
def test_every_set_gives_each_type_its_mode(name):
    for e in content_prompts.prompts(name):
        mode = {"prose": "text", "code_copy": "chat", "chat": "chat", "random": "random"}[e["type"]]
        assert e["mode"] == mode, e["id"]
        if mode == "text":
            assert e["text"].strip()
        elif mode == "chat":
            assert e["messages"][-1]["role"] == "user" and all(m["content"].strip() for m in e["messages"])


@pytest.mark.parametrize("name", content_prompts.names())
def test_every_code_copy_prompt_quotes_one_file_at_a_full_commit(name):
    for e in content_prompts.prompts(name, kind="code_copy"):
        path, commit = e["source"].split("@")
        content = e["messages"][0]["content"]
        assert re.fullmatch(r"[0-9a-f]{40}", commit)
        assert content.startswith(f"Here is the file `{path}` from my project:\n\n```")
        assert content.count("```") == 2 and content.endswith("with no explanation before or after it.")


@pytest.mark.parametrize("name", content_prompts.names())
def test_a_code_copy_prompt_holds_its_file_as_its_commit_has_it(name):
    """A code-copy prompt is a snapshot, the file's text at the commit its source names, whatever the tree holds now.
    Skipped where the clone has no such commit (a shallow clone, an archive without history)."""
    root = pathlib.Path(__file__).resolve().parents[2]
    for e in content_prompts.prompts(name, kind="code_copy"):
        path, commit = e["source"].split("@")
        try:
            shown = subprocess.run(["git", "-C", str(root), "show", f"{PUBLISHED.get(commit, commit)}:{path}"],
                                   capture_output=True)
        except OSError:
            pytest.skip("git is not installed")
        if shown.returncode != 0:
            pytest.skip(f"this clone has no commit {PUBLISHED.get(commit, commit)}")
        assert shown.stdout.decode().rstrip("\n") in e["messages"][0]["content"], e["id"]


def test_tokens_follow_each_mode():
    tok = FakeTokenizer()
    text, chat, random = (content_prompts.prompts("content-v1", kind=k)[0] for k in ("prose", "chat", "random"))
    assert content_prompts.tokens(text, tok, 1000) == [ord(c) for c in text["text"]]
    ids = content_prompts.tokens(chat, tok, 1000)
    assert ids == [ord(c) for c in f"<user>{chat['messages'][0]['content']}<assistant>"]
    assert tok.calls == [("encode", True), ("template", True, False, False), ("encode", False)]
    assert content_prompts.tokens(random, tok, 1000) == workloads.prompt_tokens(random["seed"], 512, 1000)


def test_a_chat_entry_passes_its_own_thinking_mode():
    tok = FakeTokenizer()
    entry = {"id": "x", "mode": "chat", "thinking": True, "messages": [{"role": "user", "content": "hi"}]}
    content_prompts.tokens(entry, tok, 10)
    assert tok.calls[0] == ("template", True, False, True)


def write_set(directory, file_name, changes=None):
    data = {"name": file_name, "format": "soliton-prompt-set", "format_version": 1,
            "prompts": [{"id": "prose-01", "type": "prose", "split": "main", "mode": "text", "text": "Once"}]}
    data.update(changes or {})
    (directory / f"{file_name}.json").write_text(json.dumps(data))


@pytest.mark.parametrize("changes, reason", [
    ({"format_version": 2}, "/format_version"),
    ({"name": "other"}, "names the set 'other'"),
    ({"prompts": [{"id": "prose-01", "type": "prose", "split": "heldout", "mode": "text", "text": "a"}]},
     "/prompts/0/split"),
    ({"prompts": [{"id": "prose-01", "type": "poetry", "split": "main", "mode": "text", "text": "a"}]},
     "/prompts/0/type"),
    ({"prompts": [{"id": "random-01", "type": "random", "split": "main", "mode": "text", "text": "a"}]},
     "/prompts/0/type"),
    ({"prompts": [{"id": "chat-01", "type": "chat", "split": "main", "mode": "chat", "thinking": False,
                   "messages": []}]}, "/prompts/0/messages"),
    ({"prompts": [{"id": "chat-01", "type": "chat", "split": "main", "mode": "chat", "thinking": "false",
                   "messages": [{"role": "user", "content": "hi"}]}]}, "/prompts/0/thinking"),
    ({"prompts": [{"id": "random-01", "type": "random", "split": "main", "mode": "random", "seed": "1",
                   "length": 512}]}, "/prompts/0/seed"),
    ({"prompts": []}, "/prompts: "),
    ({"prompts": [{"type": "prose", "split": "main", "mode": "text", "text": "a"}]},
     "/prompts/0: 'id' is a required property"),
    ({"prompts": [{"id": "chat-01", "type": "chat", "split": "main", "mode": "chat", "thinking": False,
                   "source": "tools/x.py@" + "0" * 40, "messages": [{"role": "user", "content": "hi"}]}]},
     "/prompts/0/source"),
    ({"prompts": [{"id": "a", "type": "prose", "split": "main", "mode": "text", "text": "a"},
                  {"id": "a", "type": "prose", "split": "main", "mode": "text", "text": "b"}]}, "ids repeat"),
])
def test_a_malformed_definition_is_refused_for_its_reason(tmp_path, monkeypatch, changes, reason):
    monkeypatch.setattr(content_prompts, "DATA", tmp_path)
    write_set(tmp_path, "set-x", changes)
    with pytest.raises(content_prompts.PromptSetError, match=re.escape(reason)):
        content_prompts.load("set-x")


@pytest.mark.parametrize("text, reason", [
    ("[1, 2]", "/: not an object"),
    ("{not json", "Expecting property name"),
    ('{"name": "set-x", "format": "soliton-prompt-set", "format_version": 1}', "'prompts' is a required property"),
    ('{"name": "set-x", "format": "soliton-prompt-set", "format_version": 1, "prompts": [{"id": "random-01", '
     '"type": "random", "split": "main", "mode": "random", "seed": 1.0, "length": 512}]}', "has a fraction"),
    ('{"name": "set-x", "format": "soliton-prompt-set", "format_version": 1, "prompts": [{"id": "random-01", '
     '"type": "random", "split": "main", "mode": "random", "seed": 1, "length": 5e2}]}', "has a fraction"),
])
def test_a_file_that_is_no_set_is_refused(tmp_path, monkeypatch, text, reason):
    monkeypatch.setattr(content_prompts, "DATA", tmp_path)
    (tmp_path / "set-x.json").write_text(text)
    with pytest.raises(content_prompts.PromptSetError, match=re.escape(reason)):
        content_prompts.load("set-x")


def test_a_wellformed_definition_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(content_prompts, "DATA", tmp_path)
    write_set(tmp_path, "set-x")
    assert [p["id"] for p in content_prompts.prompts("set-x")] == ["prose-01"]


def test_unknown_names_splits_and_types_are_refused():
    for name in ("content-v0", "../prompt_data/content-v1", "", "Content-V1"):
        with pytest.raises(content_prompts.PromptSetError):
            content_prompts.load(name)
    with pytest.raises(content_prompts.PromptSetError, match="unknown split"):
        content_prompts.prompts("content-v1", split="test")
    with pytest.raises(content_prompts.PromptSetError, match="unknown content type"):
        content_prompts.prompts("content-v1", kind="poetry")
    with pytest.raises(content_prompts.PromptSetError, match="unknown prompt mode"):
        content_prompts.tokens({"id": "x", "mode": "audio"}, FakeTokenizer(), 10)


def test_the_filters_name_the_schemas_types_and_splits():
    schema = schemas.validator("soliton-prompt-set").schema
    prompt = schema["$defs"]["prompt"]["properties"]
    # the content types are a definition shared with the record schema (W8's points)
    assert prompt["type"] == {"$ref": "#/$defs/content_type"}
    assert list(content_prompts.TYPES) == schema["$defs"]["content_type"]["enum"]
    assert list(content_prompts.SPLITS) == prompt["split"]["enum"]
    rules = schemas.validator("soliton-prompt-set").schema["$defs"]["prompt"]["allOf"]
    no_source = next(r["if"]["properties"]["type"]["enum"] for r in rules
                     if r["then"].get("properties", {}).get("source") == {"not": {}})
    assert sorted(no_source + ["code_copy"]) == sorted(content_prompts.TYPES)   # every type is ruled on its source
