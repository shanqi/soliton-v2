"""soliton_harness.content_prompts: the content-type prompt sets (ADR-042, plan step 2.5)."""
import hashlib
import json
import re

import pytest

from soliton_harness import content_prompts, workloads

# A set never changes once records cite it: S-1's record (EXP-0051) cites this revision.
PINNED = {"content-v1": "soliton-prompts/content-v1@sha256:f61a5db897b8857a"}
# The revision covers the texts; the random-id rule is pinned here, at the 27B's vocabulary (checkpoints.vocab_size).
RANDOM_IDS = {"content-v1": (248320, "f54fb86706e07bb8")}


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


def test_content_v1_has_sixteen_prompts_per_type():
    entries = content_prompts.prompts("content-v1")
    assert len({e["id"] for e in entries}) == len(entries) == 64
    for kind in content_prompts.TYPES:
        assert len(content_prompts.prompts("content-v1", kind=kind)) == 16
    assert len(content_prompts.prompts("content-v1", split="main")) == 48
    assert len(content_prompts.prompts("content-v1", split="held_out")) == 16


def test_content_v1_entries_have_the_fields_of_their_mode():
    for e in content_prompts.prompts("content-v1"):
        mode = {"prose": "text", "code_copy": "chat", "chat": "chat", "random": "random"}[e["type"]]
        assert e["mode"] == mode, e["id"]
        if mode == "text":
            assert e["text"].strip() and set(e) == {"id", "type", "split", "mode", "text"}
        elif mode == "chat":
            assert e["thinking"] is False
            assert [m["role"] for m in e["messages"]] == ["user"] and e["messages"][0]["content"].strip()
        else:
            assert e["length"] == 512 and e["seed"] >= 0


def test_code_copy_prompts_quote_one_file_at_a_full_commit():
    for e in content_prompts.prompts("content-v1", kind="code_copy"):
        path, commit = e["source"].split("@")
        content = e["messages"][0]["content"]
        assert re.fullmatch(r"[0-9a-f]{40}", commit)
        assert content.startswith(f"Here is the file `{path}` from my project:\n\n```")
        assert content.count("```") == 2 and content.endswith("with no explanation before or after it.")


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


@pytest.mark.parametrize("changes", [
    {"format_version": 2},
    {"name": "other"},
    {"prompts": [{"id": "prose-01", "type": "prose", "split": "heldout", "mode": "text", "text": "a"}]},
    {"prompts": [{"id": "prose-01", "type": "poetry", "split": "main", "mode": "text", "text": "a"}]},
    {"prompts": [{"id": "chat-01", "type": "chat", "split": "main", "mode": "chat", "messages": []}]},
    {"prompts": [{"id": "a", "type": "prose", "split": "main", "mode": "text", "text": "a"},
                 {"id": "a", "type": "prose", "split": "main", "mode": "text", "text": "b"}]},
])
def test_a_malformed_definition_is_refused(tmp_path, monkeypatch, changes):
    monkeypatch.setattr(content_prompts, "DATA", tmp_path)
    write_set(tmp_path, "set-x", changes)
    with pytest.raises(content_prompts.PromptSetError):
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
