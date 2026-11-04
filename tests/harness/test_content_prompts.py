"""soliton_harness.content_prompts: the content-type prompt sets (ADR-042, plan step 2.5)."""
import re

import pytest

from soliton_harness import content_prompts, workloads

# A set never changes once records cite it: S-1's record (EXP-0051) cites this revision.
PINNED = {"content-v1": "soliton-prompts/content-v1@sha256:8b03e1022215a0d0"}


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


def test_every_set_with_a_definition_is_pinned():
    assert content_prompts.names() == sorted(PINNED)


def test_content_v1_has_sixteen_prompts_per_type_and_holds_out_every_fourth():
    entries = content_prompts.prompts("content-v1")
    assert len({e["id"] for e in entries}) == len(entries) == 64
    for kind in content_prompts.TYPES:
        of_kind = content_prompts.prompts("content-v1", kind=kind)
        assert len(of_kind) == 16
        assert [e["split"] for e in of_kind] == ["main", "main", "main", "held_out"] * 4
        assert [e["id"] for e in of_kind] == [f"{kind.replace('_', '-')}-{i:02d}" for i in range(1, 17)]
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


def test_code_copy_prompts_quote_one_file_at_a_commit():
    for e in content_prompts.prompts("content-v1", kind="code_copy"):
        path, commit = e["source"].split("@")
        content = e["messages"][0]["content"]
        assert re.fullmatch(r"[0-9a-f]{7,40}", commit)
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


def test_unknown_names_splits_and_types_are_refused():
    with pytest.raises(ValueError, match="no content prompt set"):
        content_prompts.load("content-v0")
    with pytest.raises(ValueError, match="unknown split"):
        content_prompts.prompts("content-v1", split="test")
    with pytest.raises(ValueError, match="unknown content type"):
        content_prompts.prompts("content-v1", kind="poetry")
    with pytest.raises(ValueError, match="unknown prompt mode"):
        content_prompts.tokens({"id": "x", "mode": "audio"}, FakeTokenizer(), 10)
