"""Host stages of the qwen3_5 family: the tokenizer and chat-template files a checkpoint brings, and the token
embedding the runtime's lookup reads. The embedding lookup and sampling are the runtime's host ops; the spec lists all
four stages."""
import json
import pathlib

TOKENIZER = ("tokenizer.json", "tokenizer_config.json")
CHAT_TEMPLATE = "chat_template.jinja"
EMBEDDING = "language_model.model.embed_tokens.weight"   # mlx-lm's parameter path; the LM head's too when tied


def host_files(directory):
    """The checkpoint's tokenizer files and its chat template, which is a file of its own or a key of
    tokenizer_config.json; FileNotFoundError names what is missing."""
    d = pathlib.Path(directory)
    missing = [name for name in TOKENIZER if not (d / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{d}: no {', '.join(missing)}")
    if (d / CHAT_TEMPLATE).is_file():
        template = CHAT_TEMPLATE
    elif "chat_template" in json.loads((d / "tokenizer_config.json").read_text()):
        template = "tokenizer_config.json"
    else:
        raise FileNotFoundError(f"{d}: no chat template ({CHAT_TEMPLATE} or tokenizer_config.json's chat_template)")
    return {"tokenizer": list(TOKENIZER), "chat_template": template}
