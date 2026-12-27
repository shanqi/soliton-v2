"""Host stages of the gemma4 family: the tokenizer and chat-template files a checkpoint brings, and the two tables of
token rows the host looks up: the token embeddings, which are the LM head's weights too, and the per-layer token
embeddings, whose row holds a part for every block."""
import json
import pathlib

TOKENIZER = ("tokenizer.json", "tokenizer_config.json")
CHAT_TEMPLATE = "chat_template.jinja"
EMBEDDING = "language_model.model.embed_tokens.weight"               # mlx-lm's parameter paths
LAYER_EMBEDDING = "language_model.model.embed_tokens_per_layer.weight"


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
