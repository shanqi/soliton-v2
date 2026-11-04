"""Pinned prompt sets for references and oracles. A set never changes once entries exist for it; a new one gets a
new name.

v1 holds raw texts (no chat template) across prose, science, code, arithmetic, structured data, Chinese, a
repeated pattern and a worked answer, several ending mid-sentence so that the continuation is constrained.

oracles-v1 is the oracle suite (kb/evaluation/generation-oracles.md): greedy pins ("pin") over the suite's
categories (short factual, long, code, digits and arithmetic, a pattern, JSON punctuation, a single word, the chat
template in its thinking and non-thinking modes, Chinese, multi-turn) and known answers ("known": simple facts and
arithmetic, judged by the words of `answers`). A prompt is raw text, or chat messages rendered by the tokenizer's
chat template (`render`). The sentinel-echo prompt and the turn-seam conversations are texts too; the sentinels
themselves are drawn afresh by each run, so that no recorded output can answer them.
"""
import hashlib
import json

PROMPT_SETS = {
    "v1": (
        "The lighthouse on the northern cape had been dark for eleven years when Mara climbed its spiral stairs "
        "with a lantern, a notebook and a tin of lamp oil. The keeper's chair still faced the sea. She wiped the "
        "salt from the great lens, counted the brass screws that held its frame, and wrote down every one that "
        "was loose, because the harbor board wanted a report before",

        "Sunlight looks white because it mixes every visible wavelength. As it crosses the atmosphere, nitrogen "
        "and oxygen molecules scatter short wavelengths far more strongly than long ones, roughly in proportion "
        "to the inverse fourth power of the wavelength. Blue light is therefore redirected across the whole sky, "
        "while the direct beam at sunset, having crossed much more air, arrives",

        'def moving_average(values, window):\n'
        '    """Return the mean of each run of `window` consecutive values."""\n'
        '    if window <= 0:\n'
        '        raise ValueError("window must be positive")\n'
        '    total = sum(values[:window])\n'
        '    result = [total / window]\n'
        '    for i in range(window, len(values)):\n'
        '        total += values[i] - values[i - window]\n'
        '        result.append(total / window)\n'
        '    return result\n'
        '\n'
        '\n'
        'print(moving_average([3, 5, 7, 9, 11, 13], 3))\n'
        '# prints',

        "A train leaves at 08:15 and travels 240 kilometres at an average speed of 96 kilometres per hour. The "
        "journey takes 240 / 96 = 2.5 hours, so it arrives at 10:45. On the way back the average speed drops to "
        "80 kilometres per hour, so the journey takes 240 / 80 = 3 hours; leaving at 12:30, the train arrives at",

        '{"order_id": 48213, "customer": {"name": "R. Okafor", "city": "Leeds"}, "items": [{"sku": "TEA-017", '
        '"quantity": 2, "unit_price": 4.5}, {"sku": "MUG-003", "quantity": 1, "unit_price": 9.0}], '
        '"currency": "GBP", "item_count": 3, "total":',

        "秋天的早晨，山脚下的小镇总是被一层薄雾笼罩。面包店的老板五点就开始揉面，街角的邮递员骑着自行车把报纸送到每一户"
        "人家。等到太阳升起，雾气慢慢散去，孩子们背着书包走向学校，河边的柳树",

        "Pattern: red, green, blue, yellow; red, green, blue, yellow; red, green, blue, yellow; red, green, blue, "
        "yellow; red, green, blue, yellow; red, green, blue, yellow; red, green, blue, yellow; red, green,",

        "Question: A recipe for 4 people needs 300 grams of flour, 2 eggs and 250 millilitres of milk. How much of "
        "each is needed for 6 people?\nAnswer: Scale every amount by 6 / 4 = 1.5. Flour: 300 × 1.5 = 450 grams. "
        "Eggs: 2 × 1.5 = 3 eggs. Milk:",
    ),
}


def _inventory():
    """A long raw prompt (1,482 tokens with Qwen's tokenizer): a numbered list cycling through twelve words, cut off
    mid-entry, so the continuation is the cycle carried on far from position 0."""
    words = ("amber", "basil", "cedar", "dahlia", "elm", "fennel", "ginger", "hazel", "iris", "juniper", "kale",
             "lilac")
    return "Inventory, in order:\n" + "".join(f"{i}. {words[(i - 1) % 12]}\n" for i in range(1, 241)) + "241."


def _chat(text, thinking=False):
    return {"mode": "chat-thinking" if thinking else "chat", "messages": [{"role": "user", "content": text}]}


PROMPT_SETS["oracles-v1"] = (
    {"id": "fact", "role": "pin", "mode": "raw", "text": "The capital city of Japan is"},
    {"id": "long", "role": "pin", "mode": "raw", "text": _inventory()},
    {"id": "code", "role": "pin", "mode": "raw",
     "text": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"},
    {"id": "digits", "role": "pin", "mode": "raw", "text": "1, 2, 4, 8, 16, 32, 64, 128,"},
    {"id": "alphabet", "role": "pin", "mode": "raw", "text": "a b c d e f g h i j k l m"},
    {"id": "json", "role": "pin", "mode": "raw",
     "text": '{"name": "Ada Lovelace", "born": 1815, "fields": ["mathematics", '},
    {"id": "word", "role": "pin", "mode": "raw", "text": "Hello"},
    {"id": "chat-colors", "role": "pin", **_chat("Name three primary colors.")},
    {"id": "chat-code", "role": "pin", **_chat("Write a Python function that returns the square of a number.")},
    {"id": "chat-arithmetic", "role": "pin", **_chat("What is 12 multiplied by 13?", thinking=True)},
    {"id": "chat-sky", "role": "pin", **_chat("Explain in two sentences why the sky is blue.", thinking=True)},
    {"id": "chat-chinese", "role": "pin", **_chat("用一句话介绍长城。")},
    {"id": "multi-turn", "role": "pin", "mode": "chat",
     "messages": [{"role": "user", "content": "My favourite fruit is the mango."},
                  {"role": "assistant", "content": "Mangoes are a lovely choice: sweet, fragrant and juicy."},
                  {"role": "user", "content": "Which fruit did I say was my favourite?"}]},
    {"id": "capital", "role": "known", "answers": ["Paris"],
     **_chat("What is the capital of France? Answer with one word.")},
    {"id": "product", "role": "known", "answers": ["56"],
     **_chat("What is 7 multiplied by 8? Answer with the number only.")},
    {"id": "week", "role": "known", "answers": ["7", "seven"],
     **_chat("How many days are in a week? Answer with the number only.")},
    {"id": "sky", "role": "known", "answers": ["blue"],
     **_chat("What color is the sky on a clear day? Answer with one word.")},
    {"id": "sum", "role": "known", "answers": ["42"], **_chat("What is 15 plus 27? Answer with the number only.")},
    {"id": "planet", "role": "known", "answers": ["Earth"],
     **_chat("Which planet do humans live on? Answer with one word.")},
    {"id": "water", "role": "known", "answers": ["H2O", "H₂O"],
     **_chat("What is the chemical formula of water? Answer with the formula only.")},
    {"id": "spider", "role": "known", "answers": ["8", "eight"],
     **_chat("How many legs does a spider have? Answer with the number only.")},
    {"id": "opposite", "role": "known", "answers": ["cold"],
     **_chat("What is the opposite of hot? Answer with one word.")},
    {"id": "quotient", "role": "known", "answers": ["25"],
     **_chat("What is 100 divided by 4? Answer with the number only.")},
    {"id": "continent", "role": "known", "answers": ["Africa"],
     **_chat("On which continent is Kenya? Answer with one word.")},
    {"id": "ocean", "role": "known", "answers": ["Pacific"],
     **_chat("What is the largest ocean on Earth? Answer with one word.")},
)

# Sentinel echo: each run draws its sentinels from ALPHABET (GROUPS groups of GROUP_LENGTH, joined by "-").
SENTINEL = {"text": "Repeat exactly, and say nothing else: {sentinel}", "mode": "chat",
            "alphabet": "ABCDEFGHJKLMNPQRSTUVWXYZ23456789", "groups": 3, "group_length": 4}

# Turn seams: a first user turn, answered by the bundle, then a second turn.
TURNS = (("Write a short poem about the sea.", "Now give the poem a title."),
         ("List three everyday uses of copper.", "Which of those uses is the oldest?"))


def revision(name):
    """The dataset revision of a prompt set: its name and the hash of its texts."""
    texts = json.dumps(PROMPT_SETS[name], ensure_ascii=False, sort_keys=True).encode()
    return f"soliton-prompts/{name}@sha256:{hashlib.sha256(texts).hexdigest()[:16]}"


def has_template(tokenizer):
    """Whether the tokenizer renders chat messages: mlx-lm's wrapper says so itself (its own renderer included)."""
    found = getattr(tokenizer, "has_chat_template", None)
    return bool(found) if found is not None else bool(getattr(tokenizer, "chat_template", None))


def render(tokenizer, item):
    """A prompt's token ids: raw text through `tokenizer.encode`; ids as they are ("ids"); chat messages through the
    tokenizer's chat template, with a generation prompt, thinking on for "chat-thinking" and off for "chat". A
    tokenizer without a chat template takes the messages as plain "User:"/"Assistant:" lines."""
    if isinstance(item, str) or item["mode"] == "raw":
        return list(tokenizer.encode(item if isinstance(item, str) else item["text"]))
    if item["mode"] == "ids":
        return [int(t) for t in item["ids"]]
    if not has_template(tokenizer):
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in item["messages"]]
        return list(tokenizer.encode("\n".join(lines) + "\nAssistant:"))
    return list(tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True,
                                              enable_thinking=item["mode"] == "chat-thinking"))


MARK = "SOLITON-TURN-MARK-7F3A"


def turn_suffix(tokenizer, first, second):
    """The token ids that follow the bundle's answer to `first` when the user then says `second`: what the chat
    template renders after an assistant message (its end, the second user turn, a non-thinking generation prompt);
    without a chat template, a plain "User:"/"Assistant:" turn."""
    if not has_template(tokenizer):
        return list(tokenizer.encode(f"\nUser: {second}\nAssistant:"))
    text = tokenizer.apply_chat_template([{"role": "user", "content": first}, {"role": "assistant", "content": MARK},
                                          {"role": "user", "content": second}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    if text.count(MARK) != 1:
        raise ValueError("the chat template does not render an assistant message verbatim")
    return list(tokenizer.encode(text.split(MARK, 1)[1], add_special_tokens=False))
