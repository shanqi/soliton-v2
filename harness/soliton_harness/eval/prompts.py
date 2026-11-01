"""Pinned prompt sets for references. A set never changes once entries exist for it; a new one gets a new name.

v1 holds raw texts (no chat template) across prose, science, code, arithmetic, structured data, Chinese, a
repeated pattern and a worked answer, several ending mid-sentence so that the continuation is constrained.
Chat-mode prompts (thinking and non-thinking) join with the oracle suite in step 1.8.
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


def revision(name):
    """The dataset revision of a prompt set: its name and the hash of its texts."""
    texts = json.dumps(PROMPT_SETS[name], ensure_ascii=False).encode()
    return f"soliton-prompts/{name}@sha256:{hashlib.sha256(texts).hexdigest()[:16]}"
