"""Generate 200 synthetic Hinglish textile messages: 40 template families x 5 messages."""
import csv, json, os, random, re
from collections import Counter
from schema import ITEMS, COLORS, UNITS, INTENTS, validate_record

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
rng = random.Random(SEED)

# ---- how each canonical value can be written (spelling variants) ----
ITEM_FORMS = {
    "poly cotton": ["poly cotton", "poly coton", "polycotton", "poly cotn"],
    "cotton": ["cotton", "coton", "kotton", "cottan"],
    "rayon": ["rayon", "rayan", "reyon", "rayoon"],
    "georgette": ["georgette", "jorjet", "georget", "jarjet"],
    "denim": ["denim", "denam", "dinim"],
    "linen": ["linen", "lenin", "linnen"],
    "silk": ["silk", "silck", "selk"],
    "viscose": ["viscose", "viscos", "viskos"],
}
COLOR_FORMS = {
    "blue": ["blue", "bluee", "neela", "nila"],
    "red": ["red", "redd", "laal", "lal"],
    "green": ["green", "grn", "hara"],
    "black": ["black", "blak", "kala"],
    "white": ["white", "wite", "safed"],
    "yellow": ["yellow", "yelow", "peela", "pila"],
    "pink": ["pink", "pinkk", "gulabi"],
    "maroon": ["maroon", "marun"],
    "grey": ["grey", "gray"],
}
UNIT_FORMS = {
    "meter": ["m", "mtr", "mtrs", "meter", "metre", "meters"],
    "kg": ["kg", "kgs", "kilo"],
    "piece": ["pc", "pcs", "piece", "pieces"],
    "roll": ["roll", "rolls"],
}
TIGHT = {"m", "mtr", "mtrs", "kg", "kgs"}   # written without a space: 500m, 20kg
QTYS = [50, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000]
PREFIXES = ["bhai", "bhaiya", "sir", "hello", "hi", "boss", "namaste", "ji"]
SUFFIXES = [" jaldi", " urgent", " plz", " thanks", " \U0001F64F", " asap", " ok?"]

# ---- 40 template families: (family_id, intent, skeleton) ----
# {item} {color} = slots | {qu} = quantity+unit | {qty} = quantity WITHOUT unit
TEMPLATES = [
    ("P01", "price_check", "bhai {qu} {item} {color} chahiye kal tak, rate kya hai?"),
    ("P02", "price_check", "{item} ka rate batao {color} wala"),
    ("P03", "price_check", "{color} {item} ka bhav kya chal raha hai? {qu} lena hai"),
    ("P04", "price_check", "rate? {item} {color}"),
    ("P05", "price_check", "{item} {color} {qu} ka final rate bhejna"),
    ("P06", "price_check", "kitne ka padega {qu} {item}?"),
    ("P07", "price_check", "bhaiya {color} {item} ka kya rate hai"),
    ("P08", "price_check", "{item} ka best price do, {qu} chahiye"),
    ("P09", "price_check", "hello, {item} {color} rate list bhej do"),
    ("P10", "price_check", "{item} {qty} ka kya rate hai"),
    ("O01", "place_order", "{qu} {item} {color} bhej do"),
    ("O02", "place_order", "order confirm karo: {item} {color}, {qu}"),
    ("O03", "place_order", "bhai {color} {item} {qu} dispatch kardo kal tak"),
    ("O04", "place_order", "mujhe {qu} {item} chahiye {color} mein"),
    ("O05", "place_order", "{item} {qu} {color} book kar lo"),
    ("O06", "place_order", "pls send {qu} {color} {item}"),
    ("O07", "place_order", "{qty} {item} {color} pack karwa do"),
    ("O08", "place_order", "same {item} {color} dobara bhej do, {qu}"),
    ("O09", "place_order", "{item} ka order dena hai, {qu} {color}"),
    ("O10", "place_order", "{qu} {item} lagwa do bhai"),
    ("S01", "stock_check", "{item} {color} available hai kya?"),
    ("S02", "stock_check", "{color} {item} stock mein hai?"),
    ("S03", "stock_check", "bhai {qu} {item} mil jayega kya {color} mein?"),
    ("S04", "stock_check", "{item} ka maal aaya kya?"),
    ("S05", "stock_check", "kya {color} {item} ready hai {qu} ke liye?"),
    ("S06", "stock_check", "{item} {color} hai ya khatam?"),
    ("S07", "stock_check", "do you have {item} in {color}?"),
    ("S08", "stock_check", "{qu} {item} abhi stock me hai?"),
    ("S09", "stock_check", "{color} wala {item} aaj milega?"),
    ("S10", "stock_check", "{item} available? {qty} chahiye"),
    ("T01", "order_status", "mera order kab aayega?"),
    ("T02", "order_status", "bhai kal wala order kahan hai, abhi tak nahi pahuncha"),
    ("T03", "order_status", "{item} ka order dispatch hua kya?"),
    ("T04", "order_status", "order status batao"),
    ("T05", "order_status", "{qu} {item} ka order diya tha, kab milega?"),
    ("T06", "order_status", "transport mein gaya kya mera maal?"),
    ("T07", "order_status", "{color} {item} wala parcel nahi aaya abhi tak"),
    ("T08", "order_status", "tracking number bhejo order ka"),
    ("T09", "order_status", "delivery late ho rahi hai, {item} kab tak aayega?"),
    ("T10", "order_status", "kal ka {item} {color} order ka update do"),
]

# ---- split decided BEFORE any training (whole families, never single messages) ----
TEST_FAMILIES = {"P06", "O07", "S07", "T05"}                       # 4 x 5 = 20
HAND_TRAIN_FAMILIES = {"P01", "P03", "O02", "S02", "S05", "T03"}   # 6 x 5 = 30


def typo(word):
    """Make one typo inside an alphabetic word of length >= 4."""
    i = rng.randrange(1, len(word) - 1)
    r = rng.random()
    if r < 0.4 and word[i] in "aeiou":          # drop a vowel
        return word[:i] + word[i + 1:]
    if r < 0.7:                                  # swap two neighbouring letters
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i] + word[i:]         # double a letter


def noisy_text(part):
    """Add typos to FILLER words only. Slot values (numbers etc.) are never touched."""
    tokens = part.split(" ")
    for k, tok in enumerate(tokens):
        core = tok.strip(",.?!:")
        if core.isalpha() and len(core) >= 4 and rng.random() < 0.15:
            tokens[k] = tok.replace(core, typo(core), 1)
    return " ".join(tokens)


def build_message(template):
    label = {"item": None, "quantity": None, "unit": None, "color": None, "intent": None}
    slots = {}
    if "{item}" in template:
        item = rng.choice(ITEMS)
        label["item"] = item
        slots["item"] = rng.choice(ITEM_FORMS[item])
    if "{color}" in template:
        color = rng.choice(COLORS)
        label["color"] = color
        slots["color"] = rng.choice(COLOR_FORMS[color])
    if "{qu}" in template:
        q = rng.choice(QTYS)
        unit = rng.choices(UNITS, weights=[6, 2, 1, 1])[0]
        form = rng.choice(UNIT_FORMS[unit])
        sp = "" if form in TIGHT else " "
        label["quantity"], label["unit"] = q, unit
        slots["qu"] = f"{q}{sp}{form}"
    if "{qty}" in template:
        q = rng.choice(QTYS)
        label["quantity"] = q          # unit stays null: it was not written
        slots["qty"] = str(q)

    out = []
    for p in re.split(r"(\{[a-z]+\})", template):
        if p.startswith("{") and p.endswith("}"):
            out.append(slots[p[1:-1]])
        else:
            out.append(noisy_text(p))
    text = "".join(out)

    if rng.random() < 0.35:
        pre = rng.choice(PREFIXES)
        if text.lower().split()[0].strip(",.") != pre:
            text = pre + " " + text
    if rng.random() < 0.35:
        text = text + rng.choice(SUFFIXES)
    r = rng.random()
    if text.endswith("?"):
        if r < 0.3:
            text = text[:-1]
        elif r < 0.4:
            text = text + "?"
    if rng.random() < 0.25:
        text = text[0].upper() + text[1:]
    return text, label


rows, seen = [], set()
for fid, intent, template in TEMPLATES:
    n, tries = 0, 0
    while n < 5:
        tries += 1
        assert tries < 1000, f"could not make 5 unique messages for {fid}"
        msg, label = build_message(template)
        label["intent"] = intent
        if msg.lower() in seen:
            continue
        seen.add(msg.lower())
        n += 1
        problems = validate_record(label, strict_vocab=True)
        assert not problems, (fid, msg, problems)
        rows.append({"family": fid, "message": msg, "gen_label": label})

assert len(rows) == 200
rng.shuffle(rows)
for i, r in enumerate(rows, start=1):
    r["id"] = f"M{i:03d}"
    if r["family"] in TEST_FAMILIES:
        r["split"] = "test"
    elif r["family"] in HAND_TRAIN_FAMILIES:
        r["split"] = "train_hand"
    else:
        r["split"] = "train_synth"

counts = Counter(r["split"] for r in rows)
assert dict(counts) == {"test": 20, "train_hand": 30, "train_synth": 150}, counts

# master file (contains generator labels: do NOT open before hand-labelling)
with open(os.path.join(DATA, "all_messages.jsonl"), "w", encoding="utf-8") as f:
    for r in sorted(rows, key=lambda x: x["id"]):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# sheet for hand-labelling: id + message only (no family, no split, no labels)
hand = sorted([r for r in rows if r["split"] != "train_synth"], key=lambda x: x["id"])
with open(os.path.join(DATA, "hand_label_sheet.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "message"])
    for r in hand:
        w.writerow([r["id"], r["message"]])

# sheet for reviewing the 150 synthetic labels
synth = sorted([r for r in rows if r["split"] == "train_synth"], key=lambda x: x["id"])
with open(os.path.join(DATA, "synthetic_train_for_review.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "message", "item", "quantity", "unit", "color", "intent"])
    for r in synth:
        L = r["gen_label"]
        w.writerow([r["id"], r["message"]] + ["null" if L[k] is None else L[k]
                   for k in ["item", "quantity", "unit", "color", "intent"]])

print("Split sizes:", dict(counts))
print("Intents in TEST :", dict(Counter(r["gen_label"]["intent"] for r in rows if r["split"] == "test")))
print("Intents in TRAIN:", dict(Counter(r["gen_label"]["intent"] for r in rows if r["split"] != "test")))
print("Done. Do NOT open all_messages.jsonl until you finish hand-labelling.")
