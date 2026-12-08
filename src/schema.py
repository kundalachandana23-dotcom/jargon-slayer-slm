"""
Label schema for Jargon Slayer SLM (single source of truth).

Every record has EXACTLY these 5 keys:
  item      str | null   canonical lowercase English fabric name
  quantity  int | null   whole number exactly as written (digits only)
  unit      str | null   one of: meter, kg, piece, roll
  color     str | null   canonical lowercase English colour
  intent    str          one of: price_check, place_order, stock_check, order_status

RULES
1. All 5 keys are always present. A field not stated in the message is null.
   Never omit a key. Never guess.
2. Never infer: "500 poly cotton chahiye" -> quantity 500, unit null.
3. Units: m/mtr/mtrs/metre/meter(s) -> meter; kg/kgs/kilo -> kg;
   pc/pcs/piece(s) -> piece; roll(s) -> roll.
4. Quantity is an integer: "500m" -> 500 (not "500m", not 500.0).
5. Item: normalise spelling/typos to the canonical name (coton -> cotton,
   jorjet -> georgette). "poly cotton" is its own item, not "cotton".
6. Colour: normalise Hindi/English (neela/nila -> blue, laal -> red,
   hara -> green, kala -> black, safed -> white, peela -> yellow, gulabi -> pink).
7. Intent (exactly one):
   price_check  : asks for rate/price/bhav/cost, even if a quantity or
                  "chahiye" is also present.
   place_order  : asks to send/book/dispatch/order, with NO price question.
   stock_check  : asks whether something is available / in stock / obtainable.
   order_status : asks about an order already placed (where is it, when,
                  tracking).
8. Deadlines ("kal tak", "asap") are ignored: there is no field for them.
"""

FIELDS = ["item", "quantity", "unit", "color", "intent"]
ITEMS = ["poly cotton", "cotton", "rayon", "georgette", "denim", "linen", "silk", "viscose"]
COLORS = ["blue", "red", "green", "black", "white", "yellow", "pink", "maroon", "grey"]
UNITS = ["meter", "kg", "piece", "roll"]
INTENTS = ["price_check", "place_order", "stock_check", "order_status"]


def validate_record(rec, strict_vocab=False):
    """Return a list of problems. An empty list means the record is valid."""
    if not isinstance(rec, dict):
        return ["output is not a JSON object"]
    problems = []
    for k in FIELDS:
        if k not in rec:
            problems.append(f"missing key: {k}")
    for k in rec:
        if k not in FIELDS:
            problems.append(f"extra key: {k}")

    v = rec.get("item")
    if "item" in rec and v is not None and not isinstance(v, str):
        problems.append("item must be a string or null")
    v = rec.get("quantity")
    if "quantity" in rec and v is not None and (isinstance(v, bool) or not isinstance(v, int)):
        problems.append("quantity must be an integer or null")
    v = rec.get("unit")
    if "unit" in rec and v is not None and v not in UNITS:
        problems.append(f"unit must be one of {UNITS} or null")
    v = rec.get("color")
    if "color" in rec and v is not None and not isinstance(v, str):
        problems.append("color must be a string or null")
    if "intent" in rec and rec["intent"] not in INTENTS:
        problems.append(f"intent must be one of {INTENTS}")

    if strict_vocab:
        if rec.get("item") is not None and rec.get("item") not in ITEMS:
            problems.append(f"item not in vocabulary: {rec.get('item')}")
        if rec.get("color") is not None and rec.get("color") not in COLORS:
            problems.append(f"color not in vocabulary: {rec.get('color')}")
    return problems
