"""Shared helper: extract the first complete JSON object from model output."""


def extract_json_object(raw: str) -> str:
    """Return the first balanced ``{...}`` object in ``raw``, ignoring braces
    inside strings and any trailing prose. Raises ValueError if none/unbalanced."""
    start = raw.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model output: {raw!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        c = raw[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    raise ValueError(f"unbalanced JSON object in model output: {raw!r}")
