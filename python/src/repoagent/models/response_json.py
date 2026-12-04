"""Bounded JSON representation recovery; never complete or rewrite an answer."""
import json
import re

MAX_RECOVERY_CHARS = 2_000_000
_FENCE = re.compile(r"\s*```(?:json)?\s*\n(.*)\n```\s*", re.DOTALL)
_VALID_ESCAPES = {'"', "\\", "/", "b", "f", "n", "r", "t"}
_HEX_DIGITS = set("0123456789abcdefABCDEF")


def _recover_string_escapes_and_controls(raw: str, error: json.JSONDecodeError) -> tuple[str, str]:
    """Safely escape literal LF/CR/TAB and invalid backslash escapes inside JSON strings only."""
    output: list[str] = []
    inside = False
    fixed_controls = False
    fixed_escapes = False
    idx = 0
    length = len(raw)

    while idx < length:
        char = raw[idx]
        if not inside:
            if char == '"':
                inside = True
            output.append(char)
            idx += 1
            continue

        if char == '"':
            inside = False
            output.append(char)
            idx += 1
            continue

        if char == "\\":
            if idx + 1 >= length:
                raise error
            nxt = raw[idx + 1]
            if nxt in _VALID_ESCAPES:
                output.append("\\")
                output.append(nxt)
                idx += 2
                continue
            if (
                nxt == "u"
                and idx + 5 < length
                and all(ch in _HEX_DIGITS for ch in raw[idx + 2 : idx + 6])
            ):
                output.append(raw[idx : idx + 6])
                idx += 6
                continue
            # Invalid JSON escape inside a string literal (e.g. regex \d, \s, \w, \. or path \p).
            output.append("\\\\")
            fixed_escapes = True
            idx += 1
            continue

        if ord(char) < 32:
            replacement = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char)
            if replacement is None:
                raise error
            output.append(replacement)
            fixed_controls = True
            idx += 1
            continue

        output.append(char)
        idx += 1

    if inside or not (fixed_controls or fixed_escapes):
        raise error
    kind = "json_string_escapes" if fixed_escapes else "json_string_control_characters"
    return "".join(output), kind


def encode_json(value) -> str:
    """Serialize UTF-8 JSON text without insignificant whitespace."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decode_response_json(content, *, recover_controls=False):
    wrapped = _FENCE.fullmatch(content)
    raw = wrapped.group(1) if wrapped else content

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise json.JSONDecodeError("Duplicate object key", raw, 0)
            result[key] = value
        return result

    def reject_constant(_value):
        raise json.JSONDecodeError("Non-finite JSON number", raw, 0)

    def load(value):
        return json.loads(value, object_pairs_hook=unique_pairs, parse_constant=reject_constant)

    try:
        return load(raw), None
    except json.JSONDecodeError as error:
        recoverable_control = (
            error.msg.startswith("Invalid control character")
            and error.pos < len(raw)
            and raw[error.pos] in "\n\r\t"
        )
        recoverable_escape = error.msg.startswith(
            ("Invalid \\escape", "Invalid \\uXXXX escape")
        )
        if (
            not recover_controls
            or len(raw) > MAX_RECOVERY_CHARS
            or not (recoverable_control or recoverable_escape)
        ):
            raise
        recovered, kind = _recover_string_escapes_and_controls(raw, error)
        return load(recovered), kind


def syntax_diagnostic(error):
    """Never include source text, user keys, property names or exception repr."""
    if error.msg.startswith("Invalid control character"):
        kind = "unescaped_string_control"
    elif error.msg == "Duplicate object key":
        kind = "duplicate_object_key"
    elif error.msg == "Non-finite JSON number":
        kind = "nonfinite_number"
    else:
        kind = "invalid_syntax"
    return f"json_syntax:{kind}:line={error.lineno}:column={error.colno}"
