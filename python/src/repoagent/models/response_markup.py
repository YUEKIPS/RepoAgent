"""Parse freeform Markdown answers wrapped in lightweight evidence section tags."""

from __future__ import annotations

import re

from repoagent.execution.contracts import ParagraphAnswer

_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|xml|html|text)?\s*\n(.*)\n```\s*$", re.DOTALL)
_FENCE_LINE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_SECTION_OPEN_PREFIX_RE = re.compile(r"^<section\s+([^<>]+?)\s*(/?)>(.*)$")
_SECTION_CLOSE_SUFFIX_RE = re.compile(r"^(.*?)</section>\s*$")
_LIMITATIONS_SELF_CLOSE_RE = re.compile(r"^<limitations\s*/\s*>$", re.IGNORECASE)
_LIMITATIONS_INLINE_RE = re.compile(r"^<limitations>(.*)</limitations>$", re.IGNORECASE)
_LIMITATIONS_OPEN_RE = re.compile(r"^<limitations>(.*)$", re.IGNORECASE)
_LIMITATIONS_CLOSE_SUFFIX_RE = re.compile(r"^(.*?)</limitations>\s*$", re.IGNORECASE)
_INSUFFICIENT_SELF_CLOSE_RE = re.compile(r"^<insufficient_evidence\s*/\s*>$", re.IGNORECASE)
_INSUFFICIENT_INLINE_RE = re.compile(
    r"^<insufficient_evidence>(.*)</insufficient_evidence>$", re.IGNORECASE
)
_INSUFFICIENT_OPEN_RE = re.compile(r"^<insufficient_evidence>(.*)$", re.IGNORECASE)
_INSUFFICIENT_CLOSE_SUFFIX_RE = re.compile(
    r"^(.*?)</insufficient_evidence>\s*$", re.IGNORECASE
)
_HR_LINE_RE = re.compile(r"^(?:---+|\*\*\*+|___+)$")
_SUMMARY_HEADING_RE = re.compile(r"^#{1,3}\s+summary\b", re.IGNORECASE)
_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]\s+|\d+\.\s+)")
_ANY_TAG_RE = re.compile(r"^</?([A-Za-z_][A-Za-z0-9_-]*)\b")


class MarkupSyntaxError(ValueError):
    """Structured diagnostic for malformed <section> answer markup."""

    def __init__(self, diagnostic: str):
        self.diagnostic = diagnostic
        super().__init__(diagnostic)


def _classify_outside_line(stripped: str) -> str:
    tag = _ANY_TAG_RE.match(stripped)
    if tag:
        return f"tag:{tag.group(1).lower()}"
    if stripped.startswith("#"):
        return "heading"
    if stripped.startswith("```") or stripped.startswith("~~~"):
        return "fence"
    return "text"


def _parse_attrs(raw_attrs: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    pos = 0
    text = raw_attrs.strip()
    while pos < len(text):
        match = _ATTR_RE.match(text, pos)
        if not match:
            raise MarkupSyntaxError("markup_syntax:invalid_section_attributes")
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else match.group(3)
        if key in attrs:
            raise MarkupSyntaxError(f"markup_syntax:duplicate_attribute:{key}")
        attrs[key] = val.strip()
        pos = match.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return attrs


def _split_evidence_ids(raw: str) -> list[str]:
    if not raw.strip():
        return []
    return [token.strip() for token in re.split(r"[\s,;]+", raw.strip()) if token.strip()]


def _parse_limitations(lines: list[str]) -> list[str]:
    items: list[str] = []
    for line in lines:
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned = _BULLET_PREFIX_RE.sub("", cleaned).strip()
        if cleaned and cleaned.lower() not in {"none", "none.", "n/a", "nil"}:
            items.append(cleaned)
    return items


def _unwrap_outer_fence(content: str) -> str:
    match = _OUTER_FENCE_RE.fullmatch(content)
    if not match:
        return content
    inner = match.group(1)
    if "<section" in inner or "<insufficient_evidence" in inner:
        return inner
    return content


def looks_like_markup(content: str) -> bool:
    """Return True if the response appears to use the <section> markup protocol."""
    text = _unwrap_outer_fence(content).lstrip()
    return (
        text.startswith("<section")
        or text.startswith("<insufficient_evidence")
        or text.startswith("<limitations")
    )


def decode_response_markup(content: str) -> tuple[ParagraphAnswer, str | None]:
    """Decode <section> Markdown markup into a validated ParagraphAnswer.

    Tracks fenced code blocks so literal `<section>` tags inside code examples are
    never misread as protocol delimiters. Supports single-line, self-closing, and
    end-of-line closing tags while strictly rejecting prose leaked outside tags.
    """
    unwrapped = _unwrap_outer_fence(content)
    recovery = "markup_outer_fence" if unwrapped != content else None
    if "<section" not in unwrapped and "<insufficient_evidence" not in unwrapped:
        raise MarkupSyntaxError("markup_syntax:missing_section_tags")
    lines = unwrapped.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    paragraphs: list[dict] = []
    limitations: list[str] = []
    insufficient_blocks: list[list[str]] = []

    mode: str | None = None  # None | "section" | "limitations" | "insufficient"
    current_section: dict | None = None
    buffer: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()

        if mode == "section":
            fmatch = _FENCE_LINE_RE.match(line)
            if fmatch:
                marker, rest = fmatch.group(1), fmatch.group(2)
                if fence_char is None:
                    if not (marker[0] == "`" and "`" in rest):
                        fence_char, fence_len = marker[0], len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len and not rest.strip():
                    fence_char, fence_len = None, 0
                buffer.append(line)
                continue

            if fence_char is None:
                close_match = _SECTION_CLOSE_SUFFIX_RE.match(line)
                if close_match:
                    prefix_text = close_match.group(1)
                    if prefix_text.strip():
                        buffer.append(prefix_text)
                    body = "\n".join(buffer).strip()
                    paragraphs.append(
                        {
                            "paragraph_id": current_section["paragraph_id"],
                            "markdown": body if body else None,
                            "evidence_ids": current_section["evidence_ids"],
                        }
                    )
                    mode = None
                    current_section = None
                    buffer = []
                    continue

                if _SECTION_OPEN_PREFIX_RE.match(stripped):
                    raise MarkupSyntaxError(f"markup_syntax:nested_section:line={lineno}")

            buffer.append(line)
            continue

        if mode == "limitations":
            close_match = _LIMITATIONS_CLOSE_SUFFIX_RE.match(line)
            if close_match:
                if close_match.group(1).strip():
                    buffer.append(close_match.group(1))
                limitations.extend(_parse_limitations(buffer))
                mode = None
                buffer = []
                continue
            buffer.append(line)
            continue

        if mode == "insufficient":
            close_match = _INSUFFICIENT_CLOSE_SUFFIX_RE.match(line)
            if close_match:
                if close_match.group(1).strip():
                    buffer.append(close_match.group(1))
                insufficient_blocks.append(buffer)
                mode = None
                buffer = []
                continue
            buffer.append(line)
            continue

        # Top-level (outside any tag)
        if not stripped or _HR_LINE_RE.fullmatch(stripped):
            continue

        open_match = _SECTION_OPEN_PREFIX_RE.match(stripped)
        if open_match:
            attrs = _parse_attrs(open_match.group(1))
            pid = attrs.get("id") or attrs.get("paragraph_id")
            if not pid:
                raise MarkupSyntaxError(f"markup_syntax:missing_section_id:line={lineno}")
            unknown = set(attrs) - {"id", "paragraph_id", "evidence", "evidence_ids"}
            if unknown:
                raise MarkupSyntaxError(
                    f"markup_syntax:unknown_section_attr:{sorted(unknown)[0]}:line={lineno}"
                )
            ev_raw = attrs.get("evidence", attrs.get("evidence_ids", ""))
            ev_ids = _split_evidence_ids(ev_raw)
            self_closing = open_match.group(2) == "/"
            tail = open_match.group(3)
            if self_closing:
                if tail.strip():
                    raise MarkupSyntaxError(
                        f"markup_syntax:content_outside_sections:line={lineno}:{_classify_outside_line(tail.strip())}"
                    )
                paragraphs.append(
                    {
                        "paragraph_id": pid,
                        "markdown": None,
                        "evidence_ids": ev_ids,
                    }
                )
            else:
                close_inline = _SECTION_CLOSE_SUFFIX_RE.match(tail)
                if close_inline:
                    inline_body = close_inline.group(1).strip()
                    paragraphs.append(
                        {
                            "paragraph_id": pid,
                            "markdown": inline_body if inline_body else None,
                            "evidence_ids": ev_ids,
                        }
                    )
                else:
                    mode = "section"
                    current_section = {"paragraph_id": pid, "evidence_ids": ev_ids}
                    buffer = [tail] if tail.strip() else []
                    fence_char, fence_len = None, 0
            continue

        if _LIMITATIONS_SELF_CLOSE_RE.fullmatch(stripped):
            continue

        lim_inline = _LIMITATIONS_INLINE_RE.fullmatch(stripped)
        if lim_inline:
            limitations.extend(_parse_limitations([lim_inline.group(1)]))
            continue

        lim_open = _LIMITATIONS_OPEN_RE.match(stripped)
        if lim_open:
            mode = "limitations"
            tail = lim_open.group(1)
            buffer = [tail] if tail.strip() else []
            continue

        if _INSUFFICIENT_SELF_CLOSE_RE.fullmatch(stripped):
            insufficient_blocks.append([])
            continue

        ins_inline = _INSUFFICIENT_INLINE_RE.fullmatch(stripped)
        if ins_inline:
            insufficient_blocks.append([ins_inline.group(1)])
            continue

        ins_open = _INSUFFICIENT_OPEN_RE.match(stripped)
        if ins_open:
            mode = "insufficient"
            tail = ins_open.group(1)
            buffer = [tail] if tail.strip() else []
            continue

        if (
            _SECTION_CLOSE_SUFFIX_RE.fullmatch(stripped)
            or _LIMITATIONS_CLOSE_SUFFIX_RE.fullmatch(stripped)
            or _INSUFFICIENT_CLOSE_SUFFIX_RE.fullmatch(stripped)
        ):
            raise MarkupSyntaxError(f"markup_syntax:unexpected_closing_tag:line={lineno}")

        if (
            paragraphs
            and _SUMMARY_HEADING_RE.match(stripped)
            and not any("<section" in rem for rem in lines[lineno:])
        ):
            # Models occasionally emit the closing ## Summary right after the last </section>.
            # Capture it cleanly as the next section (stopping before any trailing <limitations>)
            # so GraphAnswerTurn._inherit_summary_evidence can attach verified prior evidence.
            summary_lines = [line]
            next_idx = lineno
            while next_idx < len(lines):
                rem_stripped = lines[next_idx].strip()
                if (
                    _LIMITATIONS_SELF_CLOSE_RE.fullmatch(rem_stripped)
                    or _LIMITATIONS_INLINE_RE.fullmatch(rem_stripped)
                    or _LIMITATIONS_OPEN_RE.match(rem_stripped)
                ):
                    break
                summary_lines.append(lines[next_idx])
                next_idx += 1
            next_id_num = max(
                (
                    int(p["paragraph_id"][1:])
                    for p in paragraphs
                    if p["paragraph_id"].startswith("P") and p["paragraph_id"][1:].isdigit()
                ),
                default=len(paragraphs),
            ) + 1
            paragraphs.append(
                {
                    "paragraph_id": f"P{next_id_num}",
                    "markdown": "\n".join(summary_lines).strip(),
                    "evidence_ids": [],
                }
            )
            recovery = "markup_trailing_summary"
            # Consume any trailing <limitations> block after the captured summary.
            rem_lines = lines[next_idx:]
            lim_mode = False
            lim_buf: list[str] = []
            for rem_line in rem_lines:
                rs = rem_line.strip()
                if lim_mode:
                    cm = _LIMITATIONS_CLOSE_SUFFIX_RE.match(rem_line)
                    if cm:
                        if cm.group(1).strip():
                            lim_buf.append(cm.group(1))
                        limitations.extend(_parse_limitations(lim_buf))
                        lim_mode = False
                        lim_buf = []
                    else:
                        lim_buf.append(rem_line)
                elif not rs or _HR_LINE_RE.fullmatch(rs) or _LIMITATIONS_SELF_CLOSE_RE.fullmatch(rs):
                    continue
                elif _LIMITATIONS_INLINE_RE.fullmatch(rs):
                    limitations.extend(_parse_limitations([_LIMITATIONS_INLINE_RE.fullmatch(rs).group(1)]))
                elif _LIMITATIONS_OPEN_RE.match(rs):
                    lim_mode = True
                    tail = _LIMITATIONS_OPEN_RE.match(rs).group(1)
                    lim_buf = [tail] if tail.strip() else []
                else:
                    raise MarkupSyntaxError(
                        f"markup_syntax:content_outside_sections:line={lineno}:{_classify_outside_line(rs)}"
                    )
            if lim_mode:
                raise MarkupSyntaxError("markup_syntax:unclosed_tag:limitations")
            break

        raise MarkupSyntaxError(
            f"markup_syntax:content_outside_sections:line={lineno}:{_classify_outside_line(stripped)}"
        )

    if mode is not None:
        raise MarkupSyntaxError(f"markup_syntax:unclosed_tag:{mode}")

    if insufficient_blocks:
        if paragraphs:
            raise MarkupSyntaxError("markup_syntax:mixed_sections_and_insufficient")
        for block in insufficient_blocks:
            limitations.extend(_parse_limitations(block))
        payload = {
            "answer_status": "insufficient_evidence",
            "paragraphs": [],
            "limitations": limitations,
        }
        return ParagraphAnswer.model_validate(payload), recovery

    if not paragraphs:
        raise MarkupSyntaxError("markup_syntax:missing_section_tags")

    payload = {
        "answer_status": "answered",
        "paragraphs": paragraphs,
        "limitations": limitations,
    }
    return ParagraphAnswer.model_validate(payload), recovery
