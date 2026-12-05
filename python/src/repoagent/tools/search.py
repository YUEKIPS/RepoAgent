"""Shared LF-only source line splitting helper."""


def source_lines(text: str) -> list[str]:
    """Only LF splits source lines; preserve CRLF and Unicode separators."""
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
