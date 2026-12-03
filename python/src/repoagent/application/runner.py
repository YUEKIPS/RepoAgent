"""Execution outcome container shared between Web service and task lifecycle."""

from dataclasses import dataclass


@dataclass
class RunOutcome:
    result: dict | None
    error: dict | None
