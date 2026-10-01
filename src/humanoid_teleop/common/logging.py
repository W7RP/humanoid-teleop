"""Structured logging on top of the standard library.

Call sites attach machine-readable fields with ``extra=fields(...)``; the
formatter renders them as ``key=value`` pairs (text) or as JSON members.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Literal

_FIELDS_ATTR = "structured_fields"


def fields(**values: Any) -> dict[str, Any]:
    """Build the ``extra`` argument for a structured log call."""
    return {_FIELDS_ATTR: values}


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value)
    return f'"{text}"' if " " in text else text


class KeyValueFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-5s %(name)s: %(message)s", "%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        values: dict[str, Any] = getattr(record, _FIELDS_ATTR, {})
        if values:
            line += " " + " ".join(f"{k}={_format_value(v)}" for k, v in values.items())
        return line


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": record.created,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, _FIELDS_ATTR, {}),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str, fmt: Literal["text", "json"]) -> None:
    """Configure the root logger once, at application start-up."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else KeyValueFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
