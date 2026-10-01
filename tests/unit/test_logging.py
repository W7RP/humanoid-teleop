from __future__ import annotations

import json
import logging

from humanoid_teleop.common.logging import JsonFormatter, KeyValueFormatter, fields


def _record(**values: object) -> logging.LogRecord:
    record = logging.LogRecord("test.logger", logging.INFO, __file__, 1, "robot fell", None, None)
    for key, value in fields(**values).items():
        setattr(record, key, value)
    return record


def test_key_value_formatter_appends_fields() -> None:
    line = KeyValueFormatter().format(_record(sim_time=1.23456, fallen=True, note="two words"))
    assert line.endswith('robot fell sim_time=1.235 fallen=True note="two words"')


def test_key_value_formatter_without_fields() -> None:
    assert KeyValueFormatter().format(_record()).endswith("test.logger: robot fell")


def test_json_formatter_emits_fields_as_members() -> None:
    payload = json.loads(JsonFormatter().format(_record(sim_time=1.5, joints=29)))
    assert payload["message"] == "robot fell"
    assert payload["level"] == "INFO"
    assert payload["sim_time"] == 1.5
    assert payload["joints"] == 29
