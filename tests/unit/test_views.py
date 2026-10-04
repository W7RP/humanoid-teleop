from __future__ import annotations

from humanoid_teleop.common.config import VIEW_MODES
from humanoid_teleop.visualization.ui.views import VIEW_LABELS, layout_for, next_view


def test_each_mode_puts_the_head_camera_in_one_place_at_most() -> None:
    assert not layout_for("third").main_first_person and not layout_for("third").pov_panel
    assert layout_for("first").main_first_person and not layout_for("first").pov_panel
    assert not layout_for("split").main_first_person and layout_for("split").pov_panel


def test_next_view_cycles_through_every_mode() -> None:
    seen = ["third"]
    for _ in VIEW_MODES:
        seen.append(next_view(seen[-1]))  # type: ignore[arg-type]
    assert seen == ["third", "first", "split", "third"]
    assert set(VIEW_LABELS) == set(VIEW_MODES)
