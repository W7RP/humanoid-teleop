"""View modes of the main window: what goes in the big viewport and below it.

Pure logic, testable without Qt.

    third:  third-person view;  below: operator video (with teleop)
    first:  the robot's head camera;  below: operator video (with teleop)
    split:  third-person view;  below: operator video and the robot's POV
"""

from __future__ import annotations

from dataclasses import dataclass

from humanoid_teleop.common.config import VIEW_MODES, ViewMode

VIEW_LABELS: dict[ViewMode, str] = {
    "third": "3rd person",
    "first": "1st person",
    "split": "Split",
}


@dataclass(frozen=True)
class ViewLayout:
    main_first_person: bool  # the big viewport shows the head camera
    pov_panel: bool  # the head camera also appears small, beside the operator video


def layout_for(mode: ViewMode) -> ViewLayout:
    return ViewLayout(main_first_person=mode == "first", pov_panel=mode == "split")


def next_view(mode: ViewMode) -> ViewMode:
    """The mode after ``mode``, cycling through VIEW_MODES."""
    return VIEW_MODES[(VIEW_MODES.index(mode) + 1) % len(VIEW_MODES)]
