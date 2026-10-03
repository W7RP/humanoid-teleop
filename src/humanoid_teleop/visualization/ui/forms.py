"""A titled form whose rows are created on first use and updated in place."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel


class RowForm(QGroupBox):
    def __init__(self, title: str, prefix: str) -> None:
        super().__init__(title)
        self._prefix = prefix
        self._layout = QFormLayout()
        self.setLayout(self._layout)
        self._labels: dict[str, QLabel] = {}

    def show_rows(self, rows: Sequence[tuple[str, str] | tuple[str, str, str]]) -> None:
        """Rows of (title, text) or (title, text, CSS colour)."""
        for row in rows:
            title, text = row[0], row[1]
            color = row[2] if len(row) > 2 else ""
            label = self._labels.get(title)
            if label is None:
                label = QLabel()
                label.setObjectName(f"{self._prefix}_{title}")
                label.setWordWrap(True)
                self._labels[title] = label
                self._layout.addRow(title, label)
            label.setText(text)
            label.setStyleSheet(f"color: {color};" if color else "")
