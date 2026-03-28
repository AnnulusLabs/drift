from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drift.core import analyze_documents


class ControlledEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self.mapping[text] for text in texts]


class DriftTest(unittest.TestCase):
    def test_minimal_text_change_can_hide_meaning_shift(self) -> None:
        embedder = ControlledEmbedder(
            {
                "The reactor is safe.": [1.0, 0.0],
                "The reactor is unsafe.": [0.0, 1.0],
            }
        )
        report = analyze_documents("The reactor is safe.", "The reactor is unsafe.", embedder=embedder)
        self.assertEqual(report.sections[0].classification, "meaning_shift")

    def test_large_wording_change_can_preserve_meaning(self) -> None:
        embedder = ControlledEmbedder(
            {
                "We need to ship faster.": [1.0, 0.0],
                "Delivery speed must improve.": [1.0, 0.0],
            }
        )
        report = analyze_documents("We need to ship faster.", "Delivery speed must improve.", embedder=embedder)
        self.assertEqual(report.sections[0].classification, "wording_only")

    def test_added_section_is_structural_change(self) -> None:
        embedder = ControlledEmbedder(
            {
                "Alpha": [1.0, 0.0],
                "Alpha\n\nBravo": [1.0, 0.0],
                "<empty>": [0.0, 0.0],
                "Bravo": [0.0, 1.0],
            }
        )
        report = analyze_documents("Alpha", "Alpha\n\nBravo", embedder=embedder)
        self.assertEqual(report.sections[1].classification, "structural_change")


if __name__ == "__main__":
    unittest.main()
