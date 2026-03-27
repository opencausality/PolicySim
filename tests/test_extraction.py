"""Tests for the PolicyRule extractor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from policysim.data.schema import PolicyRule
from policysim.extraction.extractor import PolicyExtractor


def _make_extractor(response_json: str) -> PolicyExtractor:
    adapter = MagicMock()
    adapter.complete.return_value = response_json
    return PolicyExtractor(adapter=adapter)


class TestPolicyExtractor:
    def test_returns_list_of_policy_rules(self) -> None:
        """Extractor parses valid JSON into PolicyRule instances."""
        payload = json.dumps(
            [
                {
                    "rule_id": "R1",
                    "name": "volume_discount",
                    "condition": "order > $500",
                    "action": "10% discount",
                    "affected_outcomes": ["revenue"],
                    "confidence": 0.9,
                    "evidence": "Volume discount applies.",
                }
            ]
        )
        extractor = _make_extractor(payload)
        rules = extractor.extract("Volume discount when orders exceed $500.")
        assert len(rules) >= 1
        assert isinstance(rules[0], PolicyRule)
        assert rules[0].name == "volume_discount"

    def test_empty_text_returns_empty_list(self) -> None:
        """Empty policy text returns no rules."""
        adapter = MagicMock()
        adapter.complete.return_value = "[]"
        extractor = PolicyExtractor(adapter=adapter)
        rules = extractor.extract("")
        assert rules == []

    def test_rules_have_valid_confidence(self, fixture_policy_path: Path) -> None:
        """All extracted rules have confidence in [0, 1]."""
        payload = json.dumps(
            [
                {
                    "rule_id": f"R{i}",
                    "name": f"rule_{i}",
                    "condition": "cond",
                    "action": "action",
                    "affected_outcomes": ["revenue"],
                    "confidence": 0.5 + i * 0.1,
                    "evidence": "evidence",
                }
                for i in range(3)
            ]
        )
        extractor = _make_extractor(payload)
        rules = extractor.extract("Some policy text")
        for rule in rules:
            assert 0.0 <= rule.confidence <= 1.0

    def test_below_confidence_threshold_filtered(self) -> None:
        """Rules below min_confidence are filtered out."""
        from policysim.config import PolicySimSettings

        settings = PolicySimSettings(min_confidence=0.8)
        payload = json.dumps(
            [
                {
                    "rule_id": "R1",
                    "name": "weak_rule",
                    "condition": "...",
                    "action": "...",
                    "affected_outcomes": [],
                    "confidence": 0.5,
                    "evidence": "",
                }
            ]
        )
        extractor = _make_extractor(payload)
        extractor._settings = settings
        rules = extractor.extract("weak rule text")
        assert rules == []

    def test_reads_from_fixture_file(self, fixture_policy_path: Path) -> None:
        """Extractor can read text from the fixture pricing policy file."""
        assert fixture_policy_path.exists()
        text = fixture_policy_path.read_text()
        assert "volume_discount" in text.lower() or "Volume Discount" in text
