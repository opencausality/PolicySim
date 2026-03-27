"""CLI tests for PolicySim."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from policysim.cli import app

runner = CliRunner()


class TestVersionFlag:
    def test_version_flag(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "PolicySim" in result.output or "0." in result.output


class TestBuildCommand:
    def test_build_with_fixture(
        self, fixture_policy_path: Path, fixture_outcomes_path: Path, tmp_path: Path
    ) -> None:
        """build command extracts rules from policy and saves model JSON."""
        output = tmp_path / "model.json"

        with patch("policysim.cli.LLMAdapter") as mock_cls:
            adapter = MagicMock()
            adapter.complete.return_value = json.dumps(
                [
                    {
                        "rule_id": "R1",
                        "name": "volume_discount",
                        "condition": "order > $500",
                        "action": "10% discount",
                        "affected_outcomes": ["revenue"],
                        "confidence": 0.9,
                        "evidence": "Volume discount applies above $500.",
                    }
                ]
            )
            mock_cls.return_value = adapter

            result = runner.invoke(
                app,
                [
                    "build",
                    str(fixture_policy_path),
                    "--outcomes", str(fixture_outcomes_path),
                    "--output", str(output),
                ],
            )

        assert result.exit_code == 0
        assert output.exists()

    def test_build_missing_policy_exits_nonzero(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["build", str(tmp_path / "nope.txt")])
        assert result.exit_code != 0


class TestSimulateCommand:
    def test_simulate_with_saved_model(self, tmp_path: Path, sample_policy_model) -> None:
        """simulate command runs against a saved policy model."""
        model_path = tmp_path / "model.json"
        model_path.write_text(sample_policy_model.model_dump_json())

        result = runner.invoke(
            app,
            [
                "simulate",
                "--model", str(model_path),
                "--rule", "volume_discount",
                "--change", "increase discount to 15%",
                "--factor", "1.5",
            ],
        )

        assert result.exit_code == 0
        assert "revenue" in result.output.lower() or "Outcome" in result.output or "Simulation" in result.output

    def test_simulate_missing_model_exits_nonzero(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["simulate", "--model", str(tmp_path / "nope.json"), "--rule", "foo", "--change", "bar"],
        )
        assert result.exit_code != 0
