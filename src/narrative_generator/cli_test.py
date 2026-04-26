"""Tests for the Click CLI interface.

Configuration is read from the input file's ``options`` block, so CLI-flag
override tests (--model, --temperature, etc.) have been removed.
"""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from narrative_generator.cli import main
from narrative_generator.schemas import (
    OutputMeta,
    OutputSchema,
    ValidationReport,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
VALID_INPUT = FIXTURES_DIR / "valid_minimal.json"
INVALID_INPUT = FIXTURES_DIR / "invalid_missing_people.json"


# ── Help ───────────────────────────────────────────────────────────────────


class TestCliHelp:
    def test_help_succeeds(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "INPUT_FILE" in result.output


# ─── validate-only ─────────────────────────────────────────────────────────


class TestValidateOnly:
    def test_valid_file_exits_0(self):
        runner = CliRunner()
        result = runner.invoke(main, [str(VALID_INPUT), "--validate-only"])
        assert result.exit_code == 0

    def test_invalid_file_exits_nonzero(self):
        runner = CliRunner()
        result = runner.invoke(main, [str(INVALID_INPUT), "--validate-only"])
        assert result.exit_code != 0

    def test_missing_file_exits_nonzero(self):
        runner = CliRunner()
        result = runner.invoke(main, ["/nonexistent/input.json", "--validate-only"])
        assert result.exit_code != 0


# ── Mock generator fixture ────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def mock_generator():
    """Mock NarrativeGenerator to avoid real API calls during CLI tests."""

    def _make_mock_output():
        return OutputSchema(
            meta=OutputMeta(
                generated_at=datetime.now(),
                model="mock",
                temperature=0.7,
                seed=None,
                phases=[],
            ),
            artifacts=[],
            validation=ValidationReport(passed=True),
        )

    with patch("narrative_generator.cli.NarrativeGenerator") as mock:
        instance = mock.return_value

        # Mock .generate() to produce an output AND save it to disk
        def _mock_generate(schema):
            output = _make_mock_output()
            output.save(schema.options.output)
            return output

        instance.generate.side_effect = _mock_generate
        yield instance


# ─── Runtime flags (non-config) ────────────────────────────────────────────


class TestRuntimeFlags:
    def test_verbose_flag(self, tmp_path):
        runner = CliRunner()
        with runner.isolated_filesystem(tmp_path):
            # valid_minimal.json has output: "./output.json"
            result = runner.invoke(main, [str(VALID_INPUT), "--verbose"])
            assert result.exit_code == 0, result.output


# ─── Input file errors ────────────────────────────────────────────────────


class TestInputErrors:
    def test_missing_input_file(self):
        runner = CliRunner()
        result = runner.invoke(main, [])
        assert result.exit_code != 0

    def test_input_file_not_found(self):
        runner = CliRunner()
        result = runner.invoke(main, ["/nonexistent/input.json"])
        assert result.exit_code != 0


# ─── Save output ──────────────────────────────────────────────────────────


class TestSaveOutput:
    def test_cli_saves_output(self, tmp_path):
        """Generated output is saved to the path from input file options."""
        # Copy valid_minimal.json to tmp_path with a custom output path
        out = tmp_path / "result.json"
        input_data = json.loads(VALID_INPUT.read_text())
        input_data["options"]["output"] = str(out)
        input_file = tmp_path / "input.json"
        input_file.write_text(json.dumps(input_data))

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file)])
        assert result.exit_code == 0, result.output
        assert out.exists()
        data = json.loads(out.read_text())
        assert "meta" in data
        assert "artifacts" in data
        assert "validation" in data
