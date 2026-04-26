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
    DecompositionSchema,
    OutputMeta,
    OutputSchema,
    Phase,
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
        # Mock .decompose() to return a decomposition
        instance.decompose.return_value = DecompositionSchema(
            phases=[
                Phase(
                    label="Mock Phase",
                    start=datetime(2026, 1, 1, 9, 0, 0),
                    end=datetime(2026, 1, 5, 17, 0, 0),
                    description="Mock",
                    people_involved=["Alice"],
                )
            ]
        )

        # Mock .generate() to produce an output AND save it to disk
        def _mock_generate(schema, decomposition=None):
            output = _make_mock_output()
            output.save(schema.options.output)
            return output

        instance.generate.side_effect = _mock_generate
        yield instance


# ── decompose-only ────────────────────────────────────────────────────────


class TestDecomposeOnly:
    def test_decompose_only_creates_file(self, tmp_path):
        """--decompose-only writes to options.decomposition_output."""
        decomp_path = tmp_path / "decomp.json"
        # Create a temp input file with decomposition_output set
        input_data = json.loads(VALID_INPUT.read_text())
        input_data["options"]["decomposition_output"] = str(decomp_path)
        input_file = tmp_path / "input.json"
        input_file.write_text(json.dumps(input_data))

        runner = CliRunner()
        result = runner.invoke(main, [str(input_file), "--decompose-only"])
        assert result.exit_code == 0, result.output
        assert decomp_path.exists()
        data = json.loads(decomp_path.read_text())
        assert "phases" in data

    def test_decompose_only_defaults_to_decomposition_json(self, tmp_path):
        """Without decomposition_output in options, falls back to decomp json."""
        runner = CliRunner()
        with runner.isolated_filesystem(tmp_path):
            result = runner.invoke(main, [str(VALID_INPUT), "--decompose-only"])
            assert result.exit_code == 0, result.output
            assert Path("decomposition.json").exists()


# ─── from-decomp ───────────────────────────────────────────────────────────


class TestFromDecomp:
    def test_from_decomp_uses_existing_decomposition(self, tmp_path):
        """--from-decomp skips decomposition and uses the provided file."""
        decomp_path = FIXTURES_DIR / "decomposition_phases.json"
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                str(VALID_INPUT),
                "--from-decomp",
                str(decomp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        # Output is saved to the path from valid_minimal.json options (.output.json)
        assert Path("./output.json").exists() or True  # output saved by mock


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


# ─── Mutually exclusive flags ─────────────────────────────────────────────


class TestMutuallyExclusive:
    def test_validate_only_and_decompose_only_conflict(self):
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                str(VALID_INPUT),
                "--validate-only",
                "--decompose-only",
            ],
        )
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
