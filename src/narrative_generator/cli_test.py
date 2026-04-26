"""Tests for the Click CLI interface."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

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


def _mock_output(phases=None):
    if phases is None:
        phases = []
    return OutputSchema(
        meta=OutputMeta(
            generated_at=datetime.now(), model="mock", temperature=0.7, seed=None, phases=phases
        ),
        artifacts=[],
        validation=ValidationReport(passed=True),
    )


# ── Help ───────────────────────────────────────────────────────────────────


class TestCliHelp:
    def test_help_succeeds(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Usage:" in result.output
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
                generated_at=datetime.now(), model="mock", temperature=0.7, seed=None, phases=[]
            ),
            artifacts=[],
            validation=ValidationReport(passed=True),
        )

    with patch("narrative_generator.cli.NarrativeGenerator") as mock:
        instance = mock.return_value
        # Mock .decompose() to return a decomposition
        instance.decompose.return_value = DecompositionSchema(
            phases=[Phase(
                label="Mock Phase",
                start=datetime(2026, 1, 1, 9, 0, 0),
                end=datetime(2026, 1, 5, 17, 0, 0),
                description="Mock",
                people_involved=["Alice"],
            )]
        )
        # Mock .generate() to produce an output AND save it to disk
        def _mock_generate(schema, decomposition=None):
            output = _make_mock_output()
            output.save(schema.options.output)
            return output
        instance.generate.side_effect = _mock_generate
        yield instance


# ─── decompose-only ────────────────────────────────────────────────────────


class TestDecomposeOnly:
    def test_decompose_only_creates_file(self, tmp_path):
        out = tmp_path / "decomp.json"
        runner = CliRunner()
        result = runner.invoke(main, [str(VALID_INPUT), "--decompose-only", "-d", str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists()
        data = json.loads(out.read_text())
        assert "phases" in data

    def test_decompose_only_without_decomp_flag_uses_default(self, tmp_path):
        """Without -d, decomposition_output from options is used (or default)."""
        runner = CliRunner()
        result = runner.invoke(main, [str(FIXTURES_DIR / "startup_sprint.json"), "--decompose-only"])
        assert result.exit_code == 0, result.output


# ─── from-decomp ───────────────────────────────────────────────────────────


class TestFromDecomp:
    def test_from_decomp_uses_existing_decomposition(self, tmp_path):
        """--from-decomp skips decomposition and uses the provided file."""
        decomp_path = FIXTURES_DIR / "decomposition_phases.json"
        out = tmp_path / "output.json"
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT),
            "--from-decomp", str(decomp_path),
            "-o", str(out),
            "--skip-validation",
        ])
        assert result.exit_code == 0, result.output
        assert out.exists()


# ─── CLI flags ─────────────────────────────────────────────────────────────


class TestCliFlags:
    def test_output_flag(self, tmp_path):
        out = tmp_path / "custom.json"
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-o", str(out), "--skip-validation",
        ])
        assert result.exit_code == 0, result.output
        assert out.exists()

    def test_model_flag(self):
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "--model", "openai/gpt-4", "--validate-only",
        ])
        assert result.exit_code == 0

    def test_temperature_flag(self):
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-t", "0.5", "--validate-only",
        ])
        assert result.exit_code == 0

    def test_seed_flag(self):
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-s", "42", "--validate-only",
        ])
        assert result.exit_code == 0

    def test_skip_validation_flag(self, tmp_path):
        out = tmp_path / "out.json"
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-o", str(out), "--skip-validation",
        ])
        assert result.exit_code == 0, result.output

    def test_verbose_flag(self, tmp_path):
        out = tmp_path / "out.json"
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-o", str(out), "--skip-validation", "--verbose",
        ])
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
        result = runner.invoke(main, [
            str(VALID_INPUT), "--validate-only", "--decompose-only",
        ])
        assert result.exit_code != 0


# ─── Save output ──────────────────────────────────────────────────────────


class TestSaveOutput:
    def test_cli_saves_output(self, tmp_path):
        """Generated output is saved to the specified path."""
        out = tmp_path / "result.json"
        runner = CliRunner()
        result = runner.invoke(main, [
            str(VALID_INPUT), "-o", str(out), "--skip-validation",
        ])
        assert result.exit_code == 0, result.output
        assert out.exists()
        data = json.loads(out.read_text())
        assert "meta" in data
        assert "artifacts" in data
        assert "validation" in data
