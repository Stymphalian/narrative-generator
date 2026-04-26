"""Tests for JSON fixture and example files."""

import json
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ── All fixture files are valid JSON ────────────────────────────────────────


def _all_json_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json"))


def test_all_fixtures_are_valid_json():
    """Every .json file under fixtures/ must parse as valid JSON."""
    for path in _all_json_files(FIXTURES_DIR):
        try:
            _load_json(path)
        except json.JSONDecodeError as e:
            pytest.fail(f"{path.name}: invalid JSON — {e}")


def test_all_examples_are_valid_json():
    """Every .json file under examples/ must parse as valid JSON."""
    for path in _all_json_files(EXAMPLES_DIR):
        try:
            _load_json(path)
        except json.JSONDecodeError as e:
            pytest.fail(f"{path.name}: invalid JSON — {e}")


# ── Spec example: startup_sprint ────────────────────────────────────────────


def test_startup_sprint_matches_spec():
    """startup_sprint.json must contain the exact structure from the spec."""
    data = _load_json(FIXTURES_DIR / "startup_sprint.json")

    # People
    assert len(data["people"]) == 5
    jordan = data["people"][0]
    assert jordan["name"] == "Jordan Yu"
    assert jordan["title"] == "CEO"
    assert jordan["description"].startswith("Leader of ACME Corp")
    assert "Manager of Crystal Yu" in jordan["relationships"]

    # Timeframe
    assert data["timeframe"]["start"] == "2026-04-02T09:00:00"
    assert data["timeframe"]["end"] == "2026-04-13T17:00:00"

    # Narrative — non-empty
    assert isinstance(data["narrative"], str)
    assert len(data["narrative"]) > 50

    # Decomposition
    assert data["decomposition"] is None

    # Artifacts
    assert len(data["artifacts"]) == 3

    ticket = data["artifacts"][0]
    assert ticket["name"] == "Ticket"
    assert set(ticket["fields"].keys()) == {"title", "assignee", "creator", "comments"}
    assert ticket["fields"]["title"] == "str"
    assert ticket["fields"]["comments"] == "list[str]"
    assert ticket["constraints"]["assignee"] == "must_be_person"
    assert ticket["generation_hints"]["count"] == "len_people * 3"
    assert ticket["generation_hints"]["ordering"] == "interleaved"

    goal = data["artifacts"][1]
    assert goal["name"] == "Goal"
    assert goal["constraints"]["due_date"] == "within_timeframe"

    meeting = data["artifacts"][2]
    assert meeting["name"] == "Meeting"
    assert meeting["constraints"]["participants"] == "must_be_person_list"

    # Options
    opts = data["options"]
    assert opts["temperature"] == 0.0
    assert opts["seed"] == 42
    assert opts["model"] == "openai/deepseek-v4-flash"
    assert opts["output"] == "./startup_output.json"
    assert opts["decomposition_output"] == "./startup_decomposition.json"
    assert opts["skip_validation"] is False


# ── Spec example: fantasy_quest ─────────────────────────────────────────────


def test_fantasy_quest_matches_spec():
    """fantasy_quest.json must contain the exact structure from the spec."""
    data = _load_json(FIXTURES_DIR / "fantasy_quest.json")

    # People
    assert len(data["people"]) == 2
    jasper = data["people"][0]
    assert jasper["name"] == "Jasper Hunts"
    assert jasper["title"] == "Warrior"
    assert "Childhood friend of Yuki Nagano" in jasper["relationships"]

    # Timeframe
    assert data["timeframe"]["start"] == "1000-06-01T06:00:00"
    assert data["timeframe"]["end"] == "1000-06-07T22:00:00"

    # Narrative — non-empty
    assert isinstance(data["narrative"], str)
    assert len(data["narrative"]) > 20

    # Artifacts
    assert len(data["artifacts"]) == 2

    quest = data["artifacts"][0]
    assert quest["name"] == "Quest"
    assert quest["fields"]["assigned_to"] == "list[str]"
    assert quest["constraints"]["assigned_to"] == "must_be_person_list"
    assert quest["generation_hints"]["count"] == "3"
    assert quest["generation_hints"]["ordering"] == "sequential"

    event = data["artifacts"][1]
    assert event["name"] == "Event"
    assert event["generation_hints"]["count"] == "6"
    assert event["generation_hints"]["ordering"] == "interleaved"


# ── Valid fixture structure checks ──────────────────────────────────────────


def test_valid_minimal_has_required_keys():
    """valid_minimal.json has all required top-level keys."""
    data = _load_json(FIXTURES_DIR / "valid_minimal.json")
    assert "people" in data
    assert "timeframe" in data
    assert "narrative" in data
    assert "artifacts" in data
    assert "options" in data
    assert len(data["people"]) == 1
    assert len(data["artifacts"]) == 1


def test_valid_no_decomp_has_decomposition_null():
    """valid_no_decomp.json has decomposition: null and no options key."""
    data = _load_json(FIXTURES_DIR / "valid_no_decomp.json")
    assert data.get("decomposition") is None
    assert "options" not in data


def test_valid_with_decomp_has_inline_decomposition():
    """valid_with_decomp.json has a non-null decomposition with phases."""
    data = _load_json(FIXTURES_DIR / "valid_with_decomp.json")
    decomp = data.get("decomposition")
    assert decomp is not None
    assert "phases" in decomp
    assert len(decomp["phases"]) == 2
    assert decomp["phases"][0]["label"] == "Week 1 — API Overview"
    assert "Carol" in decomp["phases"][0]["people_involved"]


def test_valid_all_field_types_all_tokens_present():
    """valid_all_field_types.json covers every type token from spec §1a."""
    data = _load_json(FIXTURES_DIR / "valid_all_field_types.json")
    fields = data["artifacts"][0]["fields"]
    expected_tokens = {
        "str",
        "int",
        "float",
        "bool",
        "datetime",
        "list[str]",
        "list[int]",
    }
    for token in expected_tokens:
        assert token in fields.values(), f"Missing type token: {token}"
    # Nested object and list of nested objects
    assert "metadata" in fields
    assert "comments" in fields
    assert fields["comments"].startswith("list[{") or fields["comments"].startswith(
        "list["
    )


def test_valid_no_constraints_empty_constraints():
    """valid_no_constraints.json has artifact with empty constraints dict."""
    data = _load_json(FIXTURES_DIR / "valid_no_constraints.json")
    for art in data["artifacts"]:
        assert art["constraints"] == {}


def test_valid_no_options_omits_options_key():
    """valid_no_options.json omits the options key entirely."""
    data = _load_json(FIXTURES_DIR / "valid_no_options.json")
    assert "options" not in data


# ── Invalid fixture structure checks ────────────────────────────────────────


def test_invalid_missing_people():
    """invalid_missing_people.json has no 'people' key."""
    data = _load_json(FIXTURES_DIR / "invalid_missing_people.json")
    assert "people" not in data


def test_invalid_missing_narrative():
    """invalid_missing_narrative.json has no 'narrative' key."""
    data = _load_json(FIXTURES_DIR / "invalid_missing_narrative.json")
    assert "narrative" not in data


def test_invalid_bad_type_people_is_string():
    """invalid_bad_type.json has 'people' as a string, not a list."""
    data = _load_json(FIXTURES_DIR / "invalid_bad_type.json")
    assert isinstance(data["people"], str)


def test_invalid_constraint_name_unknown():
    """invalid_constraint_name.json references a constraint that doesn't exist."""
    data = _load_json(FIXTURES_DIR / "invalid_constraint_name.json")
    assert data["artifacts"][0]["constraints"]["assignee"] == "must_be_unicorn"


# ── Decomposition schema fixture ─────────────────────────────────────────────


def test_decomposition_phases_structure():
    """decomposition_phases.json is a valid standalone decomposition."""
    data = _load_json(FIXTURES_DIR / "decomposition_phases.json")
    assert "phases" in data
    assert len(data["phases"]) >= 1
    for phase in data["phases"]:
        assert "label" in phase
        assert "start" in phase
        assert "end" in phase
        assert "description" in phase
        assert "people_involved" in phase
        assert isinstance(phase["people_involved"], list)


# ── Example files match fixture files ────────────────────────────────────────


def test_example_startup_sprint_matches_fixture():
    """examples/startup_sprint.json is identical to the fixture."""
    fixture = _load_json(FIXTURES_DIR / "startup_sprint.json")
    example = _load_json(EXAMPLES_DIR / "startup_sprint.json")
    assert fixture == example


def test_example_fantasy_quest_matches_fixture():
    """examples/fantasy_quest.json is identical to the fixture."""
    fixture = _load_json(FIXTURES_DIR / "fantasy_quest.json")
    example = _load_json(EXAMPLES_DIR / "fantasy_quest.json")
    assert fixture == example
