# Implementation Plan — Narrative Artifact Generator

**Living document** — mark each task `[x]` as it's completed. Update this file after every phase commit.
**Method**: TDD, implemented iteratively at the function/class/module level. One commit per phase.
Tests are co-located with source: `foo.py` ↔ `foo_test.py`.
⚠️ **After each phase is completed and before committing**, pause and ask for verification. Do not continue to the next phase until confirmed.
### Iterative Implementation Procedure
Each task (phase) must follow this step-by-step loop:
1. **Design interfaces** — Define all function signatures, class interfaces, data structures, and type annotations required for the module. Document them in the module docstring or as stub definitions.
2. **Write all test cases** — Write every test for the current module/class/function before writing any implementation code.
3. **Run tests → 🔴 RED** — Execute the test suite and confirm all new tests fail (module not found, missing functions, assertion errors, etc.).
4. **Implement iteratively** — Implement functionality one function/class at a time:
   - Pick the next function or class to implement
   - Write the minimal implementation needed
   - Run the tests targeting that specific function → watch 🔴 RED turn 🟢 GREEN
   - If multiple tests were enabled by the implementation, verify they all pass
   - Move to the next function/class
5. **Full module pass** — Once all individual functions/classes are implemented, run the full test suite for the module and confirm 🟢 ALL GREEN.
6. **Full project pass** — Run the entire test suite to ensure no regressions in previously completed phases.
7. **Commit** — Commit with a descriptive message. Update this plan file.
8. **Pause** — Wait for confirmation before starting the next phase.

---

## Dependencies

```
Phase 1 (scaffold)
  ↓
Phase 2 (fixtures)
  ↓
Phase 3 (schemas) ──────────────────────┐
  ↓                                    │
Phase 4 (constraints)  ← needs 3       │
  ↓                                    │
Phase 5 (post-process) ← needs 3,4     │
  ↓                                    │
Phase 6 (signatures)   ← needs 3       │
  ↓                                    │
Phase 7 (orchestrator) ← needs 5,6     │
  ↓                                    │
Phase 8 (generator)    ← needs 7       │
  ↓                                    │
Phase 9 (CLI)          ← needs 8       │
  ↓                                    │
Phase 10 (integration) ← needs 9       │
  ↓                                    │
Phase 11 (docs)
```

---

## Phase 1 — Project Scaffolding

**Goal**: directory structure, dependencies, empty init files.

- [x] Update `pyproject.toml` — add `pydantic>=2.0`, `click>=8.0` to dependencies; `pytest>=8.0` to dev deps; `[project.scripts] narrative-gen = "narrative_generator.cli:main"`; `[tool.pytest.ini_options] testpaths = ["src"]`
- [x] Create `src/narrative_generator/__init__.py` (empty)
- [x] Create `src/narrative_generator/conftest.py` (empty)
- [x] Create `src/narrative_generator/fixtures/` directory
- [x] Create `examples/` directory
- [x] Create `docs/` directory
- [x] Run `pip install -e ".[dev]"` — succeeds
- [x] Run `python -c "import narrative_generator"` — no error

**Commit**: `chore: scaffold project structure, update dependencies`

---

## Phase 2 — JSON Fixtures & Examples

**Goal**: all test fixture JSON files, exactly matching spec examples plus edge cases.

### Fixtures to create (`src/narrative_generator/fixtures/`)

- [x] `startup_sprint.json` — exact copy of spec §7a
- [x] `fantasy_quest.json` — exact copy of spec §7b
- [x] `valid_minimal.json` — 1 person, 1 artifact, 1-paragraph narrative, no decomposition
- [x] `valid_no_decomp.json` — valid input, `decomposition: null`
- [x] `valid_with_decomp.json` — valid input with inline decomposition JSON
- [x] `valid_all_field_types.json` — artifact using every type token from spec §1a
- [x] `valid_no_constraints.json` — artifact with `constraints: {}`
- [x] `valid_no_options.json` — `options` key entirely omitted
- [x] `invalid_missing_people.json` — no `people` key
- [x] `invalid_missing_narrative.json` — no `narrative` key
- [x] `invalid_bad_type.json` — `people` is a string, not array
- [x] `invalid_constraint_name.json` — artifact references unknown constraint
- [x] `decomposition_phases.json` — standalone decomposition (for round-trip tests)

### Examples to create (`examples/`)

- [x] `startup_sprint.json` — same as fixture
- [x] `fantasy_quest.json` — same as fixture

### Test (🔴 write first, then ✅)

- [x] `fixtures_test.py` — `test_all_fixtures_are_valid_json()`, `test_startup_sprint_matches_spec()`, `test_fantasy_quest_matches_spec()`

**Commit**: `test: add JSON test fixtures and examples`

---

## Phase 3 — Pydantic Schemas

**Goal**: all Pydantic models for input validation, output serialisation, decomposition.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/schemas.py` | Create — all models below |
| `src/narrative_generator/schemas_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export all public schema classes |

### Models to implement

- `Person` — name, title, description, relationships: list[str]
- `Timeframe` — start: datetime, end: datetime, validator: start < end
- `GenerationHints` — count: str (default `"len_people"`), ordering: Literal["sequential","interleaved","random"] (default `"interleaved"`)
- `ArtifactDefinition` — name: str (PascalCase), fields: dict[str,str], constraints: dict (default `{}`), generation_hints: GenerationHints (default factory)
- `Options` — temperature: float (0–1, default 0.7), seed: int|None (default None), model: str (default `"openai/deepseek-v4-flash"`), output: Path (default `"./output.json"`), decomposition_output: Path|None (default None), skip_validation: bool (default False)
- `InputSchema` — people: list[Person] (min 1), timeframe: Timeframe, narrative: str (min 1), decomposition: dict|None (default None), artifacts: list[ArtifactDefinition] (min 1), options: Options (default factory)
- `Phase` — label, start, end: datetime, description, people_involved: list[str]
- `DecompositionSchema` — phases: list[Phase] (min 1)
- `ConstraintViolation` — artifact_id, field, constraint, value: Any, severity: str
- `ArtifactInstance` — type, id: UUID, created_at: datetime, fields: dict, references: list[str] (default `[]`)
- `ValidationReport` — passed: bool, constraint_violations: list[ConstraintViolation], coherence_changes: list[str], warnings: list[str]
- `OutputMeta` — generated_at: datetime, model, temperature, seed: int|None, phases: list[Phase]
- `OutputSchema` — meta: OutputMeta, artifacts: list[ArtifactInstance], validation: ValidationReport

### Tests (🔴 write first, then ✅)

- [x] `test_valid_input_from_fixture` — `InputSchema.model_validate(startup_sprint)` passes
- [x] `test_missing_people_raises` — ValidationError
- [x] `test_missing_narrative_raises` — ValidationError
- [x] `test_empty_people_raises` — `people: []`
- [x] `test_empty_artifacts_raises` — `artifacts: []`
- [x] `test_timeframe_end_before_start_raises`
- [x] `test_temperature_out_of_range_raises` — 2.0, -0.5
- [x] `test_invalid_ordering_hint_raises`
- [x] `test_defaults_are_populated` — omit options/constraints/hints → defaults
- [x] `test_decomposition_schema_valid` — load `decomposition_phases.json`
- [x] `test_decomposition_schema_empty_phases_raises`
- [x] `test_output_schema_valid`
- [x] `test_field_type_tokens_accepted` — all tokens from spec §1a
- [x] `test_all_valid_fixtures_validate` — parametrized over `fixtures/valid_*.json`

**Commit**: `feat: implement Pydantic schemas for input, output, decomposition`

---

## Phase 4 — Named Constraint Checkers

**Goal**: constraint registry + 6 built-in checkers from spec §1b.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/constraints.py` | Create |
| `src/narrative_generator/constraints_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export `ConstraintContext`, `check_constraint`, `register_constraint`, `CONSTRAINT_CHECKERS` |

### Implementation

- `ConstraintContext` — dataclass: `people_names: set[str]`, `t_start: datetime`, `t_end: datetime`
- `CONSTRAINT_CHECKERS: dict[str, Callable]` — registry
- Built-ins: `must_be_person`, `must_be_person_list`, `must_be_person_or_null`, `within_timeframe`, `non_empty`, `uuid`
- `check_constraint(name, value, ctx) → bool`
- `register_constraint(name, fn) → None`

### Tests (🔴 write first, then ✅)

- [x] `test_must_be_person_passes`
- [x] `test_must_be_person_fails`
- [x] `test_must_be_person_list_all_pass`
- [x] `test_must_be_person_list_one_fails`
- [x] `test_must_be_person_list_empty_passes`
- [x] `test_must_be_person_or_null_with_null`
- [x] `test_must_be_person_or_null_with_valid_person`
- [x] `test_must_be_person_or_null_with_invalid_person`
- [x] `test_within_timeframe_in_range`
- [x] `test_within_timeframe_before_start`
- [x] `test_within_timeframe_after_end`
- [x] `test_within_timeframe_exact_boundaries`
- [x] `test_non_empty_string`
- [x] `test_non_empty_empty_string_fails`
- [x] `test_non_empty_none_fails`
- [x] `test_non_empty_empty_list_fails`
- [x] `test_uuid_valid`
- [x] `test_uuid_invalid`
- [x] `test_constraint_context_creation`
- [x] `test_register_custom_constraint`
- [x] `test_unknown_constraint_name_raises`

**Commit**: `feat: implement named constraint checkers`

---

## Phase 5 — Post-Processing Module

**Goal**: UUID assignment, cross-reference resolution, constraint validation runner.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/post_process.py` | Create |
| `src/narrative_generator/post_process_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export `PostProcessor` |

### Implementation

- `PostProcessor.__init__(input_schema: InputSchema)`
- `.assign_uuids(artifacts: list[dict]) → list[dict]` — add `id` with uuid4
- `.resolve_references(artifacts: list[dict]) → list[dict]` — named mentions → UUIDs (case-insensitive substring match on titles/names; unmatched → warning)
- `.validate_constraints(artifacts: list[dict]) → list[ConstraintViolation]` — for each artifact field with a constraint, run checker; collect violations
- `.process(artifacts: list[dict], phase: Phase) → tuple[list[ArtifactInstance], list[ConstraintViolation]]` — full pipeline: assign UUIDs, set created_at from phase, resolve references, validate constraints

### Tests (🔴 write first, then ✅)

- [x] `test_assign_uuids_adds_id_field`
- [x] `test_assign_uuids_does_not_overwrite_existing_id`
- [x] `test_assign_uuids_all_unique` — 100 artifacts
- [x] `test_resolve_references_exact_match`
- [x] `test_resolve_references_case_insensitive`
- [x] `test_resolve_references_no_match_emits_warning`
- [x] `test_resolve_references_multiple_matches_first_wins`
- [x] `test_validate_constraints_must_be_person_violation`
- [x] `test_validate_constraints_within_timeframe_violation`
- [x] `test_validate_constraints_no_constraints_defined` — empty constraints → no violations
- [x] `test_validate_constraints_field_not_in_schema`
- [x] `test_process_full_pipeline`
- [x] `test_process_created_at_from_phase`
- [x] `test_validate_constraints_uuid_constraint`

**Commit**: `feat: implement post-processing (UUIDs, references, constraint runner)`

---

## Phase 6 — DSPy Signatures

**Goal**: three DSPy Signatures from spec §2b–§2e.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/signatures.py` | Create |
| `src/narrative_generator/signatures_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export all three signatures |

### Implementation

- `NarrativeDecomposer(dspy.Signature)` — inputs: narrative, timeframe_start, timeframe_end, people, artifact_definitions (all str); output: decomposition (str → JSON)
- `ArtifactGenerator(dspy.Signature)` — inputs: phase_label, phase_description, phase_start, phase_end, people_involved, artifact_name, field_schema, generation_hints, previous_artifacts (all str); output: new_artifacts (str → JSON array)
- `CoherenceValidator(dspy.Signature)` — inputs: narrative, timeframe_start, timeframe_end, people_json, artifacts_json, constraint_warnings (all str); outputs: corrected_artifacts (str → JSON), validation_summary (str)

### Tests (🔴 write first, then ✅)

- [x] `test_narrative_decomposer_signature_has_correct_fields`
- [x] `test_artifact_generator_signature_has_correct_fields`
- [x] `test_coherence_validator_signature_has_correct_fields`
- [x] `test_decomposer_with_mocked_lm` — mock LM, ChainOfThought produces parseable JSON
- [x] `test_generator_with_mocked_lm` — mock LM, verify output JSON structure
- [x] `test_generator_count_hint` — count="3" → 3 artifacts
- [x] `test_generator_field_types_preserved` — str, int, datetime, list[str], etc.
- [x] `test_validator_with_mocked_lm`
- [x] `test_generator_receives_previous_artifacts`

**Commit**: `feat: implement DSPy signatures`

---

## Phase 7 — Orchestrator DSPy Module

**Goal**: `NarrativeOrchestrator` — wires decomposition → generation → post-processing → validation.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/orchestrator.py` | Create |
| `src/narrative_generator/orchestrator_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export `NarrativeOrchestrator` |

### Implementation

- `NarrativeOrchestrator(dspy.Module)` — wraps `ChainOfThought(NarrativeDecomposer)`, `ChainOfThought(ArtifactGenerator)`, `ChainOfThought(CoherenceValidator)`
- `forward(input_data, decomposition=None)`:
  1. Decompose (or use provided)
  2. For each phase (chronological) × each artifact type → call generator with accumulated `previous_artifacts`, then post-process
  3. Sort all artifacts by `created_at`
  4. If not skip_validation → call validator
  5. Return `OutputSchema`

### Tests (🔴 write first, then ✅)

- [x] `test_orchestrator_uses_provided_decomposition`
- [x] `test_orchestrator_decomposes_when_null`
- [x] `test_orchestrator_generates_per_phase` — 2 phases × 2 artifact types = 4 generator calls
- [x] `test_orchestrator_sorts_by_created_at`
- [x] `test_orchestrator_skips_validation_when_flag_set`
- [x] `test_orchestrator_calls_validator_by_default`
- [x] `test_orchestrator_previous_artifacts_accumulate`
- [x] `test_orchestrator_output_is_valid_schema`
- [x] `test_orchestrator_with_mocked_lm_end_to_end` — mock all 3 LMs
- [x] `test_orchestrator_count_hint_evaluated` — `len_people * 3` with 5 people = 15

**Commit**: `feat: implement NarrativeOrchestrator DSPy module`

---

## Phase 8 — Generator Public API

**Goal**: `NarrativeGenerator` class + standalone helpers from spec §4.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/generator.py` | Create |
| `src/narrative_generator/generator_test.py` | Create — tests first |
| `src/narrative_generator/__init__.py` | Edit — export `NarrativeGenerator`, `validate_input`, `load_decomposition` |

### Implementation

- `NarrativeGenerator.__init__(model, temperature, seed)` — configure DSPy LM (api_key from `DEEPSEEK_API_KEY` env, api_base `https://api.deepseek.com`), call `dspy.configure(lm=lm)`, create `NarrativeOrchestrator`
- `.generate(input_data: dict|InputSchema, decomposition=None) → OutputSchema`
- `.decompose(input_data: dict|InputSchema) → DecompositionSchema`
- `validate_input(path) → InputSchema`
- `load_decomposition(path) → DecompositionSchema`
- `OutputSchema.save(path)` — serialize to JSON

### Tests (🔴 write first, then ✅)

- [x] `test_generator_init_configures_lm`
- [x] `test_generate_accepts_dict`
- [x] `test_generate_accepts_input_schema`
- [x] `test_generate_with_decomposition`
- [x] `test_decompose_returns_decomposition_schema`
- [x] `test_validate_input_valid_file`
- [x] `test_validate_input_invalid_file_raises`
- [x] `test_load_decomposition_valid_file`
- [x] `test_load_decomposition_invalid_file_raises`
- [x] `test_output_save_writes_json`

**Commit**: `feat: implement NarrativeGenerator public API`

---

## Phase 9 — CLI

**Goal**: Click CLI from spec §5.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/cli.py` | Create |
| `src/narrative_generator/cli_test.py` | Create — tests first |

### Implementation

- `@click.command()` with flags: `-o/--output`, `-d/--decomp`, `-m/--model`, `-t/--temperature`, `-s/--seed`, `--validate-only`, `--decompose-only`, `--from-decomp`, `--skip-validation`, `--verbose`
- Logic: load input → apply CLI overrides → dispatch to validate/decompose/generate → save output

### Tests (🔴 write first, then ✅)

- [x] `test_cli_help`
- [x] `test_validate_only_valid` — exits 0
- [x] `test_validate_only_invalid` — exits non-zero
- [x] `test_decompose_only` — `-d decomp.json` creates file
- [x] `test_from_decomp`
- [x] `test_output_flag` — `-o custom.json`
- [x] `test_model_flag`
- [x] `test_temperature_flag`
- [x] `test_seed_flag`
- [x] `test_skip_validation_flag`
- [x] `test_verbose_flag` — prints progress
- [x] `test_missing_input_file`
- [x] `test_input_file_not_found`
- [x] `test_mutually_exclusive_flags` — `--validate-only` + `--decompose-only` → error
- [x] `test_cli_saves_output` — mocked generator

**Commit**: `feat: implement Click CLI`

---

## Phase 10 — Integration Tests (real LLM)

**Goal**: end-to-end with real DeepSeek LM. Structural assertions only. Skippable in CI.

### Files

| File | Action |
|------|--------|
| `src/narrative_generator/integration_test.py` | Create |

### Tests (🔴 write first, then ✅)

- [x] `test_startup_sprint_full_pipeline` — valid OutputSchema, artifacts exist, phases non-empty, references are UUIDs
- [x] `test_fantasy_quest_full_pipeline` — same structural checks
- [x] `test_decompose_only_integration` — phases in timeframe, people_involved valid
- [x] `test_decomposition_roundtrip` — decompose → edit → generate
- [x] `test_deterministic_output` — temp=0.0, seed=42, two runs → identical
- [x] `test_artifact_counts_match_hints` — approximate count check
- [x] `test_people_assignments_valid` — person refs are real names
- [x] `test_datetimes_within_timeframe` — all created_at + datetime fields in range
- [x] `test_cross_references_resolved` — refs are UUIDs, not raw strings

> Uses `@pytest.mark.integration` marker. Skipped by default; run with `pytest -m integration`.
> Requires `DEEPSEEK_API_KEY`. Falls back to `skipif` when key is unavailable even with `-m integration`.

**Commit**: `test: add integration tests with real LLM`

---

## Phase 11 — Documentation

**Goal**: README, usage guide, final polish.

### Files

| File | Action |
|------|--------|
| `docs/usage.md` | Create — usage guide with both examples |
| `README.md` | Edit — overview, install, quickstart, API, CLI reference |
| `src/narrative_generator/__init__.py` | Edit — final docstring, complete exports |
| `pyproject.toml` | Edit — final metadata (description, classifiers) |

- [ ] `README.md` — installation, quickstart, API + CLI reference
- [ ] `docs/usage.md` — detailed walkthrough of both example inputs
- [ ] All public APIs have docstrings
- [ ] `narrative-gen --help` is complete

**Commit**: `docs: add README and usage documentation`

---

## File Manifest

```
src/narrative_generator/
├── __init__.py              # P1 (create), P3–P8 (edit exports)
├── conftest.py              # P1 (create)
├── schemas.py               # P3
├── schemas_test.py          # P3
├── constraints.py           # P4
├── constraints_test.py      # P4
├── post_process.py          # P5
├── post_process_test.py     # P5
├── signatures.py            # P6
├── signatures_test.py       # P6
├── orchestrator.py          # P7
├── orchestrator_test.py     # P7
├── generator.py             # P8
├── generator_test.py        # P8
├── cli.py                   # P9
├── cli_test.py              # P9
├── integration_test.py      # P10
├── fixtures/
│   ├── startup_sprint.json          # P2
│   ├── fantasy_quest.json           # P2
│   ├── valid_minimal.json           # P2
│   ├── valid_no_decomp.json         # P2
│   ├── valid_with_decomp.json       # P2
│   ├── valid_all_field_types.json   # P2
│   ├── valid_no_constraints.json    # P2
│   ├── valid_no_options.json        # P2
│   ├── invalid_missing_people.json  # P2
│   ├── invalid_missing_narrative.json # P2
│   ├── invalid_bad_type.json        # P2
│   ├── invalid_constraint_name.json # P2
│   └── decomposition_phases.json    # P2
examples/
├── startup_sprint.json      # P2
└── fantasy_quest.json       # P2
docs/
└── usage.md                 # P11
pyproject.toml               # P1 (edit deps+scripts), P11 (metadata)
README.md                    # P11 (edit)
```
