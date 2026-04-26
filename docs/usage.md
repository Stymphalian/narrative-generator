# Usage Guide

## Quick Start

```bash
# Validate an input file
narrative-gen examples/startup_sprint.json --validate-only

# Generate artifacts (with progress output)
narrative-gen examples/startup_sprint.json -o output.json --verbose

# Run decomposition only
narrative-gen examples/startup_sprint.json --decompose-only -d phases.json --verbose

# Use a pre-computed decomposition
narrative-gen examples/startup_sprint.json --from-decomp phases.json -o output.json --verbose

# Override model and temperature
narrative-gen examples/fantasy_quest.json -m openai/deepseek-chat -t 0.5 -o quest_output.json --verbose
```

## Examples

### Startup Sprint (work domain)

**File:** `examples/startup_sprint.json`

This scenario models a 2-week sprint at a smart-watch startup called ACME Corp.
It involves 5 people (CEO, Director, 2 SWEs, Sales) and generates three artifact types:

| Artifact | Fields | Count Hint |
|----------|--------|------------|
| `Ticket` | title, assignee, creator, comments | `len_people * 3` (15) |
| `Goal`   | title, due_date, key_results, updates | `3` |
| `Meeting`| name, summary, participants | `4` |

**Constraints:** `assignee` and `creator` must be valid person names; `due_date` must fall within the 2-week timeframe; `participants` must be a list of valid person names.

**Expected output:** A timeline of tickets, goals, and meetings spread across the narrative phases, with cross-references between related artifacts.

### Fantasy Quest (non-work domain)

**File:** `examples/fantasy_quest.json`

This scenario models a fantasy quest in the Whispering Woods over 7 days.
It involves 2 adventurers (Warrior, Esper) and generates two artifact types:

| Artifact | Fields | Count Hint |
|----------|--------|------------|
| `Quest`  | title, description, assigned_to, reward | `3` |
| `Event`  | title, description, participants, outcome | `6` |

**Constraints:** `assigned_to` and `participants` must be valid person names.

**Expected output:** A sequence of quests and events forming a coherent adventure narrative.

## Python API

```python
from narrative_generator import NarrativeGenerator

# Create a generator
gen = NarrativeGenerator(
    model="openai/deepseek-v4-flash",
    temperature=0.0,
    seed=42,
)

# Full pipeline: decompose → generate → validate
output = gen.generate("input.json", output_path="output.json")

# Decompose only
decomp = gen.decompose("input.json")
decomp.save("phases.json")

# Generate with pre-computed decomposition
output = gen.generate("input.json", decomposition=decomp)

# Validate input without generating
from narrative_generator import validate_input
schema = validate_input("input.json")
```

## Output Format

```json
{
  "meta": {
    "generated_at": "2026-04-26T12:00:00Z",
    "model": "openai/deepseek-v4-flash",
    "temperature": 0.0,
    "seed": 42,
    "phases": [
      {
        "label": "Sprint Kickoff",
        "start": "2026-04-02T09:00:00",
        "end": "2026-04-06T17:00:00",
        "description": "...",
        "people_involved": ["Alice", "Bob"]
      }
    ]
  },
  "artifacts": [
    {
      "type": "Ticket",
      "id": "uuid-v4",
      "created_at": "2026-04-02T09:00:00",
      "fields": { "title": "Fix login bug", "assignee": "Alice" },
      "references": ["uuid-of-related-ticket"]
    }
  ],
  "validation": {
    "passed": true,
    "constraint_violations": [],
    "coherence_changes": [],
    "warnings": []
  }
}
```
