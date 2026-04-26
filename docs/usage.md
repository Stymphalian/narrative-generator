# Usage

```bash
narrative-gen input.json                     # generate
narrative-gen input.json --validate-only     # validate only
narrative-gen input.json --verbose           # with progress output
```

## Python API

```python
import dspy
from narrative_generator import NarrativeGenerator, validate_input

lm = dspy.LM(model="openai/deepseek-v4-flash", api_key="...")
gen = NarrativeGenerator(lm=lm)
output = gen.generate("input.json")          # expand → decompose → generate → validate

schema = validate_input("input.json")        # validate only
```

## Input

```json
{
  "people": [{"name": "Alice", "title": "CEO", "description": ""}],
  "timeframe": {"start": "2026-04-02T09:00:00", "end": "2026-04-16T17:00:00"},
  "narrative": "A short prose summary…",
  "artifacts": [
    {
      "name": "Ticket",
      "fields": {"title": "str", "assignee": "str"},
      "constraints": {"assignee": "must_be_person"}
    }
  ]
}
```

## Output

```json
{
  "meta": {
    "generated_at": "2026-04-26T12:00:00Z",
    "model": "openai/deepseek-v4-flash",
    "temperature": 0.0,
    "phases": [
      {
        "label": "Sprint Kickoff",
        "start": "2026-04-02T09:00:00",
        "end": "2026-04-06T17:00:00",
        "description": "…",
        "people_involved": ["Alice"],
        "artifact_counts": {"Alice": {"Ticket": 3}}
      }
    ]
  },
  "artifacts": [
    {
      "type": "Ticket",
      "id": "550e8400-e29b-41d4-a716-446655440000",
      "created_at": "2026-04-02T09:00:00",
      "fields": {"title": "Fix login bug", "assignee": "Alice"},
      "references": []
    }
  ],
  "validation": {
    "passed": true,
    "constraint_violations": [],
    "warnings": []
  }
}
```

Configuration (model, temperature, seed, output path, skip_validation) is read from an optional `"options"` block in the input JSON. API key comes from `API_KEY` env var.
