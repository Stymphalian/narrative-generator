# Copilot Instructions

## Python environment

Always use `.venv/bin/python` (the project virtualenv) for any Python commands. Never use the system `python` or `python3` directly.

## Running commands

Always redirect the output of ANY command to `.ai/output` and run a separate command to view the output file.

```sh
<command> > .ai/output 2>&1
```
