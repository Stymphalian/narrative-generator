"""Named constraint checkers for post-processing artifact validation."""

from __future__ import annotations

import uuid as uuid_lib
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable


@dataclass
class ConstraintContext:
    """Context available to all constraint checkers."""

    people_names: set[str]
    t_start: datetime
    t_end: datetime


# ── Registry ────────────────────────────────────────────────────────────────

CONSTRAINT_CHECKERS: dict[str, Callable[[Any, ConstraintContext], bool]] = {}


def register_constraint(
    name: str, fn: Callable[[Any, ConstraintContext], bool]
) -> None:
    """Register a new named constraint checker (or overwrite an existing one)."""
    CONSTRAINT_CHECKERS[name] = fn


def check_constraint(name: str, value: Any, ctx: ConstraintContext) -> bool:
    """Check *value* against the named constraint in *ctx*.

    Raises ``ValueError`` if *name* is not registered.
    """
    checker = CONSTRAINT_CHECKERS.get(name)
    if checker is None:
        raise ValueError(f"Unknown constraint: {name!r}")
    return checker(value, ctx)


# ── Built-in checkers ───────────────────────────────────────────────────────


def _must_be_person(value: Any, ctx: ConstraintContext) -> bool:
    return isinstance(value, str) and value in ctx.people_names


def _must_be_person_list(value: Any, ctx: ConstraintContext) -> bool:
    if not isinstance(value, list):
        return False
    return all(v in ctx.people_names for v in value)


def _must_be_person_or_null(value: Any, ctx: ConstraintContext) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value in ctx.people_names


def _within_timeframe(value: Any, ctx: ConstraintContext) -> bool:
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime, got {type(value).__name__}")
    return ctx.t_start <= value <= ctx.t_end


def _non_empty(value: Any, ctx: ConstraintContext) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, list, dict, tuple, set)):
        return len(value) > 0
    return True  # int, float, bool — truthy but not "empty" in the same sense


def _uuid(value: Any, ctx: ConstraintContext) -> bool:
    if isinstance(value, uuid_lib.UUID):
        return True
    if not isinstance(value, str):
        return False
    try:
        uuid_lib.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False


# Register all built-in checkers
register_constraint("must_be_person", _must_be_person)
register_constraint("must_be_person_list", _must_be_person_list)
register_constraint("must_be_person_or_null", _must_be_person_or_null)
register_constraint("within_timeframe", _within_timeframe)
register_constraint("non_empty", _non_empty)
register_constraint("uuid", _uuid)
