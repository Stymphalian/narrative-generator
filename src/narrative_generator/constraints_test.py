"""Tests for named constraint checkers."""

from datetime import datetime
from uuid import uuid4

import pytest

from narrative_generator.constraints import (
    CONSTRAINT_CHECKERS,
    ConstraintContext,
    check_constraint,
    register_constraint,
)


@pytest.fixture
def ctx() -> ConstraintContext:
    return ConstraintContext(
        people_names={"Alice", "Bob", "Carol"},
        t_start=datetime(2026, 1, 1, 9, 0, 0),
        t_end=datetime(2026, 1, 7, 17, 0, 0),
    )


# ── must_be_person ──────────────────────────────────────────────────────────


class TestMustBePerson:
    def test_passes(self, ctx):
        assert check_constraint("must_be_person", "Alice", ctx) is True

    def test_fails(self, ctx):
        assert check_constraint("must_be_person", "Unknown", ctx) is False

    def test_empty_string_fails(self, ctx):
        assert check_constraint("must_be_person", "", ctx) is False


# ── must_be_person_list ──────────────────────────────────────────────────────


class TestMustBePersonList:
    def test_all_pass(self, ctx):
        assert check_constraint("must_be_person_list", ["Alice", "Bob"], ctx) is True

    def test_one_fails(self, ctx):
        assert (
            check_constraint("must_be_person_list", ["Alice", "Unknown"], ctx) is False
        )

    def test_empty_list_passes(self, ctx):
        assert check_constraint("must_be_person_list", [], ctx) is True

    def test_not_a_list_fails(self, ctx):
        assert check_constraint("must_be_person_list", "Alice", ctx) is False


# ── must_be_person_or_null ──────────────────────────────────────────────────


class TestMustBePersonOrNull:
    def test_with_null(self, ctx):
        assert check_constraint("must_be_person_or_null", None, ctx) is True

    def test_with_valid_person(self, ctx):
        assert check_constraint("must_be_person_or_null", "Bob", ctx) is True

    def test_with_invalid_person(self, ctx):
        assert check_constraint("must_be_person_or_null", "Unknown", ctx) is False

    def test_with_empty_string_fails(self, ctx):
        assert check_constraint("must_be_person_or_null", "", ctx) is False


# ── within_timeframe ────────────────────────────────────────────────────────


class TestWithinTimeframe:
    def test_in_range(self, ctx):
        dt = datetime(2026, 1, 3, 12, 0, 0)
        assert check_constraint("within_timeframe", dt, ctx) is True

    def test_before_start(self, ctx):
        dt = datetime(2025, 12, 31, 12, 0, 0)
        assert check_constraint("within_timeframe", dt, ctx) is False

    def test_after_end(self, ctx):
        dt = datetime(2026, 1, 10, 12, 0, 0)
        assert check_constraint("within_timeframe", dt, ctx) is False

    def test_exact_start_boundary(self, ctx):
        assert (
            check_constraint("within_timeframe", datetime(2026, 1, 1, 9, 0, 0), ctx)
            is True
        )

    def test_exact_end_boundary(self, ctx):
        assert (
            check_constraint("within_timeframe", datetime(2026, 1, 7, 17, 0, 0), ctx)
            is True
        )

    def test_non_datetime_raises(self, ctx):
        with pytest.raises(TypeError):
            check_constraint("within_timeframe", "not-a-datetime", ctx)


# ── non_empty ───────────────────────────────────────────────────────────────


class TestNonEmpty:
    def test_non_empty_string(self, ctx):
        assert check_constraint("non_empty", "hello", ctx) is True

    def test_empty_string_fails(self, ctx):
        assert check_constraint("non_empty", "", ctx) is False

    def test_none_fails(self, ctx):
        assert check_constraint("non_empty", None, ctx) is False

    def test_empty_list_fails(self, ctx):
        assert check_constraint("non_empty", [], ctx) is False

    def test_non_empty_list(self, ctx):
        assert check_constraint("non_empty", ["item"], ctx) is True

    def test_zero_int_passes(self, ctx):
        assert check_constraint("non_empty", 0, ctx) is True

    def test_false_bool_passes(self, ctx):
        assert check_constraint("non_empty", False, ctx) is True


# ── uuid ────────────────────────────────────────────────────────────────────


class TestUuid:
    def test_valid_uuid_string(self, ctx):
        assert check_constraint("uuid", str(uuid4()), ctx) is True

    def test_valid_uuid_object(self, ctx):
        assert check_constraint("uuid", uuid4(), ctx) is True

    def test_invalid_uuid_string(self, ctx):
        assert check_constraint("uuid", "not-a-uuid", ctx) is False

    def test_empty_string_uuid(self, ctx):
        assert check_constraint("uuid", "", ctx) is False


# ── ConstraintContext ───────────────────────────────────────────────────────


class TestConstraintContext:
    def test_creation(self):
        ctx = ConstraintContext(
            people_names={"Alice"},
            t_start=datetime(2026, 1, 1, 9, 0, 0),
            t_end=datetime(2026, 1, 7, 17, 0, 0),
        )
        assert "Alice" in ctx.people_names
        assert ctx.t_start < ctx.t_end

    def test_empty_people_names(self):
        ctx = ConstraintContext(
            people_names=set(),
            t_start=datetime(2026, 1, 1, 9, 0, 0),
            t_end=datetime(2026, 1, 7, 17, 0, 0),
        )
        assert len(ctx.people_names) == 0


# ── Registration ────────────────────────────────────────────────────────────


class TestRegistration:
    def test_register_custom_constraint(self):
        def always_pass(value, ctx):
            return True

        register_constraint("always_pass", always_pass)
        assert "always_pass" in CONSTRAINT_CHECKERS
        ctx = ConstraintContext(
            people_names=set(),
            t_start=datetime(2026, 1, 1, 9, 0, 0),
            t_end=datetime(2026, 1, 7, 17, 0, 0),
        )
        assert check_constraint("always_pass", "anything", ctx) is True
        # Cleanup
        del CONSTRAINT_CHECKERS["always_pass"]

    def test_register_overwrites_existing(self):
        def original(value, ctx):
            return False

        def replacement(value, ctx):
            return True

        register_constraint("must_be_person", original)
        register_constraint("must_be_person", replacement)
        ctx = ConstraintContext(
            people_names={"Alice"},
            t_start=datetime(2026, 1, 1, 9, 0, 0),
            t_end=datetime(2026, 1, 7, 17, 0, 0),
        )
        assert check_constraint("must_be_person", "Alice", ctx) is True
        # Restore original
        from narrative_generator.constraints import _must_be_person

        register_constraint("must_be_person", _must_be_person)


class TestCheckConstraint:
    def test_unknown_constraint_name_raises(self, ctx):
        with pytest.raises(ValueError, match="must_be_unicorn"):
            check_constraint("must_be_unicorn", "value", ctx)
