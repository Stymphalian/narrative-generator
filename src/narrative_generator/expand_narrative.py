"""ExpandNarrative — DSPy module that expands a short narrative summary
into a rich prose account with chronological events, per-person actions,
and character interactions.
"""

from __future__ import annotations

import dspy

from narrative_generator.schemas import InputSchema, Person
from narrative_generator.signatures import ExpandNarrativeSignature


class ExpandNarrative(dspy.Module):
    """Expand a short narrative into a rich, detailed prose account.

    Given a list of people, a timeframe, and a short narrative summary,
    generates a rich prose narrative that describes:
    - Chronological events/plot-points spanning the full timeframe
    - What each person does during each event
    - Interactions between people during events
    - Parallel storylines that happen simultaneously (where applicable)
    """

    def __init__(self) -> None:
        super().__init__()
        self.expander = dspy.ChainOfThought(ExpandNarrativeSignature)

    def forward(
        self,
        people: list[Person],
        timeframe_start: str,
        timeframe_end: str,
        narrative: str,
    ) -> dspy.Prediction:
        """Run the expansion and return the DSPy Prediction (containing
        ``.expanded_narrative``).

        Args:
            people: People involved in the narrative.
            timeframe_start: ISO-8601 start datetime.
            timeframe_end: ISO-8601 end datetime.
            narrative: Short prose summary to expand.

        Returns:
            A DSPy ``Prediction`` with ``.expanded_narrative``.
        """
        return self.expander(
            people=people,
            timeframe_start=timeframe_start,
            timeframe_end=timeframe_end,
            narrative=narrative,
        )


def expand_from_input(input_data: InputSchema) -> dspy.Prediction:
    """Convenience helper: run ExpandNarrative directly from an InputSchema.

    Args:
        input_data: A validated ``InputSchema`` instance.

    Returns:
        A DSPy ``Prediction`` with ``.expanded_narrative``.
    """
    module = ExpandNarrative()
    return module(
        people=input_data.people,
        timeframe_start=input_data.timeframe.start.isoformat(),
        timeframe_end=input_data.timeframe.end.isoformat(),
        narrative=input_data.narrative,
    )
