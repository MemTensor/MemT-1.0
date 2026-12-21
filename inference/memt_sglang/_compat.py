"""Best-effort Python 3.10 fallbacks for the 3.11 APIs used in this package.

The tested baseline is Python 3.11. SGLang's ROCm images ship Python 3.10, so
each 3.11 API is reached through this module instead of directly.
"""

import asyncio
import enum


class _StrEnum(str, enum.Enum):
    """enum.StrEnum for 3.10: members are str and format as their value."""

    def __new__(cls, *values):
        value = str(*values)
        member = str.__new__(cls, value)
        member._value_ = value
        return member

    def __str__(self):
        return str.__str__(self)

    __format__ = str.__format__

    @staticmethod
    def _generate_next_value_(name, start, count, last_values):
        return name.lower()


StrEnum = getattr(enum, "StrEnum", _StrEnum)


def add_note(error, note):
    """BaseException.add_note(); before 3.11 the note is kept in __notes__ only."""
    if hasattr(error, "add_note"):
        error.add_note(note)
    else:
        error.__notes__ = [*getattr(error, "__notes__", ()), note]


async def wait_for(awaitable, seconds):
    """Await with a deadline, raising the builtin TimeoutError on every version.

    Before 3.11, asyncio.TimeoutError is a separate class that callers catching
    TimeoutError would miss.
    """
    try:
        return await asyncio.wait_for(awaitable, seconds)
    except asyncio.TimeoutError:
        raise TimeoutError from None
