"""Python 3.10 fallbacks; the same contracts hold for the 3.11 stdlib APIs."""

import asyncio
import enum
import json
import unittest

from memt_sglang._compat import StrEnum, _StrEnum, add_note, wait_for
from memt_sglang.protocol import TransactionStatus


class StrEnumTests(unittest.TestCase):
    def check(self, base):
        class Phase(base):
            OPEN = "open"
            CLOSED = enum.auto()

        self.assertIsInstance(Phase.OPEN, str)
        self.assertEqual(Phase.OPEN, "open")
        self.assertEqual(str(Phase.OPEN), "open")
        self.assertEqual(f"{Phase.OPEN}", "open")
        self.assertEqual(json.dumps(Phase.OPEN), '"open"')
        self.assertIs(Phase("open"), Phase.OPEN)
        self.assertEqual(Phase.CLOSED, "closed")

    def test_fallback(self):
        self.check(_StrEnum)

    def test_exported(self):
        self.check(StrEnum)

    def test_protocol_status_values(self):
        self.assertEqual(f"{TransactionStatus.PUBLISHED}", "published")


class AddNoteTests(unittest.TestCase):
    def test_exception(self):
        error = ValueError("original")
        add_note(error, "first")
        add_note(error, "second")
        self.assertEqual(error.__notes__, ["first", "second"])
        self.assertEqual(str(error), "original")

    def test_without_add_note(self):
        class Before311:
            pass

        error = Before311()
        add_note(error, "first")
        add_note(error, "second")
        self.assertEqual(error.__notes__, ["first", "second"])


class WaitForTests(unittest.TestCase):
    def test_result(self):
        self.assertEqual(asyncio.run(wait_for(asyncio.sleep(0, "done"), 1)), "done")

    def test_timeout_is_builtin_and_cancels(self):
        async def expire():
            future = asyncio.get_running_loop().create_future()
            with self.assertRaises(TimeoutError):
                await wait_for(future, 0.01)
            return future

        # ControlChannel.receive() skips a cancelled future.
        self.assertTrue(asyncio.run(expire()).cancelled())


if __name__ == "__main__":
    unittest.main()
