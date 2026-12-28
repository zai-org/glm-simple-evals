import unittest
from unittest.mock import Mock

from evals import aime_eval, math_eval


class EqualityVerdictTests(unittest.TestCase):
    def test_only_a_complete_yes_matches(self):
        for task in (aime_eval, math_eval):
            for reply, expected in (
                ("Yes", True), (" YES\n", True), ("No", False),
                ("Yesterday", False), ("No, the correct answer is not yes", False),
                ("<think>yes</think>No", False),
            ):
                with self.subTest(task=task.__name__, reply=reply):
                    judge = Mock(return_value=reply)
                    self.assertEqual(task.check_equality(judge, "1", "2"), expected)

    def test_retry_empty_response(self):
        judge = Mock(side_effect=["", "Yes"])
        self.assertTrue(math_eval.check_equality(judge, "1", "1"))
        self.assertEqual(judge.call_count, 2)
