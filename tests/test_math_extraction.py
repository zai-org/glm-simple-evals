import unittest
from unittest.mock import Mock, patch

from evals import aime_eval, common, math_eval


def serial_map(fn, rows, **kwargs):
    return list(map(fn, rows))


class MathExtractionTests(unittest.TestCase):
    def test_optional_extraction(self):
        for cls, mapper in ((aime_eval.AimeEval, "map_with_ordered_progress"),
                            (math_eval.MathEval, "map_with_progress")):
            for enabled, response, explicit, score, calls in (
                (False, "The answer is 42.", True, 0, 0),
                (True, "The answer is 42.", True, 100, 1),
                (True, "The answer is 42.", False, 100, 1),
                (True, r"\boxed{42}", True, 100, 0),
                (True, "", True, 0, 0),
            ):
                with self.subTest(task=cls.__name__, enabled=enabled, response=response, explicit=explicit):
                    task = cls.__new__(cls)
                    # Pandas can infer a numeric Answer column for a small split.
                    task.examples = [{"Question": "What is 40 + 2?", "Answer": 42 if explicit else "42"}]
                    task.n_repeats = task.proc_num = 1
                    task.auto_extract_answer = enabled
                    task.extractor = Mock(return_value="<ANSWER>: 42") if explicit else None
                    task.equality_checker = Mock(return_value="<ANSWER>: 42")
                    with patch.object(common, mapper, serial_map):
                        result, details = task(Mock(return_value=response))
                    self.assertEqual(result.score, score)
                    self.assertEqual(details[0]["response"], response)
                    self.assertEqual((task.extractor or task.equality_checker).call_count, calls)
                    if explicit:
                        task.equality_checker.assert_not_called()
