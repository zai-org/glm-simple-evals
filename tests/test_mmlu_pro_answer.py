import unittest

from evals.mmlu_pro_eval import extract_answer, process_func


class ChoiceTests(unittest.TestCase):
    def test_keep_final_explicit_choice(self):
        sampler = lambda _: "The answer is (A) at first glance.\nCorrection: The answer is (C)."
        row = {"question": "Example", "options": ["one", "two", "three"],
               "answer": "C", "category": "test"}
        result, detail = process_func(sampler, {"test": []}, row)
        self.assertEqual(detail["extracted_answer"], "C")
        self.assertEqual(result.score, 100)

    def test_words_are_not_choice_prefixes(self):
        self.assertIsNone(extract_answer("The answer is Berlin."))
        self.assertIsNone(extract_answer("Answer: Incorrect"))
        self.assertEqual(extract_answer("The answer is Either B or C. Answer: C"), "C")

    def test_explicit_choice_still_beats_incidental_letter(self):
        self.assertEqual(extract_answer("The answer is (B). Discard D."), "B")
        self.assertEqual(extract_answer("Answer: J"), "J")
        self.assertEqual(extract_answer("The answer is (A).\nAnswer: (F)"), "F")
