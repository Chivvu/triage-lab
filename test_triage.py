import unittest
from triage import CHECKS, train, route


class RouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train()

    def test_examples(self):
        for text, expected in CHECKS:
            with self.subTest(text=text):
                self.assertEqual(route(self.model, text)[0], expected)

    def test_binary_features(self):
        self.assertEqual(route(self.model, "REFUND refund!"), route(self.model, "refund"))

    def test_abstention(self):
        self.assertEqual(route(self.model, "parcel", margin=10)[0], "Review")

    def test_explanation(self):
        _, words, scores = route(self.model, "reset password now")
        self.assertEqual(words, ["password", "reset"])
        for key in scores:
            self.assertEqual(scores[key], sum(self.model[key][w] for w in words))
