import unittest
from grade import grade


class GradeTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(grade([0, 1], [0, 1, 1], 3)["ndcg"], 1)
        partial = grade([2, 0], [0, 1], 3)
        self.assertEqual((partial["outcome"], partial["rr"], partial["complete"]), (.5, .5, 0))
        self.assertAlmostEqual(partial["ndcg"], .386852807)
        for ranking in [[], [2]]:
            self.assertEqual(grade(ranking, [1], 3)["outcome"], 0)
        self.assertIsNone(grade([1], [], 3))
        for ranking in [[1, 1], [-1], [3], list(range(6))]:
            with self.assertRaises(ValueError):
                grade(ranking, [1], 3)
