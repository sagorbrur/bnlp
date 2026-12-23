import unittest

from bnlp import CleanText


class TestRemovePunct(unittest.TestCase):
    def test_placeholder_is_inserted_once(self):
        cleaner = CleanText(remove_punct=True)
        self.assertEqual(cleaner("a;b"), "a<PUNC>b")
        self.assertEqual(cleaner("হ্যাঁ, যাব।"), "হ্যাঁ<PUNC> যাব<PUNC>")


if __name__ == "__main__":
    unittest.main()
