import unittest

from bnlp import CleanText


class TestRemovePunct(unittest.TestCase):
    def test_placeholder_is_inserted_once(self):
        cleaner = CleanText(remove_punct=True)
        self.assertEqual(cleaner("a;b"), "a<PUNC>b")
        self.assertEqual(cleaner("হ্যাঁ, যাব।"), "হ্যাঁ<PUNC> যাব<PUNC>")

    def test_urls_and_emails_are_replaced_before_punctuation(self):
        cleaner = CleanText(
            remove_url=True, remove_email=True, remove_punct=True
        )
        text = "http://example.com/a?b=1 দেখো!"
        self.assertEqual(cleaner(text), "<URL> দেখো<PUNC>")
        self.assertEqual(cleaner("a.b@example.com, আমি"), "<EMAIL><PUNC> আমি")

    def test_emoji_with_punctuation_is_removed_whole(self):
        cleaner = CleanText(remove_emoji=True, remove_punct=True)
        self.assertEqual(cleaner("#\ufe0f\u20e3 এক"), " এক")

    def test_visarga_is_kept(self):
        cleaner = CleanText(remove_punct=True)
        self.assertEqual(cleaner("দুঃখ।"), "দুঃখ<PUNC>")


if __name__ == "__main__":
    unittest.main()
