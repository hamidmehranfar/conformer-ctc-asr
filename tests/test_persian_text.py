import unittest

from persian_text import normalize_persian_for_metric, normalize_persian_for_training, UnsupportedTranscriptError


class PersianTextTests(unittest.TestCase):
    def test_arabic_variants_and_digits(self):
        self.assertEqual(normalize_persian_for_training("ي ك 123 ١٢٣"), "ی ک ۱۲۳ ۱۲۳")

    def test_persian_punctuation_to_boundary(self):
        self.assertEqual(normalize_persian_for_training("سلام،دنیا!"), "سلام دنیا")

    def test_zwnj_preserved_for_training(self):
        self.assertEqual(normalize_persian_for_training("می‌روم"), "می‌روم")

    def test_zwnj_normalized_for_metric(self):
        self.assertEqual(normalize_persian_for_metric("می‌روم"), "می روم")

    def test_latin_rejects_whole_transcript(self):
        with self.assertRaises(UnsupportedTranscriptError):
            normalize_persian_for_training("هوش مصنوعی AI")

    def test_empty_after_normalization(self):
        self.assertEqual(normalize_persian_for_training("!!!"), "")


if __name__ == "__main__":
    unittest.main()
