import unittest

from speak_microservice.text_normalizer import normalize_for_speech


class TestTextNormalizer(unittest.TestCase):
    def test_strips_markdown_and_preserves_snake_case(self):
        raw = "## Status\n- Check `my_var_name` and **speak_thread**!\n• Next item"
        out = normalize_for_speech(raw)
        self.assertIn("my var name", out)
        self.assertIn("speak thread", out)
        self.assertNotIn("myvarname", out)
        self.assertNotIn("##", out)
        self.assertNotIn("•", out)

    def test_replaces_code_blocks_and_preserves_url_trailing_period(self):
        raw = "Here is code:\n```python\nx = 1\n```\nSee https://example.com/docs."
        out = normalize_for_speech(raw)
        self.assertIn("I have displayed the code on screen.", out)
        self.assertIn("link.", out)
        self.assertNotIn("x = 1", out)

    def test_currency_units_versions_and_temperatures(self):
        raw = "Costs $12.50 or ₹1 or $5M; GPU has 4GB VRAM at 42.5°C on v2.5."
        out = normalize_for_speech(raw)
        self.assertIn("12 dollars and 50 cents", out)
        self.assertIn("1 rupee", out)
        self.assertIn("5 million dollars", out)
        self.assertIn("4 gigabytes", out)
        self.assertIn("42.5 degrees Celsius", out)
        self.assertIn("version 2.5", out)

    def test_comma_numbers_and_quantities_avoid_year_misreads(self):
        raw = "Found 1,250 users and 2048 tokens in 2026."
        out = normalize_for_speech(raw)
        self.assertIn("one thousand two hundred fifty users", out)
        self.assertIn("two thousand forty-eight tokens", out)
        self.assertIn("in 2026", out)

    def test_abbreviations_before_commas_and_paths(self):
        raw = r"dept., hrs., e.g. check C:\Users\Hardik\file.py and 16:9 ratio"
        out = normalize_for_speech(raw)
        self.assertIn("department", out)
        self.assertIn("hours", out)
        self.assertIn("for example", out)
        self.assertIn("C drive Users Hardik file dot P Y", out)
        self.assertIn("16 to 9", out)

    def test_prosody_punctuation_and_operators(self):
        raw = "Wait... 10 + 20 = 30 — really?!"
        out = normalize_for_speech(raw)
        self.assertIn("10 plus 20 equals 30", out)
        self.assertNotIn("...", out)
        self.assertNotIn("—", out)
        self.assertIn(",", out)


if __name__ == "__main__":
    unittest.main()
