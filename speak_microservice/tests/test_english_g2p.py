import os
import unittest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

from speak_microservice import english_g2p  # noqa: E402


class TestEnglishG2P(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        english_g2p.install_english_only_melo_stubs()
        english_g2p.patch_melo_english()

    def test_merge_wordpiece_groups_contractions_and_possessives(self):
        custom = {"wi-fi": ["W", "AY1", "F", "AY2"]}
        merged = english_g2p._merge_wordpiece_groups(
            ["dh", "##at", "##ri", "'", "s", "wi", "-", "fi", "don", "'", "t"],
            custom,
        )
        self.assertEqual(merged, [(5, "dhatri's"), (3, "wi-fi"), (3, "don't")])

    def test_contractions_do_not_spell_suffix_letters(self):
        from melo import utils as melo_utils

        for text, forbidden_tail in [
            ("I'm ready.", ["'", "eh", "m"]),
            ("Don't stop.", ["'", "t", "iy"]),
            ("It's fast.", ["'", "eh", "s"]),
            ("You're welcome.", ["'", "r", "ey"]),
            ("They'll arrive.", ["'", "l", "eh", "l"]),
        ]:
            norm, phones, tones, word2ph = melo_utils.clean_text(text, "EN")
            self.assertNotIn("'", phones, msg=f"Apostrophe leaked in {text}: {phones}")
            self.assertEqual(sum(word2ph), len(phones))
            self.assertEqual(len(phones), len(tones))

    def test_dhatri_hardik_and_acronyms_pronunciations(self):
        from melo import utils as melo_utils

        _, ph_names, _, w2p = melo_utils.clean_text(
            "Dhatri's API and Hardik's GPU use IT.", "EN"
        )
        joined = " ".join(ph_names)
        self.assertIn("d aa t r iy z", joined)
        self.assertIn("hh aa r d ih k s", joined)
        self.assertIn("ey p iy ay", joined)
        self.assertIn("jh iy p iy y uw", joined)
        self.assertIn("ay t iy", joined)
        self.assertEqual(sum(w2p), len(ph_names))

    def test_case_sensitive_it_vs_pronoun_it(self):
        from melo import utils as melo_utils

        _, ph_low, _, _ = melo_utils.clean_text("Use it now.", "EN")
        _, ph_cap, _, _ = melo_utils.clean_text("Call IT now.", "EN")
        self.assertIn("ih t", " ".join(ph_low))
        self.assertIn("ay t iy", " ".join(ph_cap))

    def test_homograph_live_vs_lives(self):
        from melo import utils as melo_utils

        _, phones, _, _ = melo_utils.clean_text(
            "He lives a good life and plays live music.", "EN"
        )
        joined = " ".join(phones)
        self.assertIn("l ih V z", joined)
        self.assertIn("l ay V", joined)


if __name__ == "__main__":
    unittest.main()
