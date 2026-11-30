import unittest

from brain.sentence_streamer import (
    SentenceStreamer,
    ThinkTagFilter,
    stream_sentences,
    strip_think_tags,
)


class TestThinkTagFilter(unittest.TestCase):
    def test_strips_split_think_tags_across_arbitrary_chunks(self):
        flt = ThinkTagFilter()
        chunks = [
            "<thi",
            "nk>internal ",
            "reasoning\nstep 1</th",
            "ink>\n\nHello ",
            "Hardik! How are you?",
        ]
        vis_all = []
        think_all = []
        for ch in chunks:
            v, t = flt.feed(ch)
            vis_all.append(v)
            think_all.append(t)
        v_rem, t_rem = flt.flush()
        vis_all.append(v_rem)
        think_all.append(t_rem)

        self.assertEqual("".join(vis_all), "Hello Hardik! How are you?")
        self.assertEqual("".join(think_all), "internal reasoning\nstep 1")

    def test_handles_unclosed_think_tag_on_flush(self):
        flt = ThinkTagFilter()
        v1, t1 = flt.feed("Hi! <think>unfinished thought")
        v2, t2 = flt.flush()
        self.assertEqual(v1 + v2, "Hi! ")
        self.assertEqual(t1 + t2, "unfinished thought")

    def test_strip_think_tags_helper(self):
        raw = "<think>secret</think>\nFinal answer.<think>more</think>"
        self.assertEqual(strip_think_tags(raw), "Final answer.")


class TestSentenceStreamer(unittest.TestCase):
    def test_preserves_abbreviations_decimals_and_urls(self):
        tokens = [
            "Dr. Smith measured ",
            "3.14 meters on v2.5. ",
            "See https://example.com/a.b for details! ",
            "Done.",
        ]
        out = list(stream_sentences(tokens))
        self.assertEqual(
            out,
            [
                "Dr. Smith measured 3.14 meters on v2.5.",
                "See https://example.com/a.b for details!",
                "Done.",
            ],
        )

    def test_fenced_code_block_not_spoken_line_by_line(self):
        tokens = [
            "Here is the function you asked for:\n",
            "``",
            "`python\n",
            "def add(a, b):\n",
            "    return a + b\n",
            "``",
            "`\n",
            "Hope that helps you today!",
        ]
        out = list(stream_sentences(tokens))
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], "Here is the function you asked for:")
        self.assertEqual(out[1], "I have displayed the code on screen.")
        self.assertEqual(out[2], "Hope that helps you today!")
        self.assertNotIn("def add", " ".join(out))

    def test_unclosed_code_block_emits_notice_once_on_flush(self):
        streamer = SentenceStreamer()
        res1 = streamer.feed("Look:\n```python\nx = 1\ny = 2")
        self.assertEqual(res1, ["Look:"])
        final = streamer.flush()
        self.assertEqual(final, "I have displayed the code on screen.")


if __name__ == "__main__":
    unittest.main()
