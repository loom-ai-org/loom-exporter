"""`--phonemizer` copies a rule-based phonemizer into a phoneme voice (loom.cpp ADR-145)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from gguf import GGUFReader, GGUFValueType, GGUFWriter

from loom_exporter.phonemizer_export import phonemizer_keys, unencodable, write_phonemizer


def write_phonemizer_gguf(path, kind="lua", script="function phonemize(c, l) return c end"):
    w = GGUFWriter(str(path), "phonemizer")
    w.add_string("loom.phonemizer.kind", kind)
    if script:
        w.add_string("loom.phonemizer.script", script)
    w.add_array("loom.text.languages", ["xx", "yy"])
    w.add_string("loom.phonemizer.data.xx", '{"ir": 1}')
    w.add_array("loom.phonemizer.phonemes.xx", ["a", "aː", "t͡ʃ", "q"])
    w.add_string("loom.task", "text2phonemes")
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


class PhonemizerOption(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_the_phonemizer_keys_are_copied_and_nothing_else(self):
        src, out = self.dir / "p.gguf", self.dir / "v.gguf"
        write_phonemizer_gguf(src)
        w = GGUFWriter(str(out), "vits")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            write_phonemizer(w, str(src), ["a", "ː", "t", "͡", "ʃ"])
        self.assertIn("phonemizer xx: 1 of 4 symbols", printed.getvalue())
        self.assertTrue(printed.getvalue().rstrip().endswith(": q"))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        fields = GGUFReader(str(out)).fields
        self.assertEqual(fields["loom.phonemizer.kind"].contents(), "lua")
        self.assertEqual(fields["loom.phonemizer.data.xx"].contents(), '{"ir": 1}')
        self.assertEqual(fields["loom.text.languages"].contents(), ["xx", "yy"])
        self.assertEqual(fields["loom.text.languages"].types, [GGUFValueType.ARRAY, GGUFValueType.STRING])
        self.assertEqual(fields["loom.phonemizer.script"].contents(), "function phonemize(c, l) return c end")
        self.assertNotIn("loom.task", fields)

    def test_a_voice_with_other_languages_is_refused(self):
        src = self.dir / "p.gguf"
        write_phonemizer_gguf(src)
        same = GGUFWriter(str(self.dir / "same.gguf"), "vits")
        same.add_array("loom.text.languages", ["xx", "yy"])
        write_phonemizer(same, str(src), ["a"])
        other = GGUFWriter(str(self.dir / "other.gguf"), "vits")
        other.add_array("loom.text.languages", ["en-US"])
        with self.assertRaisesRegex(ValueError, r"\['en-US'\]"):
            write_phonemizer(other, str(src), ["a"])

    def test_longest_match_decides_what_is_dropped(self):
        table = {"a", "ː", "t", "ʃ", "t͡ʃ"}
        self.assertEqual(unencodable("aː", table, 3), "")
        self.assertEqual(unencodable("t͡ʃ", table, 3), "")
        self.assertEqual(unencodable("q", table, 3), "q")
        self.assertEqual(unencodable("dʒ", table, 3), "dʒ")

    def test_a_file_that_is_not_a_lua_phonemizer_is_refused(self):
        bad_kind, no_script = self.dir / "k.gguf", self.dir / "s.gguf"
        write_phonemizer_gguf(bad_kind, kind="python")
        write_phonemizer_gguf(no_script, script="")
        for path in (bad_kind, no_script):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                phonemizer_keys(str(path))


if __name__ == "__main__":
    unittest.main()
