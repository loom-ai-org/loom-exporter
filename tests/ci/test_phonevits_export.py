"""A PhoneVITS voice (phoonnx `engine: "phonevits"`): one id space of phones and graphemes."""
import json
from pathlib import Path

import pytest

from loom_exporter.vits_export import TTSVitsExportConfig

FRAMING = {"bos": "^", "eos": "$", "blank": "_", "use_eos_bos": True, "add_blank_char": True,
           "add_blank_word": False, "blank_at_start": True, "blank_at_end": True}
PHONES = {"_": 0, "^": 1, "$": 2, " ": 3, "a": 4, "ɣ": 5}
GRAPHEMES = {"a": 6, "g": 7}
KINDS = {"0": "phone", "1": "phone", "2": "phone", "3": "phone", "4": "phone", "5": "phone",
         "6": "grapheme", "7": "grapheme"}


def voice(tmp_path, **changes):
    """phoonnx's PhoneVITS export layout: `<stem>.baked.ckpt` with `<stem>.baked.ckpt.json` beside it."""
    data = {"engine": "phonevits", "phoneme_type": "orthography2ipa", "phoneme_id_map": PHONES,
            "grapheme_id_map": GRAPHEMES, "symbol_kinds": KINDS, "num_symbols": 8,
            "input_modes": ["text", "ipa", "mixed"], "text_casing": "lower", **FRAMING, **changes}
    ckpt = tmp_path / "pv.baked.ckpt"
    ckpt.write_bytes(b"")
    (tmp_path / "pv.json").write_text(json.dumps(data))
    (tmp_path / "pv.baked.ckpt.json").write_text(json.dumps(data))
    return TTSVitsExportConfig(architecture="loom-vits-mil", output_path=str(tmp_path / "out.gguf"),
                               checkpoint_path=str(ckpt))


def test_the_table_holds_phones_then_graphemes_with_their_kinds(tmp_path):
    table = voice(tmp_path).phoneme_table()
    assert table["symbols"] == ["_", "^", "$", " ", "a", "ɣ", "a", "g"]
    assert table["ids"] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert table["symbol_kinds"] == [0, 0, 0, 0, 0, 0, 1, 1]
    assert (table["word_blank"], table["text_casing"]) == (3, "lower")
    assert (table["bos"], table["eos"], table["blank"]) == (1, 2, 0)
    assert (table["input_modes"], table["phoneme_type"]) == (["text", "ipa", "mixed"], "orthography2ipa")


@pytest.mark.parametrize("changes, message", [
    ({"grapheme_id_map": {"a": 5, "g": 7}}, "id 5 is both"),
    ({"grapheme_id_map": {"a": 6}}, r"no symbol for \[7\]"),
    ({"symbol_kinds": {**KINDS, "7": "phone"}}, r"disagrees with the maps for the ids \[7\]"),
    ({"phoneme_id_map": {**PHONES, "ɣ": 7}, "grapheme_id_map": {"a": 5, "g": 6},
      "symbol_kinds": {**KINDS, "5": "grapheme", "6": "grapheme", "7": "phone"}}, "grapheme id 5 is below phone id 7"),
    ({"phoneme_id_map": {k: v for k, v in PHONES.items() if k != " "} | {"ʔ": 3}}, "no word blank"),
])
def test_a_map_the_tokenizer_cannot_read_is_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        voice(tmp_path, **changes).phoneme_table()


def test_a_plain_vits_voice_has_no_phonevits_keys(tmp_path):
    ckpt = tmp_path / "voice.ckpt"
    ckpt.write_bytes(b"")
    (tmp_path / "voice.onnx.json").write_text(json.dumps({"phoneme_id_map": {"_": 0, "^": 1, "$": 2, "a": 3}}))
    config = TTSVitsExportConfig(architecture="loom-vits-mil", output_path=str(tmp_path / "o.gguf"),
                                 checkpoint_path=str(ckpt))
    assert "symbol_kinds" not in config.phoneme_table()


def test_the_file_carries_the_kinds_as_bytes_and_a_twice(tmp_path):
    """The written keys, read back: the token list holds "a" twice, and the kinds tell them apart."""
    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    from loom_exporter.exporter import write_phoneme_table

    path = tmp_path / "t.gguf"
    w = GGUFWriter(str(path), "loom")
    write_phoneme_table(w, voice(tmp_path).phoneme_table())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    fields = GGUFReader(str(path)).fields

    def strings(key):
        f = fields[key]
        return [bytes(f.parts[i]).decode() for i in f.data]

    tokens = strings("tokenizer.ggml.tokens")
    kinds_field = fields["tokenizer.ggml.phoneme.symbol_kinds"]
    kinds = [int(kinds_field.parts[i][0]) for i in kinds_field.data]
    assert kinds_field.types == [GGUFValueType.ARRAY, GGUFValueType.UINT8]
    assert [t for t, k in zip(tokens, kinds) if t == "a"] == ["a", "a"]
    assert tokens.index("a") == 4 and kinds[4] == 0
    assert tokens.index("a", 5) == 6 and kinds[6] == 1
    assert int(fields["tokenizer.ggml.phoneme.word_blank_id"].parts[-1][0]) == 3
    assert strings("loom.text.input_modes") == ["text", "ipa", "mixed"]
    assert bytes(fields["loom.model.engine"].parts[-1]).decode() == "phonevits"
    assert bytes(fields["loom.text.phoneme_type"].parts[-1]).decode() == "orthography2ipa"
    assert bytes(fields["tokenizer.ggml.phoneme.text_casing"].parts[-1]).decode() == "lower"
