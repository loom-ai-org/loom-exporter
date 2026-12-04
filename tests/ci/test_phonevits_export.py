"""A phoonnx PhoneVITS voice: a phone table and a grapheme table in one embedding (loom.cpp ADR-150).

The configs in data/phonevits/ are real phoonnx PhoneVITS voice configs (pt-PT, graphemes phonemizer);
`nfd_*` has U+0303 in its phone table, `*lower` has `text_casing: lower`."""
import json
from pathlib import Path

import pytest

from loom_exporter.vits_export import TTSVitsExportConfig, check_ids_fit

DATA = Path(__file__).parent / "data" / "phonevits"


def real(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def voice(tmp_path, data: dict) -> TTSVitsExportConfig:
    """phoonnx's export layout: `<stem>.baked.ckpt` with `<stem>.baked.ckpt.json` beside it."""
    ckpt = tmp_path / "pv.baked.ckpt"
    ckpt.write_bytes(b"")
    (tmp_path / "pv.baked.ckpt.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return TTSVitsExportConfig(architecture="loom-vits-mil", output_path=str(tmp_path / "out.gguf"),
                               checkpoint_path=str(ckpt))


def written_keys(tmp_path, table: dict) -> dict:
    """The keys `write_phoneme_table` writes, read back as Python values."""
    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    from loom_exporter.exporter import write_phoneme_table

    path = tmp_path / "t.gguf"
    w = GGUFWriter(str(path), "loom")
    write_phoneme_table(w, table)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()
    keys = {}
    for name, f in GGUFReader(str(path)).fields.items():
        if not name.startswith(("tokenizer.", "loom.")):
            continue
        if f.types[0] == GGUFValueType.ARRAY:
            keys[name] = [bytes(f.parts[i]).decode() for i in f.data]
        elif f.types[0] == GGUFValueType.STRING:
            keys[name] = bytes(f.parts[-1]).decode()
        else:
            keys[name] = (f.types[0].name, f.parts[-1].tolist()[0])
    return keys


# Typed from the configs' maps in id order, not computed by the exporter.
PUNCT = ["!", ",", ".", ":", ";", "?"]
LETTERS = ["a", "b", "c", "d", "e", "f", "g", "i", "l", "m", "n", "o", "q", "r", "s", "t", "u", "á", "é"]
FIRST_PHONES = ["_", "^", "$", " ", *PUNCT, *LETTERS]
FIRST_GRAPHEMES = [*PUNCT, "A", "B", "E", "G", "O", "U", "a", "b", "c", "d", "e", "f", "i", "l", "m", "n",
                   "o", "q", "r", "s", "t", "u", "Á", "á", "é"]


@pytest.mark.parametrize("name, phones, graphemes, first_id", [
    ("default", FIRST_PHONES, FIRST_GRAPHEMES, 29),
    ("nfd_default", [*FIRST_PHONES, "̃"], [*FIRST_GRAPHEMES, "̃"], 30),
])
def test_a_real_config_writes_the_adr_150_keys(tmp_path, name, phones, graphemes, first_id):
    config = voice(tmp_path, real(name))
    keys = written_keys(tmp_path, config.phoneme_table())
    assert keys == {
        "tokenizer.ggml.model": "phonemes",
        "tokenizer.ggml.tokens": phones,
        "tokenizer.ggml.phoneme.bos_id": ("INT32", 1),
        "tokenizer.ggml.phoneme.eos_id": ("INT32", 2),
        "tokenizer.ggml.phoneme.blank_id": ("INT32", 0),
        "tokenizer.ggml.phoneme.interleave_blank": ("BOOL", True),
        "tokenizer.ggml.phoneme.blank_after_bos": ("BOOL", True),
        "tokenizer.ggml.grapheme.tokens": graphemes,
        "tokenizer.ggml.grapheme.first_id": ("INT32", first_id),
        "tokenizer.ggml.grapheme.space_id": ("INT32", 3),
    }
    assert config.contract()["text.default_input"] == "graphemes"
    assert config.contract()["text.phoneme_alphabet"] == "unicode"


def test_check_ids_fit_covers_the_grapheme_ids(tmp_path):
    table = voice(tmp_path, real("default")).phoneme_table()
    check_ids_fit(table, 60)
    with pytest.raises(ValueError, match="the grapheme map has id 59, but the embedding has 59 rows"):
        check_ids_fit(table, 59)


def mutated(**changes) -> dict:
    return {**real("default"), **changes}


def without(id_map: dict, symbol: str) -> dict:
    return {s: i for s, i in id_map.items() if s != symbol}


PHONES, GRAPHEMES = real("default")["phoneme_id_map"], real("default")["grapheme_id_map"]


@pytest.mark.parametrize("data, error, message", [
    pytest.param(mutated(phoneme_id_map=without(PHONES, "!")), ValueError,
                 r"phoneme_id_map has no symbol for the ids \[4\]", id="phone-id-gap"),
    pytest.param(mutated(phoneme_id_map={**PHONES, "ɐ": 4}), ValueError,
                 "phoneme_id_map gives id 4 to '!' and 'ɐ'", id="phone-id-clash"),
    pytest.param(mutated(grapheme_id_map=without(GRAPHEMES, "?")), ValueError,
                 r"grapheme_id_map has no symbol for the ids \[34\]", id="grapheme-id-gap"),
    pytest.param(mutated(grapheme_id_map={**GRAPHEMES, "ç": 34}), ValueError,
                 r"grapheme_id_map gives id 34 to '\?' and 'ç'", id="grapheme-id-clash"),
    pytest.param(mutated(grapheme_id_map={s: i - 1 for s, i in GRAPHEMES.items()}), ValueError,
                 "grapheme id 28 is not above the last phone id 28", id="grapheme-below-phones"),
    pytest.param(mutated(grapheme_id_map={**GRAPHEMES, "ch": 60}), ValueError,
                 "the grapheme 'ch' is not one NFC codepoint", id="grapheme-two-codepoints"),
    pytest.param(mutated(grapheme_id_map={**GRAPHEMES, "Å": 60}), ValueError,
                 "the grapheme 'Å' is not one NFC codepoint", id="grapheme-not-nfc"),
    pytest.param(mutated(phoneme_id_map={**without(PHONES, " "), "ʔ": 3}), ValueError,
                 'phoneme_id_map has no " "', id="no-space-phone"),
    pytest.param(real("lower"), NotImplementedError, "text_casing is 'lower'", id="text-casing-lower"),
    pytest.param(real("nfd_lower"), NotImplementedError, "text_casing is 'lower'", id="nfd-text-casing-lower"),
    pytest.param(mutated(phoneme_id_map={**PHONES, "ts": 29}, fold_compounds=False,
                         grapheme_id_map={s: i + 1 for s, i in GRAPHEMES.items()}),
                 NotImplementedError, "'fold_compounds': False", id="fold-compounds-false"),
    pytest.param(mutated(inference={"add_diacritics": True}), NotImplementedError,
                 "inference.add_diacritics is true", id="add-diacritics"),
    pytest.param(mutated(add_blank_char=False), NotImplementedError,
                 r"declares a framing that is not Piper's \(\{'add_blank_char': False\}\)", id="other-framing"),
    pytest.param(mutated(bos="$"), NotImplementedError, r"'bos': \"'\$' -> \[2\]\"", id="other-bos"),
    pytest.param(mutated(grapheme_id_map={}), ValueError, "grapheme_id_map", id="no-graphemes"),
])
def test_what_the_engine_cannot_read_is_refused(tmp_path, data, error, message):
    with pytest.raises(error, match=message) as raised:
        voice(tmp_path, data).phoneme_table()
    assert "pv.baked.ckpt.json" in str(raised.value)


def test_a_config_without_its_alphabet_is_refused(tmp_path):
    data = real("default")
    del data["alphabet"]
    with pytest.raises(ValueError, match="alphabet") as raised:
        voice(tmp_path, data).contract()
    assert "pv.baked.ckpt.json" in str(raised.value)


def test_the_contract_follows_the_config_and_not_the_file_name(tmp_path):
    ckpt = tmp_path / "pv.ckpt"
    ckpt.write_bytes(b"")
    (tmp_path / "pv.ckpt.json").write_text(json.dumps(real("default"), ensure_ascii=False), encoding="utf-8")
    config = TTSVitsExportConfig(architecture="loom-vits-mil", output_path=str(tmp_path / "out.gguf"),
                                 checkpoint_path=str(ckpt))
    assert "grapheme_tokens" in config.phoneme_table()
    assert config.contract()["text.default_input"] == "graphemes"
    assert config.contract()["text.phoneme_alphabet"] == "unicode"


def test_the_real_framing_is_accepted(tmp_path):
    """phoonnx writes no framing keys for a PhoneVITS voice, and its defaults are Piper's."""
    data = real("default")
    assert not {"bos", "eos", "blank", "use_eos_bos", "add_blank_char", "fold_compounds", "inference"} & set(data)
    # One codepoint per phone, so fold_compounds changes nothing.
    assert voice(tmp_path, {**data, "fold_compounds": False}).phoneme_table()["grapheme_first_id"] == 29


def test_a_plain_vits_voice_writes_the_keys_it_always_wrote(tmp_path):
    ckpt = tmp_path / "voice.ckpt"
    ckpt.write_bytes(b"")
    (tmp_path / "voice.onnx.json").write_text(json.dumps({"phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [4]}}))
    config = TTSVitsExportConfig(architecture="loom-vits-mil", output_path=str(tmp_path / "o.gguf"),
                                 checkpoint_path=str(ckpt))
    assert written_keys(tmp_path, config.phoneme_table()) == {
        "tokenizer.ggml.model": "phonemes",
        "tokenizer.ggml.tokens": ["_", "^", "$", "<unused3>", "a"],
        "tokenizer.ggml.phoneme.bos_id": ("INT32", 1),
        "tokenizer.ggml.phoneme.eos_id": ("INT32", 2),
        "tokenizer.ggml.phoneme.blank_id": ("INT32", 0),
        "tokenizer.ggml.phoneme.interleave_blank": ("BOOL", True),
        "tokenizer.ggml.phoneme.blank_after_bos": ("BOOL", True),
    }
    assert "text.default_input" not in config.contract()
    assert config.contract()["text.phoneme_alphabet"] == "ipa"
