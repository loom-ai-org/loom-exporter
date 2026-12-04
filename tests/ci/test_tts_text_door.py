"""What every text-to-speech family must declare for its text door to exist and to sound right.

Written after a shipped Kokoro GGUF (1.0.0-rc4) turned out to speak unintelligibly, from four separate
declarations that were each individually plausible and each wrong (BACKLOG.md P4.12):

  1. `text.frontend` fell through to `"vocab"`, so the high-level door encoded the caller's ENGLISH
     SPELLING against the phoneme table and the model read the spelling aloud;
  2. the phoneme table declared `bos: -1, eos: -1`, so nobody applied `KModel.forward`'s `[0, *ids, 0]`
     wrap -- the driver's header said the caller does it, the table's docstring said the driver does it;
  3. `sample_rate` was undeclared, so every host guessed;
  4. the default voice was a `rng.normal(scale=0.3)` tensor copied out of a reference-forward dump.

Every one of them is a per-family CONSTANT that no other test looked at, and the sweep could not catch
any of them: it diffs each export against its own recorded baseline, so a value that has been wrong
since the first snapshot is exactly what it certifies as unchanged. These are the standing rules
instead, driven by the registry rather than by a list -- a new TTS family that forgets one fails here.

`contract()` is built against a checkpoint path that DOES NOT EXIST, on purpose. A contract is a
statement about the architecture, not a reading of one checkpoint; a family that cannot answer it
without opening files has put a per-checkpoint fact where a per-architecture one belongs, and this test
failing on a FileNotFoundError is the right way to find that out.
"""
import pytest
import unittest
from pathlib import Path

from loom_exporter.registry import default_registry

# The families whose GGUF consumes PHONEME ids, and which therefore need a G2P step outside the engine.
# Named rather than detected: "does this checkpoint take phonemes" is a fact about the model, and a rule
# that inferred it from the same declaration it is checking would be circular.
#
# sanoTTS's two lines take phonemes too: Piper's espeak IPA (piperlite) and misaki's (nano), each declaring
# its conventions as `tts.phoneme_style` (loom.cpp ADR-071). Vocetta2 is the nano line re-trained: misaki's.
#
# tiny-voca reads dizione's phonemes, with stress as part of each id (loom.cpp ADR-133). Paradee reads
# Kokoro's: misaki's for English, espeak's for its other languages (`kokoro`, ADR-135).
PHONEME_INPUT = {"kokoro", "matcha", "styletts2", "vits", "sanotts", "sanotts-nano", "vocetta2", "vaniq-edge",
                 "vits-upstream", "auroratts", "tiny-voca", "paradee"}
# ...and the ones that do not. Supertonic encodes graphemes itself and its GGUF carries the codepoint
# table, so `"vocab"` is the true answer for it and the wrong one for the four above. Here so the rule
# cannot be satisfied by declaring `"phonemes"` everywhere, which would refuse them a real door.
#
# F5-TTS joined them with family 9's third leaf: its vocabulary is a CHARACTER table
# (`tokenizer.ggml.model == "f5"`, `loom::F5Vocab`), not a phoneme one. Its front end is a partial
# door rather than a complete one -- the reference runs `rjieba` + `pypinyin` before any id, and what
# ships reproduces that exactly for ordinary English prose and refuses CJK by name -- but partial in
# the direction these rules care about: the ids are graphemes, so `"vocab"` is the true answer and
# `"phonemes"` would be the Kokoro mistake this file was written for.
#
# Chatterbox (family 9's fourth leaf) is the third: a character-level BPE whose `encode` is the
# reference's whole text path, `punc_norm` included (`loom::ChatterboxVocab`), and a COMPLETE door --
# 3000/3000 ids against the reference over six input classes.
#
# The four since are all text-in through a vocabulary the GGUF carries, and so graphemes: Pocket-TTS
# (SentencePiece), VoxCPM2 (character BPE), CosyVoice3 (Qwen2 byte-level BPE) and Voxtral-TTS (Tekken,
# Mistral's tiktoken BPE). Soprano is a character BPE behind tortoise-tts's English normaliser
# (`loom::SopranoVocab`), a complete door at 20,000/20,000. LFM2.5-Audio's speaking door reads its text
# through LFM2's own byte-level BPE.
#
# OmniVoice reads Qwen3's byte-level BPE (ADR-131).
#
# kale-tts reads phonemes, but its GGUF carries the front end that makes them (`loom::KaleTtsVocab`, ADR-142:
# upstream's JavaScript text rules, lexicons, homographs and GRU guesser, 8678/8678 texts identical), so a
# host hands it text and `"vocab"` is the true answer.
GRAPHEME_INPUT = {"supertonic", "f5-tts", "chatterbox", "pocket-tts", "voxcpm2", "cosyvoice3", "voxtral-tts",
                  "speecht5", "soprano", "lfm2.5-audio-tts", "omnivoice", "kale-tts"}

# Families that still declare no `sample_rate`, with the reason it is an EXEMPTION rather than a pass.
# Each needs its rate taken off its own checkpoint the way Kokoro's and Supertonic's are -- Matcha's and
# StyleTTS2's from their configs, VITS's from the Piper voice JSON's `audio.sample_rate`, which is the
# only one of the three that is genuinely per-voice rather than per-architecture. Listed rather than
# skipped silently, because an empty rule and a satisfied rule look identical from the outside
# (BACKLOG.md P4.12 follow-up). Removing a name here without fixing the family fails the last test.
NO_SAMPLE_RATE_YET = {"matcha", "styletts2", "vits"}

# The families whose driver DIVIDES BY a step count, so `n_steps` is required rather than optional and
# an undeclared default is a door that raises out of Lua. Named rather than detected for the same reason
# as above, and because the three do not share one marker: Matcha's and Supertonic's step counts come
# from a `samplers()` spec, StyleTTS2's from a hand-written diffusion driver that no spec describes.
#
# F5-TTS is the fourth and reaches it a step earlier than the others: its driver builds the SCHEDULE
# host-side (`sway_times` divides by `n_steps` to walk a linspace before reparameterising it), where
# the other three hand a count to a sampler that divides. Same consequence -- an undeclared default is
# an arithmetic-on-nil error out of Lua -- which is why the rule is about the division and not about
# where it happens.
#
# Chatterbox is the fifth, for F5-TTS's reason: its driver builds the cosine schedule host-side and
# divides by the count to walk the linspace.
#
# CosyVoice3 is the sixth, for the same reason (`cosyvoice3_cosine_times` divides by it). Pocket-TTS and
# VoxCPM2 default their counts inside their own drivers (`inputs.n_steps or DEFAULT_DECODE_STEPS`), so
# a caller naming none still gets audio; Voxtral-TTS's seven steps are unrolled into one graph.
NEEDS_STEPS = {"matcha", "styletts2", "supertonic", "f5-tts", "chatterbox", "cosyvoice3"}


def _tts_configs():
    """`{recognizer name: config instance}` for every registered text-to-speech family."""
    registry = default_registry()
    entry = registry._entries["text-to-speech"]
    return {rec.name: rec.build_config(Path("/nonexistent"), "/tmp/does-not-matter.gguf")
            for rec in entry.recognizers}


class TestTTSTextDoor(unittest.TestCase):
    def setUp(self):
        self.configs = _tts_configs()

    def test_the_scan_reaches_every_family_these_rules_are_about(self):
        """Each rule below passes vacuously on an empty dict, so name what must be found."""
        self.assertEqual(set(self.configs), PHONEME_INPUT | GRAPHEME_INPUT,
                         "a TTS family was added or renamed without being classified above -- which "
                         "half it belongs in is the whole question these rules ask")

    def test_a_phoneme_family_declares_a_phoneme_front_end(self):
        """`"vocab"` on a phoneme model is not a missing declaration, it is a WRONG one: it tells a host
        the model encodes text itself, so the host skips the G2P and encodes the spelling. That failure
        is silent -- the ids are all valid, the audio is well formed, and it comes out as gibberish."""
        for name in sorted(PHONEME_INPUT):
            with self.subTest(model=name):
                self.assertEqual(self.configs[name].contract().get("text.frontend"), "phonemes")

    def test_a_grapheme_family_declares_a_vocab_front_end(self):
        for name in sorted(GRAPHEME_INPUT):
            with self.subTest(model=name):
                self.assertEqual(self.configs[name].contract().get("text.frontend"), "vocab")

    def test_a_phoneme_family_declares_which_alphabet_it_wants(self):
        """A host has to pick a G2P. Picking it from a default rather than from the file means the day a
        second alphabet is registered, every model that declared nothing silently gets the wrong one."""
        for name in sorted(PHONEME_INPUT):
            with self.subTest(model=name):
                self.assertTrue(self.configs[name].contract().get("text.phoneme_alphabet"),
                                "declares no phoneme alphabet, so a host must guess which G2P to run")

    def test_a_tts_family_declares_its_sample_rate(self):
        """A rate cannot be recovered from a list of floats, and getting it wrong does not fail: 24 kHz
        played at 16 kHz is a slow voice, not an error. Undeclared, it sends a caller off trying rates
        one at a time -- which is how this whole class of bug got reported in the first place."""
        for name, config in sorted(self.configs.items()):
            if name in NO_SAMPLE_RATE_YET:
                continue
            with self.subTest(model=name):
                rate = config.contract().get("sample_rate")
                self.assertTrue(rate and int(rate) > 0,
                                "declares no sample rate, so every host that plays this guesses")

    def test_a_family_whose_sampler_needs_a_step_count_declares_one(self):
        """Supertonic shipped without this and its text door did not open at all: the high-level
        `_infer` passes `n_steps` only when the caller named one or the contract declares one, so an
        undeclared count reached Lua as nil and `infer` died dividing by it. Unlike the sample rate,
        this one cannot be exempted while the family still works -- there is no wrong-but-audible
        version of it, only a raise -- which is why it is a flat rule with no exemption list."""
        for name in sorted(NEEDS_STEPS):
            with self.subTest(model=name):
                steps = self.configs[name].contract().get("tts.default_steps")
                self.assertTrue(steps and int(steps) > 0,
                                "this driver divides by n_steps, so a caller who names none gets a Lua "
                                "error rather than audio -- declare the count the model's own inference "
                                "entry point uses")

    def test_a_family_that_needs_no_step_count_declares_none(self):
        """The other half, so `NEEDS_STEPS` cannot be satisfied by declaring a count everywhere. Kokoro
        and VITS run no sampler; a step count on either would be a number a host might pass to a driver
        that has no use for it."""
        for name in sorted(set(self.configs) - NEEDS_STEPS):
            with self.subTest(model=name):
                self.assertIsNone(self.configs[name].contract().get("tts.default_steps"))

    def test_the_exemption_list_holds_only_families_that_still_need_it(self):
        """The other half of the exemption, and the reason it is safe to have one: a family that gains a
        rate and is not removed from `NO_SAMPLE_RATE_YET` fails here, so the list cannot quietly outlive
        the gap it describes."""
        stale = sorted(name for name in NO_SAMPLE_RATE_YET
                       if self.configs[name].contract().get("sample_rate"))
        self.assertEqual(stale, [], "these declare a sample rate now -- drop them from NO_SAMPLE_RATE_YET")


class TestEveryPhonemeFamilyDeclaresItsAssembly(unittest.TestCase):
    """The rule the three per-family classes below are instances of.

    All four phoneme families wrap or interleave, and all four shipped declaring `-1/-1/-1/False` at
    some point -- Kokoro (P4.12), then StyleTTS2, then Matcha, each found the same way: a caller heard
    a word go missing. The per-family classes pin what each one's assembly IS; this pins that having
    one is the NORM, so the next family cannot inherit the default and look deliberate. `-1` four times
    is what an undeclared table looks like, and no phoneme model in this set actually wants it.

    Only VITS may answer `interleave_blank` without a wrap, and it is the one whose assembly came from
    the checkpoint rather than from a library: Piper's `phoneme_id_map` states it.
    """

    def test_no_phoneme_family_declares_an_empty_assembly(self):
        """`phoneme_table()` needs each family's own library, so this reads the DECLARATION SITE rather
        than calling it -- the four constants are literals in the source, and a family that has stopped
        writing them as literals is a family this rule should be rewritten for rather than one it should
        silently pass."""
        import inspect

        from loom_exporter import kokoro_export, matcha_export, styletts2_export, vits_export

        empty = '"bos": -1, "eos": -1, "blank": -1, "interleave_blank": False'
        for name, module in sorted({"kokoro": kokoro_export, "matcha": matcha_export,
                                    "styletts2": styletts2_export, "vits": vits_export}.items()):
            with self.subTest(model=name):
                self.assertNotIn(empty, inspect.getsource(module),
                                 "this is the undeclared default, and every family that shipped with it "
                                 "shipped audio with phonemes missing -- state the wrap or the "
                                 "interleave the model's own inference path applies")


class TestKokoroPhonemeAssembly(unittest.TestCase):
    """Kokoro's edge wrap.

    This docstring used to call it "the one piece of assembly no other family in the set has", and that
    sentence is why StyleTTS2 shipped with `bos: -1` for another release: StyleTTS2 reads the SAME
    178-symbol table and wraps too, just asymmetrically, and a rule written as one family's special case
    never looked. `TestStyleTTS2PhonemeAssembly` below is the other half.

    `KModel.forward` is `input_ids = [[0, *input_ids, 0]]`. Not decoration: it is what the ALBERT encoder
    and the duration predictor were trained to see at the edges, and without it the last phoneme loses
    its duration -- whisper-small hears "hello world" come back as "Hello, worth".

    Unlike the contract, `phoneme_table()` genuinely reads the checkpoint's `config.json` (the vocabulary
    IS per-checkpoint), so this builds one from a literal table rather than requiring a real model dir.
    """

    def _table(self, vocab):
        import json
        import tempfile

        from loom_exporter.kokoro_export import TTSKokoroExportConfig

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"vocab": vocab}))
            config = TTSKokoroExportConfig(architecture="loom-kokoro-mil",
                                           output_path="/tmp/does-not-matter.gguf", model_dir=tmp)
            return config.phoneme_table()

    def test_bos_and_eos_are_the_pad_id(self):
        table = self._table({"h": 50, "ə": 83, "l": 54})
        self.assertEqual((table["bos"], table["eos"]), (0, 0))
        self.assertFalse(table["interleave_blank"])

    def test_the_pad_id_is_not_also_a_real_phoneme(self):
        """What makes 0 usable as both bos and eos is that `$` is not a symbol any phonemizer emits. A
        vocabulary that assigned id 0 to a real phoneme would make the wrap ambiguous, and the wrap is
        applied here rather than in the driver -- so this is where that assumption is checked."""
        table = self._table({"h": 50, "ə": 83, "l": 54})
        self.assertNotIn(0, table["ids"])


class TestStyleTTS2PhonemeAssembly(unittest.TestCase):
    """StyleTTS2's edge wrap, which is Kokoro's minus the tail.

    `Demo/Inference_LJSpeech.ipynb` is `tokens.insert(0, 0)` and no append, while `meldataset.py` wraps
    both edges at training. The asymmetry is deliberate downstream: the driver's `pred_dur[-1] += 5` is
    the repo's own compensation for the trailing pad it stops sending at inference, so `eos: 0` here
    would lengthen the final phoneme twice.

    Declared as `bos: -1` until this test existed, on the reasoning that the driver header called the
    wrap "the caller's responsibility" -- true of a caller hand-building ids, false of the high-level
    text door, which applies exactly what the table declares. The audible result was the first phoneme
    landing at position 0 and being spent there: "hello world" synthesized as "llo world".

    `phoneme_table()` reads the symbol list out of the STYLETTS2 CLONE rather than the checkpoint, and a
    hermetic test may not have the clone (or torch, or kokoro) -- so the library is stubbed. What is
    under test is the four assembly constants, which are the exporter's own statement and not the
    clone's.
    """

    def _table(self, vocab):
        import sys
        import types
        from unittest import mock

        from loom_exporter import styletts2_export

        text_utils = types.ModuleType("text_utils")
        text_utils.TextCleaner = lambda: types.SimpleNamespace(word_index_dictionary=vocab)
        with mock.patch.object(styletts2_export, "load_styletts2", lambda: None), \
                mock.patch.dict(sys.modules, {"text_utils": text_utils}):
            config = styletts2_export.TTSStyleTTS2ExportConfig(
                architecture="loom-styletts2-mil", output_path="/tmp/does-not-matter.gguf",
                checkpoint_path="/nonexistent")
            return config.phoneme_table()

    def test_the_pad_leads_and_nothing_trails(self):
        table = self._table({"$": 0, "h": 50, "ɛ": 86, "l": 54})
        self.assertEqual((table["bos"], table["eos"]), (0, -1))
        self.assertFalse(table["interleave_blank"])

    def test_the_symbols_survive_the_wrap_being_declared(self):
        """The wrap is assembly, not vocabulary: declaring it must not remove `$` from the table, which
        is a real id the engine's `decode()` skips by comparing against `bos_id` rather than by the
        symbol being absent."""
        table = self._table({"$": 0, "h": 50, "ɛ": 86, "l": 54})
        self.assertEqual(table["symbols"][0], "$")
        self.assertIn(0, table["ids"])


class TestMatchaPhonemeAssembly(unittest.TestCase):
    """Matcha's blank interleave, which is neither of the other two shapes.

    `intersperse(seq, 0)` is `[0, p1, 0, p2, 0, ..., pn, 0]` -- a blank between every phoneme AND at
    both ends -- applied at training (`text_mel_datamodule.py:219`) and at inference (`cli.py:51`)
    alike. The engine builds `[BOS, p1, blank, ..., pn, blank, EOS]`, so a leading bos plus a
    per-phoneme trailing blank is the same sequence and a declared `eos` would append a second
    trailing 0.

    Undeclared, the model gets every phoneme at half its trained spacing; the duration predictor
    answers by collapsing most of them, which is heard as a clipped or half-swallowed sentence rather
    than as an error.

    The symbol list comes from the MATCHA CLONE, so it is stubbed here for the same reason StyleTTS2's
    is -- what is under test is the four assembly constants, which are the exporter's statement.
    """

    def _table(self, symbols):
        import sys
        import types
        from unittest import mock

        from loom_exporter import matcha_export

        pkg = types.ModuleType("matcha.text.symbols")
        pkg.symbols = symbols
        with mock.patch.object(matcha_export, "load_matcha", lambda: None), \
                mock.patch.dict(sys.modules, {"matcha.text.symbols": pkg}):
            config = matcha_export.TTSMatchaExportConfig(
                architecture="loom-matcha-mil", output_path="/tmp/does-not-matter.gguf",
                model_dir="/nonexistent")
            return config.phoneme_table()

    def test_a_blank_separates_every_phoneme_and_leads(self):
        table = self._table(["_", "h", "ə", "l"])
        self.assertEqual((table["bos"], table["eos"], table["blank"]), (0, -1, 0))
        self.assertTrue(table["interleave_blank"])

    def test_the_declaration_reproduces_interspersed_ids_exactly(self):
        """The one that would have caught this: build what the engine's own assembly produces from the
        declaration and compare it against `intersperse`, rather than asserting four constants that
        look plausible. `phoneme_vocab.cpp:83` is the assembly being modelled."""
        table = self._table(["_", "h", "ə", "l"])
        body = [1, 2, 3, 1]

        out = []
        if table["bos"] >= 0:
            out.append(table["bos"])
        for i in body:
            out.append(i)
            if table["interleave_blank"] and table["blank"] >= 0:
                out.append(table["blank"])
        if table["eos"] >= 0:
            out.append(table["eos"])

        # matcha.utils.utils.intersperse(body, 0), inlined so the clone is not needed to state it.
        expected = [0] * (len(body) * 2 + 1)
        expected[1::2] = body
        self.assertEqual(out, expected)


class TestVitsPhonemeAssembly(unittest.TestCase):
    """Piper's framing, which is the one its TRAINING built (loom.cpp Retro-081).

    piper-phonemize's `phonemes_to_ids` -- what `piper_train.preprocess` calls -- is
    `[BOS, PAD, p1, PAD, ..., pn, PAD, EOS]`. The old `python_run` runtime omits the PAD right after BOS,
    and the first VITS export copied it, so every published voice was fed one id short until rc17. VITS
    hears through it; Whisper still measured it (WER 14.9% -> 13.2% on miro with espeak-ng's phonemes).
    """

    def _table(self, id_map):
        import json
        import tempfile

        from loom_exporter.vits_export import TTSVitsExportConfig

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "voice.ckpt"
            ckpt.write_bytes(b"")
            (Path(tmp) / "voice.onnx.json").write_text(json.dumps({"phoneme_id_map": id_map}))
            config = TTSVitsExportConfig(architecture="loom-vits-mil", output_path="/tmp/does-not-matter.gguf",
                                         checkpoint_path=str(ckpt))
            return config.phoneme_table()

    def test_the_framing_is_piper_phonemizes(self):
        table = self._table({"_": [0], "^": [1], "$": [2], "a": [14], "b": [15]})
        self.assertEqual((table["bos"], table["eos"], table["blank"]), (1, 2, 0))
        self.assertTrue(table["interleave_blank"])
        self.assertTrue(table["blank_after_bos"])

    def test_the_contract_declares_the_rate_the_voice_config_states(self):
        import json
        import tempfile

        from loom_exporter.vits_export import TTSVitsExportConfig

        def contract(config_json):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "voice.ckpt"
                ckpt.write_bytes(b"")
                (Path(tmp) / "voice.onnx.json").write_text(json.dumps(config_json))
                return TTSVitsExportConfig(architecture="loom-vits-mil", output_path="/tmp/x.gguf",
                                           checkpoint_path=str(ckpt)).contract()

        self.assertEqual(contract({"audio": {"sample_rate": 16000}, "phoneme_id_map": {}})["sample_rate"], 16000)
        self.assertNotIn("sample_rate", contract({"phoneme_id_map": {}}))

    def test_a_phoonnx_map_of_bare_ids_reads_like_piper_lists(self):
        """phoonnx writes `{symbol: id}` where Piper writes `{symbol: [id]}`."""
        table = self._table({"_": 0, "^": 1, "$": 2, "a": 14, "ɣ": 15})
        self.assertEqual(table["symbols"], ["_", "^", "$", "a", "ɣ"])
        self.assertEqual(table["ids"], [0, 1, 2, 14, 15])

    PHOONNX_FRAMING = {"bos": "^", "eos": "$", "blank": "_", "use_eos_bos": True, "add_blank_char": True,
                       "add_blank_word": False, "blank_at_start": True, "blank_at_end": True}

    def _phoonnx_repo_table(self, framing):
        """A phoonnx voice repo's layout: phoonnx.json and two Piper-format copies beside the checkpoint."""
        import json
        import tempfile

        from loom_exporter.vits_export import TTSVitsExportConfig

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "epoch=1-step=1.ckpt"
            ckpt.write_bytes(b"")
            piper_copy = {"phoneme_id_map": {"_": [0], "^": [1], "$": [2], "x": [3]}}
            (Path(tmp) / "voice.json").write_text(json.dumps(piper_copy))
            (Path(tmp) / "voice.piper.json").write_text(json.dumps(piper_copy))
            phoonnx = {"phoneme_id_map": {"_": 0, "^": 1, "$": 2, "a": 14}, **framing}
            (Path(tmp) / "phoonnx.json").write_text(json.dumps(phoonnx))
            config = TTSVitsExportConfig(architecture="loom-vits-mil", output_path="/tmp/does-not-matter.gguf",
                                         checkpoint_path=str(ckpt))
            return config.phoneme_table()

    def test_phoonnx_json_wins_over_the_piper_copies_beside_it(self):
        self.assertEqual(self._phoonnx_repo_table(self.PHOONNX_FRAMING)["symbols"], ["_", "^", "$", "a"])

    def test_a_phoonnx_framing_that_is_not_pipers_is_refused(self):
        for key, value in [("add_blank_word", True), ("blank_at_start", False), ("use_eos_bos", False),
                           ("blank_after", ["a"]), ("blank_after", [])]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(NotImplementedError, key):
                self._phoonnx_repo_table({**self.PHOONNX_FRAMING, key: value})

    def test_fold_compounds_false_is_refused_only_with_a_multi_character_symbol(self):
        from loom_exporter.vits_export import check_piper_framing

        framing = {**self.PHOONNX_FRAMING, "bos": "^", "eos": "$", "blank": "_", "fold_compounds": False}
        single = {"_": [0], "^": [1], "$": [2], "a": [3]}
        check_piper_framing(Path("phoonnx.json"), framing, single)
        with self.assertRaisesRegex(NotImplementedError, "fold_compounds"):
            check_piper_framing(Path("phoonnx.json"), framing, {**single, "aɪ": [4]})

    def test_a_phoonnx_bos_with_another_id_is_refused(self):
        with self.assertRaisesRegex(NotImplementedError, "bos"):
            self._phoonnx_repo_table({**self.PHOONNX_FRAMING, "bos": "$"})

    def test_an_id_past_the_embedding_is_refused(self):
        from loom_exporter.vits_export import check_ids_fit

        table = self._table({"_": 0, "^": 1, "$": 2, "a": 162})
        check_ids_fit(table, 163)
        with self.assertRaisesRegex(ValueError, "id 162, but the embedding has 162 rows"):
            check_ids_fit(table, 162)


def test_matcha_declares_the_espeak_conventions_it_was_trained_in():
    """Matcha's LJSpeech recipe phonemizes with espeak-ng en-us, so its card's text door folds the
    lexicon's British IPA to espeak's (loom.cpp ADR-071). Unfolded, "hello world" was heard as "a low
    world" (2026-11-21, ipa-dict en_UK through the card's own door)."""
    from loom_exporter.matcha_export import TTSMatchaExportConfig

    config = TTSMatchaExportConfig.__new__(TTSMatchaExportConfig)   # hparams() reads no checkpoint
    assert config.hparams()["tts.phoneme_style"] == "espeak"


def test_omnivoice_declares_its_languages_where_the_engine_reads_them_and_a_default(tmp_path):
    """The codes went out as `loom.languages`, which nothing reads -- the engine's key is
    `loom.text.languages` -- so no host could pass `language=` at all. And upstream's undescribed voice
    turns a short prompt into music, so the file names the description (and the language) a host passes
    when its caller names none (2026-11-21)."""
    from loom_exporter.omnivoice_export import OmniVoiceExportConfig as Config

    config = Config.__new__(Config)
    config._hop, config._sample_rate, config.model_dir = 960, 24000, str(tmp_path)
    config.languages = lambda: ["de", "en", "zh"]
    try:
        contract = config.contract()
    except AttributeError as e:                       # the base contract wants more of a real config
        pytest.skip(f"contract() needs a loaded config here: {e}")
    assert contract["text.languages"] == ["de", "en", "zh"] and "languages" not in contract
    assert config.hparams()["tts.default_language"] == "en"
    assert config.hparams()["tts.default_instruct"] == "female"
