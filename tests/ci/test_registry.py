"""Unit tests for `registry.py`'s `TaskRegistry` and every family's recognizers (BACKLOG.md P3.2, P4.0.1)
-- pure structural detection, no real checkpoints, no torch/coremltools tracing. Synthetic fixtures (a
fake HF dir with a `config.json`, fake `.nemo` archives with a synthetic `model_config.yaml`, fake torch
zip archives holding a real pickle of the shape each TTS checkpoint has) reproduce every shape `detect()`
has to tell apart, the same "fake module, real check" philosophy `test_nemo_asr_export.py` already uses
for `EncoderOutput.validate`.

The TTS fixtures are deliberately built from `pickle.dumps` of plain dicts rather than `torch.save` of
real modules: what `checkpoint_probe` reads is the pickle's own opcode stream, so a plain pickle in a zip
named `data.pkl` is the same thing to it as a 300MB checkpoint, and the fixture stays readable as a
statement of what each family's checkpoint structurally IS.
"""
import json
import pickle
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from loom_exporter.paths import CONVERTERS, driver_dir
from loom_exporter.registry import ModelRecognizer, TaskRegistry, TaskRegistryEntry  # noqa: E402
from loom_exporter.export_config import LoomExportConfig  # noqa: E402
from loom_exporter.tasks import known_tasks, task_spec  # noqa: E402
from loom_exporter.checkpoint_probe import probe_torch_checkpoint, read_json  # noqa: E402
from loom_exporter.causal_lm_export import (  # noqa: E402
    _build_hf_causal_lm,
    _is_hf_causal_lm,
    _is_qwen3,
)
from loom_exporter.nemo_asr_export import (  # noqa: E402
    _is_citrinet,
    _is_conformer_ctc,
    _is_parakeet_rnnt,
    _is_parakeet_tdt,
)


def _make_hf_dir(tmp_path: Path, model_type: str, architectures=None, name: str = None) -> Path:
    """`architectures` mirrors what a real HF `config.json` carries; omitted by default so the pre-P4.0.4
    fixtures keep testing exactly what they tested before (a `model_type`-only directory), which is also
    the shape P4.0.4's generic recognizer must NOT claim."""
    d = tmp_path / (name or model_type)
    d.mkdir()
    config = {"model_type": model_type}
    if architectures is not None:
        config["architectures"] = architectures
    (d / "config.json").write_text(json.dumps(config))
    return d


def _make_torch_zip(path: Path, payload) -> Path:
    """A minimal stand-in for a `torch.save` output: a zip archive whose only member is `data.pkl`.
    `payload` is either an object to pickle or raw pickle bytes (for shapes a plain `pickle.dumps`
    can't produce, e.g. a GLOBAL naming a class whose package isn't installed here)."""
    raw = payload if isinstance(payload, bytes) else pickle.dumps(payload, protocol=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", raw)
    return path


# Each family's real checkpoint structure, reduced to the keys `detect()` actually claims -- see the
# corresponding `_is_*` docstring for what was probed off the real file to arrive at each one.
def _lightning(state_dict: dict, version: str = "2.0.8") -> dict:
    return {"epoch": 9, "global_step": 1000, "pytorch-lightning_version": version, "state_dict": state_dict}


MATCHA_CKPT = _lightning({"mel_mean": 0.0, "mel_std": 1.0, "encoder.emb.weight": 0.0})
VITS_CKPT = _lightning({"model_g.enc_p.emb.weight": 0.0, "model_d.convs.0.weight": 0.0}, version="1.9.5")
# Kokoro and StyleTTS2 both: component name -> state dict, no version marker, no config. StyleTTS2 adds
# the `net` wrapper and the training-time components Kokoro's inference release strips.
KOKORO_CKPT = {"bert": {"module.embeddings.word_embeddings.weight": 0.0}, "bert_encoder": {},
               "predictor": {}, "decoder": {}, "text_encoder": {}}
STYLETTS2_CKPT = {"net": {**KOKORO_CKPT, "diffusion": {}, "mpd": {}, "msd": {}, "wd": {},
                          "predictor_encoder": {}, "style_encoder": {}}}
# A fully-pickled `nn.Module`: the pickle names the class it would reconstruct. Written as raw opcodes
# (protocol 2 GLOBAL) since the real `supertonic_tts` package isn't importable in a unit test.
SUPERTONIC_PT_BYTES = (
    b"\x80\x02csupertonic_tts.models.modules.text_to_latent_encoding.encoders\nTTLTextEncoder\n."
)


def _make_nemo_archive(tmp_path: Path, name: str, config: dict) -> Path:
    yaml_path = tmp_path / f"{name}_config.yaml"
    import yaml
    yaml_path.write_text(yaml.safe_dump(config))
    nemo_path = tmp_path / f"{name}.nemo"
    with tarfile.open(nemo_path, "w") as t:
        t.add(yaml_path, arcname="./model_config.yaml")
    return nemo_path


CTC_CONFIG = {"target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE"}
CANARY_CONFIG = {
    "target": "nemo.collections.asr.models.aed_multitask_models.EncDecMultiTaskModel",
    "prompt_format": "canary2",
}
CITRINET_CONFIG = {
    "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
    "encoder": {"_target_": "nemo.collections.asr.modules.ConvASREncoder"},
}
TDT_CONFIG = {
    "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "model_defaults": {"enc_hidden": 1024, "tdt_durations": [0, 1, 2, 3, 4], "num_tdt_durations": 5},
}
RNNT_CONFIG = {
    "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "model_defaults": {"enc_hidden": 1024},
}


# -- causal-LM recognizer -----------------------------------------------------------------------------

def test_is_qwen3_matches_a_real_shaped_config(tmp_path):
    assert _is_qwen3(_make_hf_dir(tmp_path, "qwen3"))


def test_is_qwen3_rejects_a_different_model_type(tmp_path):
    assert not _is_qwen3(_make_hf_dir(tmp_path, "lfm2"))


def test_is_qwen3_rejects_a_directory_with_no_config(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert not _is_qwen3(d)


def test_is_qwen3_rejects_a_plain_file(tmp_path):
    f = tmp_path / "not_a_dir"
    f.write_text("x")
    assert not _is_qwen3(f)


# -- the generic causal-LM recognizer (BACKLOG.md P4.0.4) ---------------------------------------------

def test_the_generic_recognizer_claims_an_unregistered_causal_lm(tmp_path):
    """The point of the whole step: a Llama-shaped directory, which no recognizer claimed before."""
    assert _is_hf_causal_lm(_make_hf_dir(tmp_path, "llama", ["LlamaForCausalLM"]))


def test_the_generic_recognizer_needs_a_for_causal_lm_architecture(tmp_path):
    """`model_type` alone would claim every HF directory on disk. These three sit beside the causal LMs
    on this machine, and claiming any of them would break another family's detection."""
    assert not _is_hf_causal_lm(_make_hf_dir(tmp_path, "whisper", ["WhisperForConditionalGeneration"]))
    assert not _is_hf_causal_lm(_make_hf_dir(tmp_path, "parakeet_ctc", ["ParakeetForCTC"]))
    assert not _is_hf_causal_lm(_make_hf_dir(tmp_path, "gigaam"))  # a real config with no architectures


def test_the_generic_recognizer_needs_a_model_type(tmp_path):
    """`model_type` is what `load_model` turns into `general.architecture`; without one the export would
    fail after detection rather than during it."""
    d = tmp_path / "no_model_type"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    assert not _is_hf_causal_lm(d)


def test_the_generic_recognizer_survives_a_malformed_config(tmp_path):
    """`detect()` runs against unidentified paths by construction, so a broken `config.json` must be a
    "no", not a traceback."""
    for content, name in ((b"{not json", "broken"), (b"[1, 2]", "not_an_object")):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_bytes(content)
        assert not _is_hf_causal_lm(d)
    d = tmp_path / "wrong_arch_type"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "x", "architectures": "LlamaForCausalLM"}))
    assert not _is_hf_causal_lm(d)


def test_a_llama_dir_resolves_through_the_registry_to_the_generic_recognizer(tmp_path):
    from loom_exporter.registry import default_registry

    path = _make_hf_dir(tmp_path, "llama", ["LlamaForCausalLM"])
    rec = default_registry().detect(path)
    assert rec.name == "hf-causal-lm"


def test_qwen3_still_resolves_to_its_own_recognizer_not_the_generic_one(tmp_path):
    """A real Qwen3 config declares `Qwen3ForCausalLM`, so the generic recognizer matches it too --
    A.3's specific-beats-fallback tiering is the only reason this still resolves to `qwen3`."""
    from loom_exporter.registry import default_registry

    path = _make_hf_dir(tmp_path, "qwen3", ["Qwen3ForCausalLM"])
    assert _is_hf_causal_lm(path), "the fixture must be one the generic recognizer really claims"
    assert default_registry().detect(path).name == "qwen3"


def test_lfm2_still_raises_its_two_way_ambiguity(tmp_path):
    """Monolithic vs. modular is a caller decision; the generic recognizer must not silently resolve it
    by becoming a third match."""
    from loom_exporter.registry import default_registry

    path = _make_hf_dir(tmp_path, "lfm2", ["Lfm2ForCausalLM"])
    with pytest.raises(ValueError, match="matched more than one recognizer") as excinfo:
        default_registry().detect(path)
    assert "lfm2-monolithic" in str(excinfo.value) and "lfm2-modular" in str(excinfo.value)
    assert "hf-causal-lm" not in str(excinfo.value)


def test_the_generic_build_config_infers_everything_it_can(tmp_path):
    """`architecture`/`tokenizer_pre` left None on purpose -- resolved from the checkpoint's own
    `model_type` in `load_model` and from the tokenizer's own hash in `_write_tokenizer`. If these ever
    stop being None, adding a model stops being free again."""
    from loom_exporter.causal_lm_export import LMCausalModelExportConfig
    from loom_exporter.decomposition import Flattened

    path = _make_hf_dir(tmp_path, "llama", ["LlamaForCausalLM"])
    config = _build_hf_causal_lm(path, "out.gguf")
    assert isinstance(config, LMCausalModelExportConfig)
    assert config.architecture is None and config.tokenizer_pre is None
    assert config.tokenizer_family is None and config.model_dir == str(path)
    assert isinstance(config.decomposition, Flattened)


def test_a_model_type_override_reaches_the_built_config(tmp_path, monkeypatch):
    """The table is empty today (see its comment for why that is a finding, not an omission); this is
    the mechanism working, so the first real exception does not have to prove the wiring too."""
    from loom_exporter import causal_lm_export

    monkeypatch.setitem(causal_lm_export._MODEL_TYPE_OVERRIDES, "llama", {"tokenizer_pre": "llama3"})
    path = _make_hf_dir(tmp_path, "llama", ["LlamaForCausalLM"])
    assert _build_hf_causal_lm(path, "out.gguf").tokenizer_pre == "llama3"


def test_the_generic_recognizer_does_not_claim_the_other_families_fixtures(tmp_path):
    """`TaskRegistry.detect` runs every recognizer against every path, so a fallback that over-claims
    breaks the four other families rather than just itself."""
    paths = [_make_nemo_archive(tmp_path, "ctc", CTC_CONFIG)] + list(_all_tts_fixtures(tmp_path).values())
    for path in paths:
        assert not _is_hf_causal_lm(path), f"the generic causal-LM recognizer claimed {path.name}"


# -- NeMo ASR encoder recognizers ---------------------------------------------------------------------

def test_is_conformer_ctc_matches_ctc_target(tmp_path):
    path = _make_nemo_archive(tmp_path, "ctc", CTC_CONFIG)
    assert _is_conformer_ctc(path)
    assert not _is_parakeet_tdt(path)
    assert not _is_parakeet_rnnt(path)


def test_citrinet_shares_conformer_ctcs_target_and_is_told_apart_by_its_encoder(tmp_path):
    """Both restore through `EncDecCTCModelBPE`; Citrinet's encoder is a `ConvASREncoder` (1-D Jasper
    blocks), and that is the discriminator. A config with no encoder target stays Conformer-CTC's."""
    citrinet = _make_nemo_archive(tmp_path, "citrinet", CITRINET_CONFIG)
    conformer = _make_nemo_archive(tmp_path, "conformer", {
        **CTC_CONFIG, "encoder": {"_target_": "nemo.collections.asr.modules.ConformerEncoder"}})
    assert _is_citrinet(citrinet) and not _is_conformer_ctc(citrinet)
    assert _is_conformer_ctc(conformer) and not _is_citrinet(conformer)
    assert not _is_citrinet(_make_nemo_archive(tmp_path, "ctc", CTC_CONFIG))


def test_a_wpe_nemo_archive_yields_its_wordpiece_table_and_a_bpe_one_its_proto(tmp_path):
    """Citrinet-256-ls is `tokenizer.type: wpe`: its archive holds a BERT `vocab.txt` and no proto. A
    SentencePiece archive holds a `<hash>_vocab.txt` TOO (the proto's listing), so the proto must win
    there and the WordPiece branch must be taken only on `wpe`."""
    from loom_exporter.nemo_asr_export import extract_nemo_tokenizer_dir
    from loom_exporter.tokenizer_detect import detect_vocab_family

    def archive(name, config, members):
        path = _make_nemo_archive(tmp_path, name, config)
        with tarfile.open(path, "a") as t:
            for arcname, data in members.items():
                src = tmp_path / f"{name}_{arcname.strip('./')}"
                src.write_bytes(data)
                t.add(src, arcname=arcname)
        return str(path)

    vocab = b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n'\na\nb\n##a\n"
    wpe = Path(extract_nemo_tokenizer_dir(archive(
        "wpe", {**CITRINET_CONFIG, "tokenizer": {"type": "wpe"}}, {"./vocab.txt": vocab})))
    assert (wpe / "vocab.txt").read_bytes() == vocab and not (wpe / "tokenizer.model").exists()
    assert detect_vocab_family(str(wpe)) == "wordpiece"
    assert json.loads((wpe / "special_tokens_map.json").read_text())["unk_token"] == "[UNK]"
    assert json.loads((wpe / "tokenizer_config.json").read_text()) == {"do_lower_case": False}

    bpe = Path(extract_nemo_tokenizer_dir(archive(
        "bpe", {**CITRINET_CONFIG, "tokenizer": {"type": "bpe"}},
        {"./abc_tokenizer.model": b"proto", "./abc_vocab.txt": vocab})))
    assert (bpe / "tokenizer.model").read_bytes() == b"proto" and not (bpe / "vocab.txt").exists()

    # A bpe archive with no proto has no tokenizer this can read: None, never its `vocab.txt`.
    assert extract_nemo_tokenizer_dir(archive(
        "noproto", {**CITRINET_CONFIG, "tokenizer": {"type": "bpe"}}, {"./abc_vocab.txt": vocab})) is None


def test_canary_is_claimed_by_its_prompt_format_and_by_nothing_else(tmp_path):
    """`EncDecMultiTaskModel` with the `canary2` prompt. The first Canary spells its prompt `canary`, a
    different token row the driver does not build, so it is not claimed rather than mis-prompted."""
    from loom_exporter.canary_export import _is_canary

    canary = _make_nemo_archive(tmp_path, "canary", CANARY_CONFIG)
    canary_v1 = _make_nemo_archive(tmp_path, "canary_v1", {**CANARY_CONFIG, "prompt_format": "canary"})
    assert _is_canary(canary) and not _is_canary(canary_v1)
    for detect in (_is_conformer_ctc, _is_citrinet, _is_parakeet_tdt, _is_parakeet_rnnt):
        assert not detect(canary)
    assert not _is_canary(_make_nemo_archive(tmp_path, "ctc", CTC_CONFIG))


def test_tdt_and_rnnt_share_a_target_but_are_told_apart_by_model_defaults(tmp_path):
    """The headline case this recognizer pair exists for: both restore through the identical
    EncDecRNNTBPEModel class, so `target` alone can't disambiguate them (confirmed against the real
    checkpoints) -- `model_defaults.tdt_durations` is the real discriminator."""
    tdt_path = _make_nemo_archive(tmp_path, "tdt", TDT_CONFIG)
    rnnt_path = _make_nemo_archive(tmp_path, "rnnt", RNNT_CONFIG)

    assert _is_parakeet_tdt(tdt_path)
    assert not _is_parakeet_rnnt(tdt_path)
    assert not _is_conformer_ctc(tdt_path)

    assert _is_parakeet_rnnt(rnnt_path)
    assert not _is_parakeet_tdt(rnnt_path)
    assert not _is_conformer_ctc(rnnt_path)


def test_nemo_recognizers_reject_non_nemo_paths(tmp_path):
    d = tmp_path / "some_dir"
    d.mkdir()
    assert not _is_conformer_ctc(d)
    assert not _is_parakeet_tdt(d)
    assert not _is_parakeet_rnnt(d)


# -- GigaAM: the same task, a different loader (BACKLOG.md P4.2) --------------------------------------
#
# The `.nemo` recognizers above probe a tarball's `model_config.yaml`; this one probes an HF directory's
# `config.json`. Same task, same family template, nothing shared between the two detections -- which is
# the loader/template split stated in the one place a reader can see both.


def _make_gigaam_dir(tmp_path: Path, model_class: str = "rnnt", name: str = "gigaam") -> Path:
    """A GigaAM v3 checkpoint directory, config-wise: `model_type` at the top and the head's own
    `model_class` buried in the nested `cfg.model.cfg` block the real one carries."""
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "model_type": "gigaam",
        "auto_map": {"AutoModel": "modeling_gigaam.GigaAMModel"},
        "cfg": {"model": {"cfg": {"model_class": model_class, "sample_rate": 16000}}},
    }))
    return d


def test_gigaam_rnnt_is_matched_by_its_own_head(tmp_path):
    from loom_exporter.gigaam_export import _is_gigaam_rnnt

    assert _is_gigaam_rnnt(_make_gigaam_dir(tmp_path))


def test_a_gigaam_ctc_variant_is_not_claimed_by_the_transducer_recognizer(tmp_path):
    """The five variants do not share an export: `ctc`/`e2e_ctc` are family 1's `Flattened` shape and
    this config is the `MultiPhase` transducer one. Nothing here has ever run against a CTC GigaAM
    checkpoint, so it fails detection -- naming the candidates -- rather than being exported by a path
    that would produce an artifact whose driver decodes a head the model does not have."""
    from loom_exporter.gigaam_export import _is_gigaam_rnnt
    from loom_exporter.registry import default_registry

    ctc_dir = _make_gigaam_dir(tmp_path, model_class="ctc", name="gigaam_ctc")
    assert not _is_gigaam_rnnt(ctc_dir)
    with pytest.raises(ValueError, match="no registered recognizer matched"):
        default_registry().detect(ctc_dir)


def test_gigaam_rejects_other_families_hf_directories(tmp_path):
    """Including the one it is most likely to be confused with: `hf-causal-lm`'s generic fallback also
    reads `config.json`, and a `model_type` alone is not a GigaAM."""
    from loom_exporter.gigaam_export import _is_gigaam_rnnt

    assert not _is_gigaam_rnnt(_make_hf_dir(tmp_path, "qwen3"))
    assert not _is_gigaam_rnnt(_make_hf_dir(tmp_path, "whisper", ["WhisperForConditionalGeneration"]))
    assert not _is_gigaam_rnnt(tmp_path / "does_not_exist")


def test_gigaam_survives_a_malformed_or_shallow_config(tmp_path):
    """`detect()` runs against unidentified paths by construction, so every way the nested block can be
    absent has to be an answer rather than a traceback."""
    from loom_exporter.gigaam_export import _is_gigaam_rnnt

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{not json")
    assert not _is_gigaam_rnnt(broken)

    shallow = tmp_path / "shallow"
    shallow.mkdir()
    (shallow / "config.json").write_text(json.dumps({"model_type": "gigaam"}))
    assert not _is_gigaam_rnnt(shallow)


def test_default_registry_detects_a_synthetic_gigaam_dir(tmp_path):
    from loom_exporter.registry import default_registry

    assert default_registry().detect(_make_gigaam_dir(tmp_path)).name == "gigaam-rnnt"


# -- checkpoint_probe, the shared primitive under every TTS recognizer (BACKLOG.md P4.0.1) -------------

def test_probe_reads_globals_and_strings_without_unpickling(tmp_path):
    path = _make_torch_zip(tmp_path / "m.pt", SUPERTONIC_PT_BYTES)
    probe = probe_torch_checkpoint(path)
    assert probe is not None
    assert any(ref.startswith("supertonic_tts.") for ref in probe.globals)
    assert probe.globals == {
        "supertonic_tts.models.modules.text_to_latent_encoding.encoders.TTLTextEncoder"
    }


def test_probe_handles_protocol_4_stack_global(tmp_path):
    """Protocol <= 3 emits one GLOBAL with both names; protocol 4 pushes module and class separately and
    joins them with STACK_GLOBAL. Both must produce the same `module.Class` string, since which protocol
    a checkpoint was written with is not something a recognizer should have to know."""
    import collections

    path = _make_torch_zip(tmp_path / "p4.pt", pickle.dumps(collections.OrderedDict, protocol=4))
    probe = probe_torch_checkpoint(path)
    assert probe is not None and "collections.OrderedDict" in probe.globals


def test_probe_collects_nested_dict_keys_as_strings(tmp_path):
    path = _make_torch_zip(tmp_path / "l.ckpt", MATCHA_CKPT)
    probe = probe_torch_checkpoint(path)
    # A top-level key and a key one level down inside `state_dict` are both visible -- the recognizers
    # rely on exactly that (`pytorch-lightning_version` is top level, `mel_mean` is not).
    assert {"pytorch-lightning_version", "state_dict", "mel_mean"}.issubset(probe.strings)


@pytest.mark.parametrize("make", [
    lambda p: p / "does_not_exist.pt",
    lambda p: (p / "a_dir").mkdir() or (p / "a_dir"),
    lambda p: _write(p / "plain.txt", b"not a zip at all"),
    lambda p: _empty_zip(p / "no_data_pkl.zip"),
])
def test_probe_returns_none_for_anything_that_is_not_a_torch_checkpoint(tmp_path, make):
    """`detect()` runs against whatever the user typed, so the probe answers None rather than raising
    for a missing path, a directory, a non-zip file, and a zip with no `data.pkl` (what a `.nemo` tar
    and Matcha's own non-zip `generator_v1` HiFi-GAN checkpoint both look like here)."""
    assert probe_torch_checkpoint(make(tmp_path)) is None


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _empty_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/version", "3")
    return path


def test_probe_survives_a_truncated_pickle(tmp_path):
    """A partial read is still sound: every consumer asks whether something IS present."""
    path = _make_torch_zip(tmp_path / "cut.pt", SUPERTONIC_PT_BYTES[:-10])
    probe = probe_torch_checkpoint(path)
    assert probe is not None


def test_read_json_returns_none_rather_than_raising(tmp_path):
    assert read_json(tmp_path / "missing.json") is None
    assert read_json(_write(tmp_path / "bad.json", b"{not json")) is None
    assert read_json(_write(tmp_path / "list.json", b"[1, 2]")) is None
    assert read_json(_write(tmp_path / "ok.json", b'{"a": 1}')) == {"a": 1}


# -- TTS family recognizers (BACKLOG.md P4.0.1) --------------------------------------------------------

def _make_kokoro_dir(tmp_path: Path) -> Path:
    d = tmp_path / "kokoro_model"
    d.mkdir()
    _make_torch_zip(d / "kokoro-v1_0.pth", KOKORO_CKPT)
    (d / "config.json").write_text(json.dumps({
        "istftnet": {"upsample_rates": [10, 6]}, "plbert": {"num_hidden_layers": 12},
        "n_token": 178, "style_dim": 128, "vocab": {"a": 1}, "n_mels": 80,
    }))
    return d


def _make_matcha_dir(tmp_path: Path) -> Path:
    d = tmp_path / "matcha_ckpt"
    d.mkdir()
    _make_torch_zip(d / "matcha_ljspeech.ckpt", MATCHA_CKPT)
    (d / "generator_v1").write_bytes(b"\x80\x02}q\x00.")  # real HiFi-GAN file: a raw pickle, not a zip
    return d


def _make_supertonic_dir(tmp_path: Path) -> Path:
    d = tmp_path / "pt"
    d.mkdir()
    for name in ("duration_predictor.pt", "text_encoder.pt", "vector_estimator.pt", "vocoder.pt"):
        _make_torch_zip(d / name, SUPERTONIC_PT_BYTES)
    return d


def _tts_detectors():
    from loom_exporter.kokoro_export import _is_kokoro
    from loom_exporter.matcha_export import _is_matcha
    from loom_exporter.styletts2_export import _is_styletts2
    from loom_exporter.supertonic_export import _is_supertonic
    from loom_exporter.vits_export import _is_vits

    return {"kokoro": _is_kokoro, "matcha": _is_matcha, "styletts2": _is_styletts2,
            "supertonic": _is_supertonic, "vits": _is_vits}


def _all_tts_fixtures(tmp_path: Path) -> dict:
    return {
        "kokoro": _make_kokoro_dir(tmp_path),
        "matcha": _make_matcha_dir(tmp_path),
        "supertonic": _make_supertonic_dir(tmp_path),
        "vits": _make_torch_zip(tmp_path / "piper.ckpt", VITS_CKPT),
        "styletts2": _make_torch_zip(tmp_path / "epoch_2nd_00100.pth", STYLETTS2_CKPT),
    }


def test_every_tts_recognizer_matches_its_own_fixture_and_no_other(tmp_path):
    """The whole point of P4.0.1: five families, five checkpoints, one match each. Two near-collisions
    are the reason this is a full cross-product rather than five independent asserts -- Matcha/VITS are
    both Lightning `.ckpt`s, and Kokoro/StyleTTS2 are both component-dict `.pth`s from the same model
    lineage."""
    detectors = _tts_detectors()
    fixtures = _all_tts_fixtures(tmp_path)
    for family, detect in detectors.items():
        matched = {name for name, path in fixtures.items() if detect(path)}
        assert matched == {family}, f"_is_{family} matched {matched or 'nothing'}"


def test_matcha_and_vits_are_told_apart_by_state_dict_keys_not_by_the_lightning_marker(tmp_path):
    """Recorded because P4.0.1 originally proposed the Lightning signature itself as Matcha's
    discriminator; probing the real checkpoints showed piper-VITS declares the identical marker."""
    detectors = _tts_detectors()
    both = {"pytorch-lightning_version", "state_dict"}
    for name, payload in (("matcha", MATCHA_CKPT), ("vits", VITS_CKPT)):
        path = _make_torch_zip(tmp_path / f"{name}.ckpt", payload)
        assert both.issubset(probe_torch_checkpoint(path).strings)
    # Same marker, opposite answers.
    vits_ckpt = _make_torch_zip(tmp_path / "v.ckpt", VITS_CKPT)
    assert detectors["vits"](vits_ckpt) and not detectors["matcha"](vits_ckpt)


def test_kokoro_needs_its_checkpoint_beside_its_config(tmp_path):
    """The config alone is not enough: StyleTTS2 loads this same `config.json` for the shared iSTFTNet
    decoder, so a directory holding only it is not a Kokoro export target."""
    detect = _tts_detectors()["kokoro"]
    d = _make_kokoro_dir(tmp_path)
    assert detect(d)

    (d / "kokoro-v1_0.pth").unlink()
    assert not detect(d)


def test_matcha_needs_both_checkpoints(tmp_path):
    detect = _tts_detectors()["matcha"]
    d = _make_matcha_dir(tmp_path)
    assert detect(d)

    (d / "generator_v1").unlink()
    assert not detect(d), "the HiFi-GAN vocoder half is required by phases(), so it is required here"


def test_supertonic_needs_all_four_checkpoints(tmp_path):
    detect = _tts_detectors()["supertonic"]
    d = _make_supertonic_dir(tmp_path)
    assert detect(d)

    (d / "vector_estimator.pt").unlink()
    assert not detect(d)


def test_supertonic_rejects_a_directory_of_plain_state_dicts(tmp_path):
    """Filenames alone would accept this; the `supertonic_tts.`-rooted class reference is what makes the
    check structural."""
    detect = _tts_detectors()["supertonic"]
    d = tmp_path / "impostor"
    d.mkdir()
    for name in ("duration_predictor.pt", "text_encoder.pt", "vector_estimator.pt", "vocoder.pt"):
        _make_torch_zip(d / name, {"weight": 0.0})
    assert not detect(d)


def test_tts_recognizers_reject_the_other_families_paths(tmp_path):
    """No TTS recognizer may claim an HF causal-LM directory or a `.nemo` archive -- `TaskRegistry.detect`
    runs every recognizer against every path, so a false positive here breaks an unrelated family."""
    others = [_make_hf_dir(tmp_path, "qwen3"), _make_nemo_archive(tmp_path, "ctc", CTC_CONFIG)]
    for family, detect in _tts_detectors().items():
        for path in others:
            assert not detect(path), f"_is_{family} claimed {path.name}"


# -- TaskRegistry itself, independent of any real family -----------------------------------------------

# A toy family, registered into a FRESH `TaskRegistry` under a canonical task whose base is just
# `LoomExportConfig` -- which keeps these tests independent of any real family while still going
# through P4.0.4's vocabulary and config-class checks, as a real caller does.
#
# This used to be `text-to-codes` on the stronger ground that no real family claimed it. Family 10
# claimed it, and the weaker property is the one that actually mattered: the registry under test is
# built empty, so what the DEFAULT registry holds for this name is irrelevant. What must still hold is
# that the task's base class does not reject `_ToyConfig`, and `automatic-speech-recognition` is the
# task whose base is deliberately the root -- see `tasks.py`, which argues that at length.
TOY_TASK = "automatic-speech-recognition"


@dataclass(kw_only=True)
class _ToyConfig(LoomExportConfig):
    pass


def _toy_recognizer(name: str, matches=None, fallback: bool = False) -> ModelRecognizer:
    """`matches` defaults to "the path is named after me"; pass a predicate for a recognizer that claims
    a whole class of paths (what a real `fallback=True` recognizer does)."""
    detect = matches if matches is not None else (lambda p: p.name == name)
    return ModelRecognizer(
        name=name, detect=detect, build_config=lambda p, o: (name, o), fallback=fallback,
    )


def _toy_registry() -> TaskRegistry:
    registry = TaskRegistry()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK,
        config_class=_ToyConfig,
        recognizers=[_toy_recognizer("a"), _toy_recognizer("b")],
    ))
    return registry


def test_registering_an_unknown_task_raises_naming_the_vocabulary():
    """P4.0.4: task names are a closed, checked list. Before it, any string registered -- so a typo
    silently created a task nothing would ever detect against."""
    registry = TaskRegistry()
    with pytest.raises(ValueError, match="unknown task 'txt-generation'") as excinfo:
        registry.register(TaskRegistryEntry(task="txt-generation", config_class=_ToyConfig))
    for name in known_tasks():
        assert name in str(excinfo.value), f"the error must name the whole vocabulary, missing {name}"


def test_registering_a_subclass_of_the_tasks_base_config_is_allowed():
    """The check is `issubclass`, not identity -- `TTSFlowMatchingModelExportConfig` really is a subclass
    of the `text-to-speech` base, so Matcha/Supertonic share one task with Kokoro/VITS/StyleTTS2."""
    class _ToySubConfig(_ToyConfig):
        pass

    registry = _toy_registry()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK, config_class=_ToySubConfig, recognizers=[_toy_recognizer("c")],
    ))
    assert registry.get(TOY_TASK, "c").name == "c"


def test_registering_an_unrelated_config_class_raises():
    """A family registered under a task whose export shape it does not build is a real bug, and the one
    the identity check used to catch."""
    registry = _toy_registry()
    with pytest.raises(ValueError, match="does not build"):
        registry.register(TaskRegistryEntry(task=TOY_TASK, config_class=str))


def test_the_real_tts_flow_matching_config_registers_under_the_tts_task():
    """The concrete case the relaxed check exists for, against the real classes rather than toys: today
    these are two tasks that A.2 merges, and both halves must pass the same base-class check."""
    from loom_exporter.multi_phase_export import (
        BaseMultiPhaseModelExportConfig,
        TTSFlowMatchingModelExportConfig,
    )

    registry = TaskRegistry()
    for config_class in (BaseMultiPhaseModelExportConfig, TTSFlowMatchingModelExportConfig):
        registry.register(TaskRegistryEntry(task="text-to-speech", config_class=config_class))
    assert issubclass(TTSFlowMatchingModelExportConfig, task_spec("text-to-speech").base_config_class())


def test_registering_the_same_task_twice_extends_recognizers():
    registry = _toy_registry()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK, config_class=_ToyConfig, recognizers=[_toy_recognizer("c")],
    ))
    assert {r.name for r in registry._entries[TOY_TASK].recognizers} == {"a", "b", "c"}
    assert registry.get(TOY_TASK, "c").name == "c"


def test_detect_finds_the_one_real_match(tmp_path):
    registry = _toy_registry()
    rec = registry.detect(tmp_path / "a")
    assert rec.name == "a"


def test_detect_raises_naming_candidates_on_no_match(tmp_path):
    registry = _toy_registry()
    with pytest.raises(ValueError, match=rf"{TOY_TASK}/a.*{TOY_TASK}/b|no registered recognizer matched"):
        registry.detect(tmp_path / "neither")


def test_detect_raises_on_ambiguous_match(tmp_path):
    registry = _toy_registry()
    registry._entries[TOY_TASK].recognizers.append(
        ModelRecognizer(name="a2", detect=lambda p: p.name == "a", build_config=lambda p, o: ("a2", o))
    )
    with pytest.raises(ValueError, match="matched more than one recognizer"):
        registry.detect(tmp_path / "a")


def test_detect_can_be_restricted_to_one_task(tmp_path):
    registry = _toy_registry()
    with pytest.raises(ValueError, match="unknown task"):
        registry.detect(tmp_path / "a", task="not-a-task")


# -- specific beats fallback (P4.0.4, A.3) -------------------------------------------------------------

def _registry_with_fallback() -> TaskRegistry:
    """`a` and `b` claim their own path; `generic` claims everything -- the shape a real generic
    recognizer has, since "any HF dir with a `*ForCausalLM` architecture" also matches Qwen3's."""
    registry = _toy_registry()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK, config_class=_ToyConfig,
        recognizers=[_toy_recognizer("generic", matches=lambda p: True, fallback=True)],
    ))
    return registry


def test_a_specific_match_wins_over_a_fallback(tmp_path):
    """The whole reason `fallback` exists: without it, A.4's generic causal-LM recognizer would make
    every Qwen3 and LFM2 detection ambiguous, since it matches them too."""
    assert _registry_with_fallback().detect(tmp_path / "a").name == "a"


def test_a_fallback_resolves_when_nothing_specific_matched(tmp_path):
    assert _registry_with_fallback().detect(tmp_path / "unclaimed").name == "generic"


def test_two_specific_matches_still_raise_even_though_a_fallback_matched_too(tmp_path):
    """LFM2's deliberate two-way ambiguity (monolithic vs. modular is a caller decision, not a
    checkpoint property) must survive the tiering -- a fallback must never silently break the tie."""
    registry = _registry_with_fallback()
    registry._entries[TOY_TASK].recognizers.append(_toy_recognizer("a2", matches=lambda p: p.name == "a"))
    with pytest.raises(ValueError, match="matched more than one recognizer") as excinfo:
        registry.detect(tmp_path / "a")
    assert "generic" not in str(excinfo.value), "the raise must name the tied specifics, not the fallback"


def test_two_matching_fallbacks_are_ambiguous_too(tmp_path):
    registry = _registry_with_fallback()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK, config_class=_ToyConfig,
        recognizers=[_toy_recognizer("generic2", matches=lambda p: True, fallback=True)],
    ))
    with pytest.raises(ValueError, match="matched more than one recognizer"):
        registry.detect(tmp_path / "unclaimed")


def test_no_match_names_fallbacks_as_such(tmp_path):
    """A failure should show which candidates were generic; a caller reading it otherwise cannot tell
    why a recognizer that "claims everything" did not claim their checkpoint."""
    registry = _toy_registry()
    registry.register(TaskRegistryEntry(
        task=TOY_TASK, config_class=_ToyConfig,
        recognizers=[_toy_recognizer("generic", matches=lambda p: False, fallback=True)],
    ))
    with pytest.raises(ValueError, match=r"generic \(fallback\)"):
        registry.detect(tmp_path / "neither")


def test_recognizers_are_specific_by_default():
    """`fallback` defaults to False, so every recognizer written before A.3 keeps its exact semantics
    and a new family author has to opt in deliberately."""
    assert not _toy_recognizer("x").fallback


def test_every_recognizer_naming_one_concrete_model_is_specific():
    """A recognizer named after a single model must never be a fallback -- it would stop claiming its
    own checkpoint the moment anything generic matched too. (A.4 adds one genuinely generic recognizer;
    this check is what keeps that from spreading.)"""
    from loom_exporter.registry import default_registry

    per_model = {
        "qwen3", "lfm2-monolithic", "lfm2-modular", "conformer-ctc", "parakeet-tdt", "parakeet-rnnt",
        "kokoro", "matcha", "styletts2", "supertonic", "vits",
    }
    found = set()
    for entry in default_registry()._entries.values():
        for rec in entry.recognizers:
            if rec.name in per_model:
                found.add(rec.name)
                assert not rec.fallback, f"{entry.task}/{rec.name} became a fallback unintentionally"
    assert found == per_model, f"recognizers missing from the registry: {per_model - found}"


# -- the task vocabulary itself (P4.0.4) ---------------------------------------------------------------

def test_the_vocabulary_is_the_ten_canonical_names():
    # Ten since the masked language models (`fill-mask`, loom.cpp ADR-151); nine since family 13 (P5): `audio-classification` (per clip or per frame -- the granularity is the
    # contract's, not a task's) and `audio-embedding`.
    assert known_tasks() == [
        "audio-classification", "audio-codec", "audio-embedding", "automatic-speech-recognition",
        "fill-mask", "text-generation", "text-to-codes", "text-to-speech", "text2text-generation",
        "token-classification",
    ]


def test_every_declared_base_config_resolves_and_is_a_loom_export_config():
    """The base classes are named as import-path strings to avoid an import cycle, so nothing else would
    catch a typo or a rename in one of them."""
    for name in known_tasks():
        base = task_spec(name).base_config_class()
        assert isinstance(base, type) and issubclass(base, LoomExportConfig), name


def test_both_reserved_names_were_claimed_by_the_families_that_arrived():
    """The reservation mechanism has now run its full course TWICE, which is it working rather than
    the exception to it.

    `audio-codec` was declared before family 11 existed and is now its task; `text-to-codes` was
    declared before family 10 existed and is now Dia's. The two compose -- `text2codes` then
    `codes2speech` -- and naming the second before it existed is precisely what stopped the family
    that arrived from inventing a competing spelling for the thing the first one consumes."""
    from loom_exporter.registry import default_registry
    from loom_exporter.audio_codec_export import AudioCodecExportConfig
    from loom_exporter.multi_phase_export import BaseMultiPhaseModelExportConfig

    entries = default_registry()._entries
    assert not task_spec("audio-codec").reserved
    # The ROOT base class, since the task's two export shapes (one traced graph for DAC/SNAC, three
    # phases and a host-side loop for EnCodec, whose decoder has an LSTM) share no narrower one --
    # the same answer `automatic-speech-recognition` gives above, for the same reason.
    assert task_spec("audio-codec").base_config_class() is LoomExportConfig
    assert issubclass(AudioCodecExportConfig, LoomExportConfig)
    assert "audio-codec" in entries

    assert not task_spec("text-to-codes").reserved
    assert task_spec("text-to-codes").base_config_class() is BaseMultiPhaseModelExportConfig
    assert "text-to-codes" in entries


def test_a_declared_but_unclaimed_task_says_so_rather_than_unknown():
    """A task name in the vocabulary with no family behind it is a different error from a typo --
    conflating them sends the caller looking for a misspelling that isn't there.

    Exercised against an EMPTY registry rather than the default one, because no canonical name is
    currently unclaimed. That is the honest way to keep this path covered: the branch is a property of
    `TaskRegistry`, not of which names happen to be spoken for this month."""
    registry = TaskRegistry()
    with pytest.raises(ValueError, match="declared but no family is registered against it yet"):
        registry.get("audio-codec", "whatever")
    with pytest.raises(ValueError, match="declared but no family is registered against it yet"):
        registry.detect(Path("/nonexistent"), task="audio-codec")


def test_no_task_is_reserved_today():
    """One at a time, deliberately -- and right now, none.

    A reserved name is a promise about the NEXT family, and a list of them is a roadmap pretending to
    be a vocabulary. Both promises have been kept (`audio-codec` by family 11, `text-to-codes` by
    family 10), and the families actually next in line -- a second codec decoder, CNN+CTC and SANM
    encoders -- all fit tasks that already exist. So there is nothing to reserve, and reserving
    something anyway to keep this count at one would be the roadmap-as-vocabulary this guards against.
    """
    assert [n for n in known_tasks() if task_spec(n).reserved] == []


def test_get_returns_the_named_recognizer():
    registry = _toy_registry()
    rec = registry.get(TOY_TASK, "b")
    assert rec.name == "b"


def test_get_raises_on_unknown_model():
    registry = _toy_registry()
    with pytest.raises(ValueError, match="unknown model"):
        registry.get(TOY_TASK, "nonexistent")


def test_get_raises_on_unknown_task():
    registry = _toy_registry()
    with pytest.raises(ValueError, match="unknown task"):
        registry.get("nonexistent-task", "a")


# -- the real default registry, structurally -------------------------------------------------------------

def test_default_registry_registers_the_two_p32_tasks():
    from loom_exporter.registry import default_registry
    from loom_exporter.causal_lm_export import LMCausalModelExportConfig
    from loom_exporter.nemo_asr_export import ASRNemoEncoderExportConfig

    registry = default_registry()
    causal_lm = registry.get("text-generation", "qwen3")
    assert causal_lm.name == "qwen3"
    for model in ("conformer-ctc", "parakeet-tdt", "parakeet-rnnt"):
        rec = registry.get("automatic-speech-recognition", model)
        assert rec.name == model
    # Sanity: config_class stored per task matches the family's own base class.
    assert registry._entries["text-generation"].config_class is LMCausalModelExportConfig
    assert registry._entries["automatic-speech-recognition"].config_class is ASRNemoEncoderExportConfig


def test_every_registered_task_is_canonical():
    """The whole point of P4.0.4's vocabulary: after A.2 there is no spelling in the registry that
    `tasks.py` does not declare, and no family left on a name that describes a decomposition or a
    loader library."""
    from loom_exporter.registry import default_registry

    registry = default_registry()
    assert set(registry._entries) <= set(known_tasks())
    assert sorted(registry._entries) == [
        "audio-classification", "audio-codec", "audio-embedding", "automatic-speech-recognition",
        "fill-mask", "text-generation", "text-to-codes", "text-to-speech", "text2text-generation",
        "token-classification",
    ]


def test_the_tts_families_share_one_task():
    """`tts-multi-phase` + `tts-flow-matching` were one task whose members differ by a field, ever since
    P4.0.3 made decomposition a field. Flow-matching models register their `TTSFlowMatchingModelExportConfig`
    subclass under the same `text-to-speech` task as the plain multi-phase ones.

    Six since family 9's third leaf: `f5-tts` declares neither base class -- it is a plain
    `BaseMultiPhaseModelExportConfig` whose sampler is a `FlowMatchingSpec` with guidance -- which is
    exactly the point that the task is one and the decomposition is a field. Seven since the fourth
    leaf, Chatterbox, which is the same shape with an AR token LM in front of the sampler. Eight since
    the fifth, Pocket-TTS, whose AR loop carries latents and has no ODE sampler at all. Nine since the
    sixth, VoxCPM2, whose loop carries latents too and integrates each patch in its own driver. Eleven
    since the eighth, Voxtral-TTS, whose loop carries CODE frames and integrates each frame's acoustic
    half in one graph (CosyVoice3, the seventh, is the tenth). Twelve since family 9b's SpeechT5, whose
    loop carries MEL frames and has no sampler at all. Thirteen since Soprano, whose loop carries the
    LM's hidden rows to a vocoder. Fourteen since LFM2.5-Audio's speaking door, a second task over the
    same directory as its speech-to-text one. Sixteen since sanoTTS's two lines, piperlite and nano, whose
    packages are told apart by their files (a manifest, or a C runtime's offset header). Seventeen since
    Vocetta2, the nano line re-trained and shipped as torch state_dicts. Twenty since Vaniq-Edge, an
    upstream-VITS directory (its own recognizer, beside a fallback for every such directory), and
    AuroraTTS-100K, whose BiGRU and DSP synthesizer are its own family. Twenty-two since OmniVoice, a
    masked-diffusion LM over a codec (ADR-131), and tiny-voca, a source-filter head with no vocoder
    (ADR-133). Twenty-three since Paradee, Kokoro's modules distilled with a source-filter head (ADR-135).
    Twenty-four since kale-tts, Paradee's head behind Kokoro's predictor and an Ettin text side (ADR-142)."""
    from loom_exporter.registry import default_registry

    registry = default_registry()
    names = {rec.name for rec in registry._entries["text-to-speech"].recognizers}
    assert names == {"kokoro", "styletts2", "vits", "matcha", "supertonic", "f5-tts", "chatterbox",
                     "pocket-tts", "voxcpm2", "cosyvoice3", "voxtral-tts", "speecht5", "soprano",
                     "lfm2.5-audio-tts", "sanotts", "sanotts-nano", "vocetta2", "vaniq-edge",
                     "vits-upstream", "auroratts", "omnivoice", "tiny-voca", "paradee", "kale-tts"}
    for model in names:
        assert registry.get("text-to-speech", model).name == model


def test_the_pre_p404_task_spellings_are_gone():
    """No backwards-compatible aliases (A.2): the old names must fail like any other typo, naming the
    vocabulary that replaced them."""
    from loom_exporter.registry import default_registry

    registry = default_registry()
    for old in ("causal-lm", "nemo-asr-encoder", "tts-multi-phase", "tts-flow-matching"):
        with pytest.raises(ValueError, match="unknown task"):
            registry.get(old, "kokoro")
        with pytest.raises(ValueError, match="unknown task"):
            task_spec(old)


def test_default_registry_detects_a_synthetic_qwen3_dir(tmp_path):
    from loom_exporter.registry import default_registry

    registry = default_registry()
    rec = registry.detect(_make_hf_dir(tmp_path, "qwen3"))
    assert rec.name == "qwen3"


def test_default_registry_detects_synthetic_nemo_archives(tmp_path):
    from loom_exporter.registry import default_registry

    registry = default_registry()
    assert registry.detect(_make_nemo_archive(tmp_path, "ctc", CTC_CONFIG)).name == "conformer-ctc"
    assert registry.detect(_make_nemo_archive(tmp_path, "tdt", TDT_CONFIG)).name == "parakeet-tdt"
    assert registry.detect(_make_nemo_archive(tmp_path, "rnnt", RNNT_CONFIG)).name == "parakeet-rnnt"


def test_default_registry_detects_every_tts_family_end_to_end(tmp_path):
    """P4.0.1's acceptance shape: `loom-export <path> -o out.gguf` with no `--task`/`--model` resolves
    all five TTS families through the same registry as the causal-LM and NeMo ones -- against the whole
    registry, not just each family's own recognizer, so an ambiguity introduced by any other family
    fails here."""
    from loom_exporter.registry import default_registry

    registry = default_registry()
    for family, path in _all_tts_fixtures(tmp_path).items():
        assert registry.detect(path).name == family
