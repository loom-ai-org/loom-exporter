"""ModernBERT masked language models (loom.cpp ADR-151), and the two things the Ettin DECODERS needed from
the generic causal-LM path. Every model here is a real, randomly initialised one from a tiny config.

What can go wrong without an error is the local attention band: below `local_attention // 2` tokens a banded
mask and a full one are the same mask, so a file with no band at all passes any short check. The tiny
configs use a half window of 4, so twelve tokens are enough to see it.
"""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("coremltools")

from loom_exporter.causal_lm_export import LMCausalModelExportConfig
from loom_exporter.decomposition import Flattened
from loom_exporter.masked_lm_export import (
    MaskedLMExportConfig,
    _EncoderWrapper,
    _HeadWrapper,
    _is_modernbert_masked_lm,
    measure_mask_row,
)
from loom_exporter.registry import default_registry

_PIECES = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
_SHAPE = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
              global_attn_every_n_layers=3, local_attention=8, max_position_embeddings=64, pad_token_id=3,
              cls_token_id=1, bos_token_id=1, sep_token_id=2, eos_token_id=2, decoder_bias=True,
              norm_bias=False)


def _write_tokenizer(out: Path, *, sep: bool = True) -> int:
    """A byte-level BPE with ModernBERT's framing and its `lstrip` [MASK]. Returns the vocabulary size."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {piece: i for i, piece in enumerate(_PIECES + alphabet)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(p, lstrip=p == "[MASK]", special=True) for p in _PIECES])
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]" if sep else "[CLS] $A",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "cls_token": "[CLS]",
        "sep_token": "[SEP]", "pad_token": "[PAD]", "mask_token": "[MASK]"}))
    return len(vocab)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    from transformers import ModernBertConfig, ModernBertForMaskedLM

    out = tmp_path_factory.mktemp("tiny-modernbert")
    vocab_size = _write_tokenizer(out)
    torch.manual_seed(0)
    ModernBertForMaskedLM(ModernBertConfig(vocab_size=vocab_size, **_SHAPE)).save_pretrained(out)
    return out


def _export(checkpoint: Path, out: Path, **kwargs) -> dict:
    from gguf import GGUFReader

    config = MaskedLMExportConfig(output_path=str(out), model_dir=str(checkpoint), **kwargs)
    config.task = "fill-mask"
    config.export()
    reader = GGUFReader(str(out))
    fields = {k: f.contents() for k, f in reader.fields.items()}
    for name in ("encoder", "mlm_head"):
        fields[name] = json.loads(fields[f"model.graph_topology.{name}"])
    fields["tensors"] = {t.name: [int(n) for n in t.shape] for t in reader.tensors}
    return fields


# -- detection -------------------------------------------------------------------------------------------

def _hf_dir(path: Path, **config) -> Path:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_only_a_modernbert_masked_lm_is_claimed(tmp_path):
    mlm = _hf_dir(tmp_path / "a", model_type="modernbert", architectures=["ModernBertForMaskedLM"])
    assert default_registry().detect(mlm).name == "modernbert-masked-lm"
    assert default_registry().detect(mlm).task == "fill-mask"
    # The decoder half of the same suite is the generic causal LM's.
    decoder = _hf_dir(tmp_path / "b", model_type="modernbert-decoder",
                      architectures=["ModernBertDecoderForCausalLM"])
    assert not _is_modernbert_masked_lm(decoder)
    assert default_registry().detect(decoder).name == "hf-causal-lm"
    # Another masked LM has a head and masks this module does not build.
    assert not _is_modernbert_masked_lm(
        _hf_dir(tmp_path / "c", model_type="bert", architectures=["BertForMaskedLM"]))
    assert not _is_modernbert_masked_lm(tmp_path / "nothing-here")


# -- the rewritten encoder -------------------------------------------------------------------------------

def test_the_rewrite_is_the_model_past_its_window(checkpoint):
    """Against the untouched model, at lengths on both sides of the half window (4) and far past it."""
    from transformers import ModernBertForMaskedLM

    reference = ModernBertForMaskedLM.from_pretrained(checkpoint, attn_implementation="eager").eval()
    config = MaskedLMExportConfig(output_path="unused", model_dir=str(checkpoint))
    model = config.load_model()
    encoder = _EncoderWrapper(model.model, model.config.local_attention)
    for n in (1, 4, 5, 6, 40):
        tokens = (torch.arange(n) * 7 + 5).remainder(200).view(1, -1)
        with torch.no_grad():
            want = reference(input_ids=tokens).logits
            got = _HeadWrapper(model)(encoder(tokens, torch.arange(n)))
        assert (got - want).abs().max() < 1e-4, n


def test_a_wrong_band_is_refused_at_load(checkpoint, monkeypatch):
    """`load_model`'s own check can fail: one token too wide, which no length up to the window shows."""
    original = _EncoderWrapper.__init__
    monkeypatch.setattr(_EncoderWrapper, "__init__",
                        lambda self, base, local: original(self, base, local + 2))
    config = MaskedLMExportConfig(output_path="unused", model_dir=str(checkpoint))
    with pytest.raises(ValueError, match="the rewritten encoder differs"):
        config.load_model()


# -- which row answers for a mask ------------------------------------------------------------------------

class _Words:
    """A tokenizer of whole words, framed `[CLS] ... [SEP]` (ids 1 and 2)."""

    def __init__(self):
        self.ids = {}

    def __call__(self, text):
        return {"input_ids": [1] + [self.ids.setdefault(w, 5 + len(self.ids)) for w in text.split()] + [2]}


@pytest.mark.parametrize("offset,expected", [(0, 0), (1, -1), (None, 0)])
def test_the_row_that_predicts_a_mask_is_measured(offset, expected):
    """A model that knows the sentences and answers `offset` rows early; `None` knows nothing.

    Ettin's `enc-from-dec` checkpoints answer one row early and nothing in their config says so. A model
    with no preference has to be read at the mask."""
    from loom_exporter.masked_lm_export import _PROBE_SENTENCES

    tokenizer = _Words()
    truths = [torch.tensor(tokenizer(s)["input_ids"]) for s in _PROBE_SENTENCES]

    def logits_of(ids):
        logits = torch.zeros(len(ids), 200)
        if offset is not None:
            truth = next(t for t in truths if len(t) == len(ids) and int((t != ids).sum()) == 1)
            rows = torch.arange(len(ids) - offset)
            logits[rows, truth[rows + offset]] = 10.0
        return logits

    assert measure_mask_row(logits_of, tokenizer, mask_id=4) == expected


def test_the_measured_row_reaches_the_driver(checkpoint, tmp_path, monkeypatch):
    import loom_exporter.masked_lm_export as module

    assert "local MASK_ROW = 0" in _export(checkpoint, tmp_path / "a.gguf")["model.driver_script"]
    monkeypatch.setattr(module, "measure_mask_row", lambda *args: -1)
    assert "local MASK_ROW = -1" in _export(checkpoint, tmp_path / "b.gguf")["model.driver_script"]


# -- the file --------------------------------------------------------------------------------------------

def test_the_exported_file(checkpoint, tmp_path):
    fields = _export(checkpoint, tmp_path / "a.gguf", seq_len=11)
    assert {i["name"]: i["shape"] for i in fields["encoder"]["inputs"]} == {
        "tokens": ["n_tokens", "1"], "position_ids": ["n_tokens"]}
    attention = [n for n in fields["encoder"]["nodes"] if n["op"] == "ATTENTION"]
    assert len(attention) == 4 and not any(n["attrs"]["kv_cache"] for n in attention)
    # Layers 0 and 3 are global, 1 and 2 local: two masks, each shared by its own pair.
    masks = [n["inputs"][3] for n in attention]
    assert masks[0] == masks[3] and masks[1] == masks[2] and masks[0] != masks[1]

    assert fields["loom.task"] == "fill-mask"
    assert (fields["loom.input.kind"], fields["loom.output.kind"]) == ("text", "class")
    assert fields["loom.output.granularity"] == "mask"
    # The second interface: the entry point and the width of its rows.
    assert fields["loom.entry_points"] == ["infer", "embed"]
    assert fields["loom.output.embedding_dim"] == 32

    assert fields["tokenizer.ggml.mask_token_id"] == 4
    assert fields["tokenizer.ggml.lstrip_token_ids"] == [4]
    assert fields["tokenizer.ggml.bos_token_id"] == 1 and fields["tokenizer.ggml.add_bos_token"]
    assert fields["tokenizer.ggml.seperator_token_id"] == 2 and fields["tokenizer.ggml.add_sep_token"]
    assert "local MASK_ID = 4" in fields["model.driver_script"]
    # The output matrix is the embedding table: one tensor of that shape, not two.
    vocab = len(fields["tokenizer.ggml.tokens"])
    assert [32, vocab] in fields["tensors"].values()
    assert sum(shape == [32, vocab] for shape in fields["tensors"].values()) == 1


def test_the_traced_length_does_not_reach_the_graph(checkpoint, tmp_path):
    a = _export(checkpoint, tmp_path / "a.gguf", seq_len=11)
    b = _export(checkpoint, tmp_path / "b.gguf", seq_len=23)
    assert a["encoder"] == b["encoder"] and a["mlm_head"] == b["mlm_head"]
    assert a["model.driver_script"] == b["model.driver_script"]


def test_a_tokenizer_framed_otherwise_is_refused(checkpoint, tmp_path):
    import shutil

    other = tmp_path / "no-sep"
    shutil.copytree(checkpoint, other)
    _write_tokenizer(other, sep=False)
    config = MaskedLMExportConfig(output_path="unused", model_dir=str(other))
    with pytest.raises(ValueError, match=r"not \[CLS\] a \[SEP\]"):
        config.load_model()


def test_a_range_past_the_checkpoints_positions_is_refused(checkpoint, tmp_path):
    config = MaskedLMExportConfig(output_path="unused", model_dir=str(checkpoint), max_seq_len=65)
    with pytest.raises(ValueError, match="64 positions"):
        config.phases()


# -- the decoders ----------------------------------------------------------------------------------------

def test_a_window_the_config_class_derives_reaches_the_causal_lm(tmp_path):
    """`config.json` says `local_attention: 8` and no `sliding_window`; transformers' config class halves it.
    Read raw, the export had no window on any layer."""
    from transformers import ModernBertDecoderConfig, ModernBertDecoderForCausalLM

    out = tmp_path / "tiny-decoder"
    out.mkdir()
    ModernBertDecoderForCausalLM(ModernBertDecoderConfig(vocab_size=300, **_SHAPE)).save_pretrained(out)
    raw = json.loads((out / "config.json").read_text())
    for key in ("sliding_window", "layer_types"):
        raw.pop(key, None)
    raw["local_attention"] = _SHAPE["local_attention"]  # the class reads it and does not save it back
    (out / "config.json").write_text(json.dumps(raw))

    config = LMCausalModelExportConfig(output_path="unused", decomposition=Flattened(), model_dir=str(out))
    config.load_model()
    assert config._attention_windows() == [0, 4, 4, 0]
