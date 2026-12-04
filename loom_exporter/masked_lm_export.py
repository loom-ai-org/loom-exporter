"""ModernBERT masked language models (Ettin's encoders): `text` with [MASK]s in, the likeliest tokens for
each mask out, and the encoder's rows as embeddings through a second entry point (loom.cpp ADR-151).

**Two graphs, not one.** `encoder` is `tokens, position_ids -> hidden`; `mlm_head` is `hidden -> logits`.
Both answers need the first, only fill-mask needs the second, and it needs it on the masked rows alone:
the head is hidden x 50368, so running it over every token of a 100-token sentence for one mask is 99 rows
of the widest matmul in the file thrown away. The output matrix is the embedding table (tied), and the
writer stores it once.

**The encoder is transformers', with two parts replaced**, both because the original does not trace with
a dynamic length, and both checked against the original model in `load_model`, not assumed:

* **The masks.** `_update_attention_mask` builds the local layers' band from `torch.arange(mask.shape[2])`,
  which a trace records as the traced length's constant. `_EncoderWrapper` builds the same band from
  `position_ids`, a graph input: attend where `|i - j| <= local_attention // 2`.
* **The attention.** The original projects Q, K and V with one matrix and splits a 5-D tensor
  `[b, heads, 3, n, dim]`; ggml has four dimensions. `_SplitAttention` holds the three thirds of the same
  matrix as three projections, the layout the ModernBERT decoder uses. One matmul becomes three over the
  same weights, and the fused attention op reads them.

**Which row answers for a mask is measured, not assumed** (`measure_mask_row`). Ettin's encoders retrained
from decoders (`ettin-enc-from-dec-*`) kept the decoder's one-token offset: the row BEFORE a mask predicts
the masked word, and the mask's own row predicts the word after it. Read at the mask, as transformers'
fill-mask pipeline does, "The capital of France is [MASK]." is filled with "." at 0.9996. Nothing in the
config says so. The graph is the same either way; only the driver's `MASK_ROW` differs.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn

from .export_config import LoomExportConfig
from .multi_phase_export import BaseMultiPhaseModelExportConfig, ExportPhase
from .spec_protocol import Unchecked


#: Ordinary sentences whose words `measure_mask_row` masks one at a time.
_PROBE_SENTENCES = (
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "She opened the door, walked into the kitchen and put the kettle on the stove.",
    "Water boils at one hundred degrees and freezes at zero degrees.",
    "The children played in the garden until it started to rain.",
)


def measure_mask_row(logits_of, tokenizer, mask_id: int) -> int:
    """0 when the row at a mask predicts the masked word, -1 when the row before it does.

    `logits_of(ids [n]) -> [n, vocab]`. Every word of `_PROBE_SENTENCES` is masked in turn, and the mean log
    probability of the right word is taken at both rows. Measured on Ettin 17M: -1.2 against -17.9 for the
    encoder, -16.6 against -1.3 for the encoder made from a decoder. A model with no preference (a random
    one, or one that does not know English) is read at the mask, like every other masked LM: the row before
    has to win by a whole nat.
    """
    total, count = np.zeros(2), 0
    for sentence in _PROBE_SENTENCES:
        ids = torch.tensor(tokenizer(sentence)["input_ids"])
        for position in range(1, len(ids) - 1):
            masked = ids.clone()
            masked[position] = mask_id
            with torch.no_grad():
                logp = logits_of(masked).log_softmax(-1)
            total += [float(logp[position, ids[position]]), float(logp[position - 1, ids[position]])]
            count += 1
    at_mask, before = total / count
    row = -1 if before > at_mask + 1.0 else 0
    print(f"  masked words are predicted {'one row before the mask' if row else 'at the mask'} "
          f"(mean log probability {at_mask:.2f} at it, {before:.2f} before it)")
    return row


class _SplitAttention(nn.Module):
    """`ModernBertAttention` with its one QKV projection split into three. See the module docstring."""

    def __init__(self, attn):
        super().__init__()
        width, heads = attn.all_head_size, attn.num_heads
        q, k, v = attn.Wqkv.weight.detach().split(width, dim=0)
        biases = (None,) * 3 if attn.Wqkv.bias is None else attn.Wqkv.bias.detach().split(width, dim=0)
        for name, weight, bias in zip(("q_proj", "k_proj", "v_proj"), (q, k, v), biases):
            linear = nn.Linear(weight.shape[1], width, bias=bias is not None)
            linear.weight = nn.Parameter(weight.clone(), requires_grad=False)
            if bias is not None:
                linear.bias = nn.Parameter(bias.clone(), requires_grad=False)
            setattr(self, name, linear)
        self.Wo = attn.Wo
        self.rotary_emb = attn.rotary_emb
        self.heads, self.head_dim = heads, attn.head_dim
        self.is_local = attn.local_attention != (-1, -1)

    def _split(self, x):
        return x.view(1, -1, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden_states, attention_mask=None, sliding_window_mask=None, position_ids=None,
                **_unused):
        from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

        q, k, v = (self._split(p(hidden_states)) for p in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = self.rotary_emb(q, position_ids=position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # The scale is on Q, where sdpa's own lowering puts it and where the attention fusion looks for it.
        scores = torch.matmul(q * self.head_dim ** -0.5, k.transpose(2, 3))
        scores = scores + (sliding_window_mask if self.is_local else attention_mask)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        return (self.Wo(out.transpose(1, 2).reshape(1, -1, self.heads * self.head_dim)),)


class _EncoderWrapper(nn.Module):
    """`tokens [1, n], position_ids [n] -> last_hidden_state [1, n, hidden]`."""

    def __init__(self, base, local_attention: int):
        super().__init__()
        self.base = base
        self.half = float(local_attention // 2)

    def forward(self, tokens, position_ids):
        p = position_ids.to(torch.float32)
        # Row i is `i - [0, 1, ...]`. The column of i's is an outer product with ones, not a broadcast
        # subtraction: ggml broadcasts the second operand only, and the outer difference needs both. The
        # positions are whole numbers below 2^24, so it is exact.
        rows = torch.matmul(p.view(1, 1, -1, 1), (p * 0.0 + 1.0).view(1, 1, 1, -1))
        distance = torch.abs(rows - p.view(1, 1, 1, -1))
        # 0 inside the band, the reference's `finfo.min` outside it: the distances are whole numbers, so
        # the clamp is a step. A global layer adds the same shape of zeros, because the attention fusion
        # matches a masked block.
        band = torch.clamp(distance - self.half, 0.0, 1.0) * torch.finfo(torch.float32).min
        everything = band * 0.0
        positions = position_ids.view(1, -1)
        hidden = self.base.embeddings(input_ids=tokens)
        for layer in self.base.layers:
            hidden = layer(hidden, attention_mask=everything, sliding_window_mask=band,
                           position_ids=positions)[0]
        return self.base.final_norm(hidden)


class _HeadWrapper(nn.Module):
    """`hidden [1, n, hidden] -> logits [1, n, vocab]`: the prediction head and the tied output matrix."""

    def __init__(self, model):
        super().__init__()
        self.head, self.decoder = model.head, model.decoder

    def forward(self, hidden):
        return self.decoder(self.head(hidden))


@dataclass(kw_only=True)
class MaskedLMExportConfig(BaseMultiPhaseModelExportConfig):
    """An HF directory declaring `ModernBertForMaskedLM` -> Loom GGUF."""

    architecture: Optional[str] = "modernbert"
    model_dir: str
    driver_script_path: Path = Path(__file__).resolve().parent / "masked_lm_driver"
    # Concrete trace length; the dynamic range is declared separately. Longer than the 64-token half
    # window, so the trace itself has positions on both sides of the band.
    seq_len: int = 100
    # The `ct.RangeDim` upper bound; `None` reads the checkpoint's `max_position_embeddings`.
    max_seq_len: Optional[int] = None

    _model: Optional[object] = field(default=None, init=False, repr=False)
    _hidden: Optional[int] = field(default=None, init=False, repr=False)
    _mask_id: Optional[int] = field(default=None, init=False, repr=False)
    _mask_row: int = field(default=0, init=False, repr=False)

    __unchecked__ = {
        "model_dir": Unchecked("path to the HF directory: detect() read its config.json, and "
                               "ModernBertForMaskedLM.from_pretrained raises on anything it cannot load"),
        "seq_len": Unchecked("the concrete length torch.jit.trace runs at; the dynamic range is declared "
                             "separately"),
        "max_seq_len": Unchecked("None reads max_position_embeddings; an explicit value asks for a "
                                 "shorter range, and phases() refuses a longer one"),
        "_model": Unchecked("the loaded model with its attention split, cached for phases()"),
        "_hidden": Unchecked("DERIVED: the checkpoint's hidden_size, the width of one embedding"),
        "_mask_id": Unchecked("DERIVED: the tokenizer's own [MASK] id"),
        "_mask_row": Unchecked("DERIVED: measure_mask_row() on the loaded model"),
    }

    def load_model(self):
        from transformers import AutoTokenizer, ModernBertForMaskedLM

        print(f"Loading masked LM from {self.model_dir}...")
        model = ModernBertForMaskedLM.from_pretrained(
            self.model_dir, dtype=torch.float32, attn_implementation="eager").eval()
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self._mask_id = _framed_mask_id(tokenizer)
        self._hidden = int(model.config.hidden_size)

        # The reference is taken from the model before anything is replaced, on more tokens than the
        # local window reaches.
        n = min(int(model.config.max_position_embeddings), 3 * int(model.config.local_attention))
        tokens = torch.arange(1000, 1000 + n).remainder(int(model.config.vocab_size)).view(1, -1)
        with torch.no_grad():
            reference = model(input_ids=tokens).logits
            for layer in model.model.layers:
                layer.attn = _SplitAttention(layer.attn)
            hidden = _EncoderWrapper(model.model, model.config.local_attention)(tokens, torch.arange(n))
            error = (_HeadWrapper(model)(hidden) - reference).abs().max().item()
        limit = 1e-4 * max(1.0, reference.abs().max().item())
        if not error <= limit:
            raise ValueError(f"the rewritten encoder differs from {type(model).__name__} by {error:.3g} on "
                             f"{n} tokens (limit {limit:.3g}); transformers' ModernBERT has changed under "
                             "_EncoderWrapper/_SplitAttention")
        encoder, head = _EncoderWrapper(model.model, model.config.local_attention), _HeadWrapper(model)
        self._mask_row = measure_mask_row(
            lambda ids: head(encoder(ids.view(1, -1), torch.arange(len(ids))))[0], tokenizer, self._mask_id)
        self._model = model
        return model

    def phases(self) -> List[ExportPhase]:
        model = self._model if self._model is not None else self.load_model()
        limit = int(model.config.max_position_embeddings)
        max_seq_len = self.max_seq_len or limit
        if max_seq_len > limit:
            raise ValueError(f"max_seq_len={max_seq_len} exceeds the checkpoint's {limit} positions")
        n = min(self.seq_len, max_seq_len)
        length = ct.RangeDim(1, max_seq_len)
        return [
            ExportPhase(
                name="encoder", wrapper=_EncoderWrapper(model.model, model.config.local_attention).eval(),
                dummy_inputs=(torch.zeros((1, n), dtype=torch.long), torch.arange(n)),
                mil_inputs=[ct.TensorType(name="tokens", shape=(1, length), dtype=np.int32),
                            ct.TensorType(name="position_ids", shape=(length,), dtype=np.int32)],
                # Bidirectional and run whole on every call: no cache, no causal band (ADR-131).
                dense_attention=True,
            ),
            ExportPhase(
                name="mlm_head", wrapper=_HeadWrapper(model).eval(),
                dummy_inputs=(torch.randn(1, 7, self._hidden),),
                mil_inputs=[ct.TensorType(name="hidden", shape=(1, length, self._hidden), dtype=np.float32)],
            ),
        ]

    def driver_components(self) -> List:
        from .driver_components import DriverReturn, ExportConstants, LuaFragment

        return [
            ExportConstants(values={"MASK_ID": self._mask_id if self._mask_id is not None else 0,
                                    "MASK_ROW": self._mask_row}, top_level=True),
            LuaFragment(self.driver_script_path / "00_encode.lua", top_level=True,
                        defines=("encode", "embed")),
            LuaFragment(self.driver_script_path / "01_fill.lua", defines=("fills",)),
            DriverReturn(values=("fills",)),
        ]

    def contract(self) -> dict:
        """The task's pair, one answer per [MASK], and the second door (loom.cpp ADR-151): the `embed`
        entry point and the width of the rows it returns."""
        contract = super().contract()
        contract.update({"output.granularity": "mask", "text.frontend": "vocab",
                         "entry_points": ["infer", "embed"]})
        if self._hidden is not None:
            contract["output.embedding_dim"] = self._hidden
        return contract

    def backend_kwargs(self) -> dict:
        return dict(hparams=self.hparams(), tokenizer_dir=self.model_dir, tokenizer_framing="encoder")


def _framed_mask_id(tokenizer) -> int:
    """The tokenizer's [MASK] id, after checking that it frames a sentence as `[CLS] ... [SEP]` -- what
    `write_bpe_vocab(framing="encoder")` tells the engine to do."""
    ids = tokenizer("a")["input_ids"]
    if ids[0] != tokenizer.cls_token_id or ids[-1] != tokenizer.sep_token_id or len(ids) != 3:
        raise ValueError(f"this tokenizer frames 'a' as {ids}, not [CLS] a [SEP]; the engine would encode "
                         "different ids than the model was trained on")
    if tokenizer.mask_token_id is None:
        raise ValueError("this tokenizer declares no mask token, so there is nothing to fill")
    return int(tokenizer.mask_token_id)


def _is_modernbert_masked_lm(path: Path) -> bool:
    config = path / "config.json"
    if not path.is_dir() or not config.exists():
        return False
    try:
        cfg = json.loads(config.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return (isinstance(cfg, dict) and cfg.get("model_type") == "modernbert"
            and "ModernBertForMaskedLM" in (cfg.get("architectures") or []))


def _build_modernbert_masked_lm(path: Path, output_path: str) -> LoomExportConfig:
    return MaskedLMExportConfig(output_path=output_path, model_dir=str(path))


def register(registry) -> None:
    from .registry import ModelRecognizer, TaskRegistryEntry

    registry.register(TaskRegistryEntry(
        task="fill-mask",
        config_class=MaskedLMExportConfig,
        recognizers=[ModelRecognizer(name="modernbert-masked-lm", detect=_is_modernbert_masked_lm,
                                     build_config=_build_modernbert_masked_lm)],
    ))
