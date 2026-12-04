"""Exports a real piper/VITS checkpoint through `TTSVitsExportConfig` (BACKLOG.md P3.3, migrated from
`export_vits_mil.py`), tracing the REAL `piper_train.vits.models.SynthesizerTrn` submodules directly
(TextEncoder, StochasticDurationPredictor, ResidualCouplingBlock, HiFi-GAN Generator) -- not the
hand-built bespoke topology `tools/convert_piper_vits/convert_vits.py` constructs op-by-op via its own
custom ggml primitives (CONV_FLOW_REVERSE, RESIDUAL_COUPLING_LAYER_REVERSE, DDS_CONV,
ELEMENTWISE_AFFINE_REVERSE, REL_POS_ATTENTION_SHAW). See BACKLOG.md for the full trail of findings this
module's own workarounds encode.

Two phases, and the split is the ONE the data forces: the duration predictor's own output determines
the total output frame count, a data-dependent value the host must compute before the vocoder can be
sized.
  - text:         TextEncoder ONCE -> two outputs. `stats` = [m_p; logs_p] concatenated, T-fast
                  (ne=[T, 2*inter_channels]); `logw` = StochasticDurationPredictor(reverse)'s duration
                  logits, ne=[T].
  - flow_vocoder: ResidualCouplingBlock(reverse) + HiFi-GAN Generator -> waveform, ne=[n_samples].
                  Takes `z_p` [1, inter_channels, T'] as a declared input (T' = the host-computed frame
                  count from `logw`'s own output, via `generate_path`) -- same host-side glue
                  loom::VitsDriver already implements for the bespoke topology's own phase 2.

**This was three phases until P4.15f**, with `stats` and `logw` as separate topologies each carrying
its own copy of the TextEncoder -- 469 duplicated nodes and ~72 ms per synthesis. The reason recorded
for the split ("`GraphTopology` supports exactly one declared output per topology") had been obsolete
since P2. See `TextWrapper`.

Two real, general (not VITS-specific) exporter bugs found and fixed getting this to trace/build/run at
all (see BACKLOG.md for the full writeups):
  - `_resolve_scalar_expr`'s cycle guard treated any DAG diamond (the same upstream scalar reached via
    two different arithmetic paths, e.g. `end = start + 2*length - 1` referencing `length` twice) as a
    false cycle, silently returning None and corrupting `_get_relative_embeddings`'s dynamic slice.
  - `_infer_dynamic_dim_expr` didn't walk through `leaky_relu` or `conv_transpose`, breaking HiFi-GAN's
    3-stage upsample chain's own dynamic-length tracking (stage 2 silently read only stage 1's FIRST
    1/8th).

One new custom op + MIL dialect translation: StochasticDurationPredictor's ConvFlow uses a boolean-mask-
indexed rational-quadratic spline transform that `torch.jit.trace` cannot correctly capture (genuinely
data-dependent output shape) -- bridged via `torch.ops.loom.spline_inverse`
(`vits_spline_op.py`, registered automatically by this package's own `__init__.py`) into MIL's
`loom_spline` op (`dialect.py`) into the already-independently-verified RQ_SPLINE_INVERSE ggml primitive
(`src/ops/primitives_spline.cpp`).

Numerically verified against `tools/convert_piper_vits/reference_forward_vits.py`'s real-checkpoint
reference at T=62 ("Hello world, this is a test."): stats max abs diff ~3.3e-6 (m_p) / ~9.5e-7 (logs_p),
logw max abs diff ~7.9e-6, flow_vocoder waveform max abs diff ~5.4e-8.

NOT YET wired into `loom::VitsDriver` (`src/core/vits_driver.cpp`) -- its host glue currently assumes the
bespoke topology's own tensor conventions (channel-fast `stats`, `logw`'s own emb_rel_k/v-based
TextEncoder re-derivation), which differ from this module's simpler ones in at least the `stats` layout
(T-fast here, channel-fast there). See BACKLOG.md for the itemized remaining integration work.

Usage:
  loom-export /path/to/piper.ckpt -o vits_mil.gguf --task text-to-speech --model vits
"""
import math
import importlib
import json
import os
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import coremltools as ct

from . import vits_spline_op
from .paths import CONVERTERS, driver_dir
from .checkpoint_probe import probe_torch_checkpoint
from .multi_phase_export import BaseMultiPhaseModelExportConfig, ExportPhase
from .spec_protocol import Unchecked

# Where the Piper checkout lives. `piper_train` is not a PyPI package -- it is a git clone put on
# `sys.path`, named by `$LOOM_PIPER_REPO`. Without it, `load_piper` imports phoonnx's installed
# `phoonnx_train.vits`, a Piper fork with the same module tree.
PIPER_REPO = os.environ.get("LOOM_PIPER_REPO", "/home/flavio/Dev/piper/src/python")

# Piper's classes, bound by `load_piper()` rather than imported here -- see `kokoro_export`'s note for
# the reasoning and why these are module globals rather than per-site local imports.
SynthesizerTrn = vits_modules = MultiHeadAttention = load_piper_checkpoint = None


def load_piper() -> None:
    """Import the Piper checkout and apply the trace-friendly attention/WN patches that used to be
    applied at module scope. Idempotent."""
    global SynthesizerTrn, vits_modules, MultiHeadAttention, load_piper_checkpoint
    if SynthesizerTrn is not None:
        return

    sys.path.insert(0, PIPER_REPO)
    sys.path.insert(0, str((CONVERTERS / "convert_piper_vits")))
    try:
        package = importlib.import_module("piper_train.vits").__name__
    except ImportError:
        # phoonnx's trainer is a Piper fork with the same module tree, installed with `phoonnx`.
        package = importlib.import_module("phoonnx_train.vits").__name__
    print(f"VITS model code: {package}")
    _SynthesizerTrn = importlib.import_module(package + ".models").SynthesizerTrn
    _vits_modules = importlib.import_module(package + ".modules")
    _MultiHeadAttention = importlib.import_module(package + ".attentions").MultiHeadAttention
    vits_spline_op.TRANSFORMS = importlib.import_module(package + ".transforms")
    from vits_common import load_piper_checkpoint as _load_piper_checkpoint

    vits_modules, MultiHeadAttention = _vits_modules, _MultiHeadAttention
    load_piper_checkpoint = _load_piper_checkpoint
    SynthesizerTrn = _SynthesizerTrn

    # In the order they were applied at module scope.
    _install_length_carrier(MultiHeadAttention)
    MultiHeadAttention._get_relative_embeddings = _get_relative_embeddings_traceable
    MultiHeadAttention._relative_position_to_absolute_position = _relative_position_to_absolute_position_traceable
    MultiHeadAttention._absolute_position_to_relative_position = _absolute_position_to_relative_position_traceable
    vits_modules.WN.forward = _wn_forward_traceable

HP = dict(
    n_vocab=256, spec_channels=513, segment_size=8192,
    inter_channels=192, hidden_channels=192, filter_channels=768,
    n_heads=2, n_layers=6, kernel_size=3, p_dropout=0.1, resblock="2",
    resblock_kernel_sizes=(3, 5, 7), resblock_dilation_sizes=((1, 2), (2, 6), (3, 12)),
    upsample_rates=(8, 8, 4), upsample_initial_channel=256, upsample_kernel_sizes=(16, 16, 8),
    n_speakers=1, gin_channels=0, use_sdp=True,
)

# Piper's own synthesis defaults, and the one group of numbers in this family that the CHECKPOINT does
# not state: `epoch=*.ckpt`'s `hyper_parameters` carries the architecture (inter_channels, n_layers,
# ...) and nothing about inference. These three live in piper's runtime instead --
# `piper_train/preprocess.py:181` writes `"inference": {"noise_scale": 0.667, "length_scale": 1,
# "noise_w": 0.8}` into each voice's config JSON, and `piper_train/vits/models.py:686`'s `infer()`
# defaults agree.
#
# They are also the only numbers this export binds that a CALLER may legitimately want to change:
# length_scale is speaking rate, and the other two are how much variation the sampler is allowed. So
# unlike every other ExportConstant they are bound as DEFAULTS -- the driver reads
# `inputs.length_scale or LENGTH_SCALE` -- which keeps the model declaring its own defaults without
# taking the knob away from the host. Everything else here is structural and has no such reading.
PIPER_NOISE_SCALE = 0.667
PIPER_NOISE_SCALE_W = 0.8
PIPER_LENGTH_SCALE = 1.0

# `spec_channels`/`segment_size` are training-only (PosteriorEncoder's input width / random-slice
# length) -- irrelevant to inference numerics, `enc_q` is never called in the reverse-mode path either
# of these wrappers traces. `spec_channels=513` is real, though (n_fft=1024 -> n_fft/2+1): the
# checkpoint's own `enc_q.pre.weight` tensor shape pins it, needed for `load_state_dict(strict=True)`.


# ---- Trace-friendly MultiHeadAttention patches ----
# coremltools' torch frontend has a hard *runtime* limitation (not just a translator gap -- see its own
# source comment in ops.py's `pad` converter): dynamic pad AMOUNTS only work for rank-1 tensors. Every
# dynamic pad site in MultiHeadAttention's relative-position machinery operates on rank>=3 tensors, so
# each needs a trace-friendly replacement. Verified bit-identical to the real piper code across lengths
# both above and below window_size+1 (both of the real code's own branches) via a standalone pure-eager
# equivalence check before ever tracing anything.
# THE PAD IS DYNAMIC, AND IT USED TO BE A 2048-WIDE CONSTANT. Read this before "simplifying" the
# carrier below back out.
#
# The obvious trace-friendly answer to the rank restriction above is to pad by a generous STATIC amount
# and slice dynamically, and that is what this did: `F.pad(table, (0,0, 2048,2048, 0,0))`. It is exact,
# and it cost **18.9 MB of a 30.6 MB quantized VITS file** -- twelve `[96, 4105]` constants that are
# **99.78% zeros** (864 real values out of 394080 each), because the pad was constant-folded into the
# weight at trace time. Measured while closing P4.13, and larger than everything that item won. Nothing
# downstream could recover it either: the tables are a VIEW's source, and only a mul_mat's FIRST operand
# is eligible for quantization, so the export's own coverage line counted 18.9 MB of zeros in its
# denominator and could never move them.
#
# So the pad is built as CONCAT of dynamically-sized zero blocks instead -- the same trick
# `_dynamic_zero_pad_last` below uses for the sibling problem, and legal for the same reason: the rank
# restriction is on `pad`, not on `cat` or on slicing.
#
# THE ONE THING THAT MADE IT AWKWARD, AND WHY THERE IS A CARRIER. Those helpers build their zero block
# from a slice of `x` itself, which needs `x` to be at least as wide as the block. Here `x` is the
# learned table -- `2*window_size+1` = **9** columns -- and the block needed is `length - 5`, which for
# any real utterance is far wider. So the zeros have to come from something whose extent already scales
# with the sequence length, and `_get_relative_embeddings` is handed `length` as a scalar and no tensor
# at all. `_install_length_carrier` is what puts one in reach.

def _install_length_carrier(cls):
    """Wraps `MultiHeadAttention.attention` so `_get_relative_embeddings_traceable` can reach a tensor
    whose last axis IS the sequence length.

    A wrapper rather than a transcription on purpose: every other patch in this file replaces a method
    body and therefore has to be kept in step with piper's, and this one needs exactly one fact from
    that body -- that `attention` is handed `key` shaped `[b, d, t_s]`, before its own view/transpose.
    Wrapping keeps the rest of the method upstream's.

    Idempotent, because `_ensure_piper_imported` may run more than once per process and wrapping a
    wrapper would nest a carrier assignment inside another one -- harmless but confusing in a trace.
    """
    if getattr(cls.attention, "_loom_wrapped", False):
        return
    inner = cls.attention

    def attention(self, query, key, value, mask=None):
        # `key` is [b, d, t_s] here. Only its SHAPE is used, and only ever through a `* 0.0`.
        self._loom_len_carrier = key
        return inner(self, query, key, value, mask)

    attention._loom_wrapped = True
    cls.attention = attention


def _get_relative_embeddings_traceable(self, relative_embeddings, length):
    """The real `_get_relative_embeddings`, with the pad built from CONCAT instead of `F.pad`.

    The real code's window in the table's OWN (pre-pad) coordinates is always
    `[window_size+1-length, window_size+length)` regardless of whether length is above or below
    window_size+1 -- both of its branches reduce to that -- so "pad by `max(length-(window+1), 0)` on
    each side, then slice at `pad + (window+1) - length`" is exact for every length, in both branches,
    and is what this computes. Above the window it is a pad and the slice is the whole thing; at or
    below it the pad is empty and the slice is a crop of the table.

    Unlike the 2048-wide static pad it replaces, the padded table is now only ever ~`2*length` rows,
    so it costs ~48 KB at a real T=62 instead of 1.5 MB, at run time as well as on disk -- and there is
    no longer a maximum length at all. The old bound was ~2053 phonemes, enforced (loudly, by the
    engine's own VIEW bounds check) but real: this now synthesises 5000 tokens, which that could not.
    """
    window_size = self.window_size
    channels = relative_embeddings.shape[-1]
    # `+ 1` so the block is never EMPTY, which is the one thing the old static pad got for free.
    # `Max(length - (window_size+1), 0)` is 0 at `length <= window_size`, and a zero-width block makes
    # a zero-width VIEW, which the engine rejects outright ("non-positive dimension in resolved
    # shape") -- so a single-phoneme utterance, which used to work, stopped. One extra zero row on each
    # side costs nothing and keeps both of the real code's branches exact, because `start` is measured
    # from the pad and moves with it: above the window the slice starts at row 1 instead of row 0, and
    # at or below it the crop shifts by the same one row. Checked against the real piper code at
    # lengths 2, 4, 6 and 62.
    pad = length - (window_size + 1)
    pad = torch.clamp(pad, min=0) if torch.is_tensor(pad) else max(pad, 0)
    pad = pad + 1

    # [1, C, pad] of zeros, from a tensor whose last axis is the sequence length. `channels` is
    # k_channels and the carrier's middle axis is the full hidden width (n_heads * k_channels), so the
    # channel slice is always in range; `pad` is at most `length - 5`, so the length slice is too.
    carrier = self._loom_len_carrier
    zeros = carrier[:1, :channels, :pad] * 0.0

    table = relative_embeddings.transpose(1, 2)                       # [1, C, 2w+1]
    padded = torch.cat([zeros, table, zeros], dim=-1).transpose(1, 2)  # [1, 2w+1+2*pad, C]
    start = pad + (window_size + 1) - length
    end = start + 2 * length - 1
    return padded[:, start:end]


def _dynamic_zero_pad_last(x, right):
    """Appends `right` (possibly dynamic) zeros to x's last dim via CONCAT, avoiding coremltools' own
    dynamic-pad rank restriction entirely. Builds the zero block from a same-dynamically-sized SLICE of
    x itself (`x[..., :right]`) multiplied by 0, rather than constructing a raw dynamic-shape
    torch.zeros(...) argument list (whose own frontend conversion has a separate, unrelated bug: `.narrow`
    with a dynamic length fails, `x[..., :right]` slicing doesn't).
    """
    if isinstance(right, int) and right == 0:
        return x
    zeros = x[..., :right] * 0.0
    return torch.cat([x, zeros], dim=-1)


def _dynamic_zero_pad_front_last(x, left):
    if isinstance(left, int) and left == 0:
        return x
    zeros = x[..., :left] * 0.0
    return torch.cat([zeros, x], dim=-1)


def _relative_position_to_absolute_position_traceable(self, x):
    batch, heads, length, _ = x.size()
    x = F.pad(x, (0, 1, 0, 0, 0, 0, 0, 0))  # amount=1 is a compile-time constant -- fine as-is
    x_flat = x.view([batch, heads, length * 2 * length])
    x_flat = _dynamic_zero_pad_last(x_flat, length - 1)
    x_final = x_flat.view([batch, heads, length + 1, (2 * length) - 1])[:, :, :length, length - 1:]
    return x_final


def _absolute_position_to_relative_position_traceable(self, x):
    batch, heads, length, _ = x.size()
    x = _dynamic_zero_pad_last(x, length - 1)
    x_flat = x.view([batch, heads, (length * length) + (length * (length - 1))])
    x_flat = _dynamic_zero_pad_front_last(x_flat, length)
    x_final = x_flat.view([batch, heads, length, 2 * length])[:, :, :, 1:]
    return x_final



def _wn_forward_traceable(wn, x, x_mask, g=None, **kwargs):
    """Real WN.forward's body, with `n_channels_tensor = torch.IntTensor([self.hidden_channels])` (the
    only thing coremltools' torch frontend rejects here -- 'PyTorch convert function for op
    'intimplicit' not implemented', from constructing a Tensor around a plain trace-time-constant int)
    replaced by using that same constant int directly. `fused_add_tanh_sigmoid_multiply`'s own body
    (commons.py) is inlined rather than called, since it immediately unwraps the tensor back to a plain
    int via `n_channels[0]` anyway -- mathematically identical either way, hidden_channels is always a
    static architecture constant.
    """
    output = torch.zeros_like(x)
    n_channels = wn.hidden_channels
    if g is not None:
        g = wn.cond_layer(g)
    for i in range(wn.n_layers):
        x_in = wn.in_layers[i](x)
        if g is not None:
            cond_offset = i * 2 * wn.hidden_channels
            g_l = g[:, cond_offset:cond_offset + 2 * wn.hidden_channels, :]
        else:
            g_l = torch.zeros_like(x_in)
        in_act = x_in + g_l
        t_act = torch.tanh(in_act[:, :n_channels, :])
        s_act = torch.sigmoid(in_act[:, n_channels:, :])
        acts = t_act * s_act
        acts = wn.drop(acts)
        res_skip_acts = wn.res_skip_layers[i](acts)
        if i < wn.n_layers - 1:
            res_acts = res_skip_acts[:, :wn.hidden_channels, :]
            x = (x + res_acts) * x_mask
            output = output + res_skip_acts[:, wn.hidden_channels:, :]
        else:
            output = output + res_skip_acts
    return output * x_mask



def _text_encoder_forward(enc, tokens):
    """Real TextEncoder.forward's body (unmodified self.emb/self.encoder/self.proj submodule calls),
    with `sequence_mask(x_lengths, T)` replaced by a direct all-ones mask. Two reasons this is safe: (1)
    this whole project's "single unpadded utterance" convention means x_lengths == T always, so the real
    mask is always all-ones anyway; (2) `torch.full((1,), T, ...)` with a DYNAMIC value T fails to
    convert on its own merits regardless ('full' op converter calls `int(inputs[1].val)` unconditionally,
    no dynamic-value fallback) -- confirmed independently of anything loom-specific.
    `torch.ones_like` hits the "dynamic shape, static value" fill path instead, which converts fine.
    """
    x = enc.emb(tokens) * math.sqrt(enc.hidden_channels)
    x = torch.transpose(x, 1, -1)
    x_mask = torch.ones_like(x[:, :1, :])
    x_cond = enc.encoder(x * x_mask, x_mask)
    return x_cond, x_mask


def _conv_flow_reverse_traceable(flow, x, x_mask, g):
    """Real ConvFlow.forward's reverse branch, with the boolean-mask-indexed
    piecewise_rational_quadratic_transform call replaced by the loom.spline_inverse custom op (see
    `vits_spline_op.py`) -- everything else (pre/convs/proj, the reshape/permute into per-bin logits) is
    the real, unmodified computation.
    """
    x0, x1 = torch.split(x, [flow.half_channels] * 2, 1)
    h = flow.pre(x0)
    h = flow.convs(h, x_mask, g=g)
    h = flow.proj(h) * x_mask
    b, c, t = x0.shape
    h = h.reshape(b, c, -1, t).permute(0, 1, 3, 2)
    num_bins = flow.num_bins
    filt = flow.filter_channels
    uw = h[..., :num_bins] / math.sqrt(filt)
    uh = h[..., num_bins:2 * num_bins] / math.sqrt(filt)
    ud = h[..., 2 * num_bins:]
    x1_out = torch.ops.loom.spline_inverse(x1, uw, uh, ud)
    return torch.cat([x0, x1_out], 1) * x_mask


class TextWrapper(torch.nn.Module):
    """TextEncoder ONCE, feeding both heads: `stats` (= the projection) and `logw` (= the stochastic
    duration predictor's reverse branch). Two outputs, one encoder.

    **This used to be two wrappers and it cost ~72 ms per synthesis** (BACKLOG.md P4.15d/P4.15f). A
    separate `StatsWrapper` and `LogwWrapper` each called `_text_encoder_forward`, so the exported GGUF
    carried the whole TextEncoder twice and the engine ran it twice: 469 identical nodes, 36 of the
    model's 153 convolutions, and 1.91x the arithmetic onnxruntime does at that scale. The file was
    never the problem -- `logw`'s copies were already `loom.tensor_alias` entries pointing at `stats`'s
    tensors -- only the compute.

    The split's stated reason ("`GraphTopology` supports exactly one declared output per topology") was
    stale: plural `"outputs"` has been parsed since P2 (`src/core/graph_topology.cpp`) and
    `l_run_subgraph` has returned N outputs for as long. What the data dependency really forces is
    `text | flow_vocoder` -- the host has to turn `logw` into a frame count before the vocoder can be
    sized -- and that split is still here.

    Nothing about the arithmetic or the host's RNG draw order changes, which is what makes the merge
    checkable: the synthesised waveform is bit-identical to the two-topology export's.

    Real StochasticDurationPredictor.forward's reverse branch (models.py:108-117; see BACKLOG.md's
    "remove a useless vflow" note for the `flows[:-2]+[flows[-1]]` slicing this replicates), with the
    internal `z = torch.randn(...)` sampling replaced by an explicit `z_noise` graph input (host-
    supplied, ALREADY scaled by noise_scale_w -- matches reference_forward_vits.py's own convention of
    passing noise_scale=1.0 to dp() once the injected noise already carries the real scale).
    """
    def __init__(self, enc, dp):
        super().__init__()
        self.enc = enc
        self.dp = dp

    def forward(self, tokens, z_noise):
        x_cond, x_mask = _text_encoder_forward(self.enc, tokens)

        stats = self.enc.proj(x_cond) * x_mask  # [1, 2*out_channels, T]
        # ggml ne=[T, 2*out_channels] (T-fast) -- deliberately NOT transposed to a channel-fast layout: a
        # bare PERMUTE as the topology's own declared OUTPUT is a live, non-contiguous view
        # (ggml_backend_tensor_get does a raw contiguous byte copy, which silently ignores a dangling
        # permute's logical reordering and returns the PRE-permute byte order instead) -- confirmed
        # empirically (a `.transpose(1,2)` here reported a channel-fast ne=[2*out_channels,T] while the
        # actual read-out bytes stayed T-fast regardless). Keeping the natural (untransposed) trace
        # output sidesteps this rather than depending on the exporter to insert a CONT after a permute
        # that happens to be the graph's own final node.

        dp = self.dp
        h = torch.detach(x_cond)
        h = dp.pre(h)
        h = dp.convs(h, x_mask, g=None)
        h = dp.proj(h) * x_mask  # g_cond, [1, filter_channels, T]

        order = [dp.flows[8], dp.flows[7], dp.flows[6], dp.flows[5],
                 dp.flows[4], dp.flows[3], dp.flows[2], dp.flows[0]]
        z = z_noise
        for flow in order:
            if isinstance(flow, vits_modules.Flip):
                z = flow(z, x_mask, g=h, reverse=True)
            elif isinstance(flow, vits_modules.ConvFlow):
                z = _conv_flow_reverse_traceable(flow, z, x_mask, h)
            else:  # ElementwiseAffine
                z = flow(z, x_mask, reverse=True)

        z0, _z1 = torch.split(z, [1, 1], 1)
        # `logw` is [1, 1, T] -> ggml ne=[T,1,1] == [T]. The order is the driver's: the call binds
        # (stats, logw) in this order, and `SubgraphCallComponent.outputs` says so.
        return stats, z0


class FlowVocoderWrapper(torch.nn.Module):
    """Real ResidualCouplingBlock(reverse) + HiFi-GAN Generator -- neither has any boolean-mask
    indexing or data-dependent branching (WN's `if g is not None` is a static Python None check, always
    the same branch since gin_channels=0/g=None for this single-speaker checkpoint), so both trace
    essentially unmodified.
    """
    def __init__(self, flow, dec):
        super().__init__()
        self.flow = flow
        self.dec = dec

    def forward(self, z_p):
        y_mask = torch.ones_like(z_p[:, :1, :])
        z = self.flow(z_p, y_mask, g=None, reverse=True)
        wav = self.dec(z, g=None)
        return wav.reshape(-1)


@dataclass(kw_only=True)
class TTSVitsExportConfig(BaseMultiPhaseModelExportConfig):
    """VITS's own two-phase split (text/flow_vocoder) -- see module docstring. `phases()` loads the real
    checkpoint once per call, mirroring the original script's `main()` (load once, build both phases off
    the one loaded model instance).
    """

    checkpoint_path: str
    # A DIRECTORY of `.lua` fragments -- VITS is peeled (P4.0.6/C.6). See `driver_components`.
    driver_script_path: Path = driver_dir("convert_piper_vits", "vits_driver")
    # The architecture `SynthesizerTrn` is built from, and the synthesis defaults the driver binds.
    # Piper's for this class; an upstream-VITS checkpoint states its own (`TTSUpstreamVitsExportConfig`).
    hp: dict = field(default_factory=lambda: dict(HP))
    noise_scale: float = PIPER_NOISE_SCALE
    noise_scale_w: float = PIPER_NOISE_SCALE_W
    length_scale: float = PIPER_LENGTH_SCALE

    def contract(self) -> dict:
        """The task default, plus what the newly-exported phoneme vocabulary lets a host say.

        `text.frontend = "phonemes"` rather than `"vocab"`: this model now HAS a vocabulary, but it maps
        phonemes rather than text, so a host still cannot go from a sentence to ids without a G2P step
        outside the engine. The distinction is what stops `text2speech.infer("hello")` from looking
        available when it is not.
        """
        contract = super().contract()
        contract["text.frontend"] = "phonemes"
        contract["text.phoneme_alphabet"] = "ipa"
        phonevits = self.phonevits_config()
        if phonevits:
            # loom.cpp ADR-150: a voice with a grapheme table reads text as written by default.
            contract["text.default_input"] = "graphemes"
            # phoonnx states the alphabet of the phone symbols, which is not always IPA.
            if "alphabet" not in phonevits:
                raise ValueError(f"{self.voice_config_path()}: a PhoneVITS config states its `alphabet`")
            contract["text.phoneme_alphabet"] = phonevits["alphabet"]
        return contract

    def phonevits_config(self):
        """The voice config when it is a phoonnx PhoneVITS config, else None. None also for a config
        object built with no voice beside it, which only a contract test does."""
        try:
            data = self.voice_config()
        except FileNotFoundError:
            return None
        return data if data.get("engine") == "phonevits" else None

    def voice_config_path(self) -> Path:
        """The voice config JSON beside the checkpoint."""
        phoonnx = Path(self.checkpoint_path).parent / "phoonnx.json"
        config = Path(str(self.checkpoint_path) + ".json")
        if phoonnx.is_file():
            # The only config of a phoonnx voice that declares its framing, so it wins over the
            # Piper-format copies beside it.
            config = phoonnx
        elif not config.is_file():
            # A voice's config sits beside its checkpoint; piper names it `<voice>.onnx.json` and the
            # trainer's own `.ckpt` has it one directory up. Look for the single JSON rather than
            # pinning one layout, and say so plainly when there is not exactly one.
            candidates = sorted(Path(self.checkpoint_path).parent.glob("*.json"))
            if len(candidates) != 1:
                raise FileNotFoundError(
                    f"expected one voice config JSON beside {self.checkpoint_path} to read "
                    f"`phoneme_id_map` from, found {len(candidates)}: {[c.name for c in candidates]}"
                )
            config = candidates[0]
        return config

    def voice_config(self) -> dict:
        import json

        return json.loads(self.voice_config_path().read_text())

    def phoneme_table(self) -> dict:
        """Piper's own `phoneme_id_map`, read off the voice's config JSON beside the checkpoint.

        The map is `{symbol: [id, ...]}` -- a list because the format allows a symbol to expand to
        several ids, though every real voice this project has seen uses exactly one. A multi-id entry is
        refused rather than silently truncated: taking `[0]` of it would produce a plausible id sequence
        that is not what the voice was trained on.

        The assembly is the one Piper TRAINED with, which is not the one its old `python_run` runtime
        uses (loom.cpp Retro-081). piper-phonemize, which `piper_train.preprocess` calls, builds
        `[BOS, blank, p1, blank, ..., pn, blank, EOS]` -- a blank between every phoneme AND one right
        after BOS. `phonemes_to_ids` in `tools/convert_piper_vits/reference_forward_vits.py` copied the
        runtime and omits that one blank; every voice published before 2026-10-10 was fed one id short.
        VITS is robust enough that this was never heard, but it is measurable: Whisper-small WER on 30
        LibriSpeech sentences through miro fell from 14.9% to 13.2% with espeak-ng's phonemes and from
        29.4% to 25.5% through the text door (ipa-dict), 2026-10-10.
        """
        config = self.voice_config_path()
        data = self.voice_config()
        # Piper writes `{symbol: [id]}`; phoonnx writes `{symbol: id}`.
        id_map = {sym: ids if isinstance(ids, list) else [ids]
                  for sym, ids in data["phoneme_id_map"].items()}
        # phoonnx's PhoneVITS voice: phone ids first, grapheme ids after them, in one embedding.
        phonevits = data.get("engine") == "phonevits"
        if config.name == "phoonnx.json" or phonevits:
            check_piper_framing(config, data, id_map)
        if phonevits:
            return {**phonevits_table(config, data), "bos": 1, "eos": 2, "blank": 0,
                    "interleave_blank": True, "blank_after_bos": True}
        multi = {sym: ids for sym, ids in id_map.items() if len(ids) != 1}
        if multi:
            raise ValueError(
                f"{config.name}'s phoneme_id_map maps {len(multi)} symbols to more than one id "
                f"({list(multi)[:4]}). This export writes one id per symbol; a multi-id symbol needs the "
                f"vocabulary to model expansion, which no voice has required yet."
            )
        symbols = sorted(id_map, key=lambda sym: id_map[sym][0])
        return {
            "symbols": symbols,
            "ids": [id_map[sym][0] for sym in symbols],
            # Piper's own constants: 1 opens, 2 closes, 0 is the blank interleaved between phonemes and
            # put once more right after the opening 1 (`blank_after_bos`, see above).
            "bos": 1,
            "eos": 2,
            "blank": 0,
            "interleave_blank": True,
            "blank_after_bos": True,
        }

    def driver_input_aliases(self) -> dict:
        """The canonical names this driver answers to. See the base declaration."""
        return {"token_ids": "tokens"}

    def driver_components(self) -> List:
        """VITS's driver, as components (P4.0.6/C.6).

        The first peeled family with **no sampler at all** -- VITS's stochastic duration predictor is
        traced into the `text` topology itself, and the only host-side randomness is two
        `loom.gaussian_array` draws. So this is two `SubgraphCallComponent`s and four `LuaFragment`s,
        and it needed no component the two flow-matching families had not already introduced. (Three
        calls until P4.15f merged `stats` and `logw` into one two-output topology.)

        The three surviving Lua blocks are the generate_path frame expansion in its two halves plus the
        pre-scaled noise draw: genuine host control flow over a data-dependent frame count, which is
        what BACKEND.md's conclusion says stays host-side rather than becoming a traced graph."""
        from .driver_components import (
            DriverReturn, ExportConstants, LuaFragment, SubgraphCallComponent,
        )
        from .lua_library import LuaLibrary
        from .driver_ir import FieldAccess, Var

        fragment = self.driver_script_path
        seq_len, y_length = Var("T"), Var("y_length")
        token_ids = FieldAccess("inputs", "token_ids")
        return [
            LuaFragment(fragment / "00_header.lua", top_level=True),
            LuaLibrary(uses=("array_affine", "durations_from_logw", "array_sum")),
            # The four numbers the caller used to have to supply (P4.0.8's first follow-up).
            # INTER_CHANNELS is structural -- it is `HP`, the dict this export constructs
            # `SynthesizerTrn` from and then `load_state_dict(strict=True)`s the real checkpoint into,
            # so a wrong value cannot survive `phases()`. The three scales are piper's own synthesis
            # defaults and stay overridable; see PIPER_NOISE_SCALE above.
            ExportConstants(values={
                "INTER_CHANNELS": self.hp["inter_channels"],
                "NOISE_SCALE": self.noise_scale,
                "NOISE_SCALE_W": self.noise_scale_w,
                "LENGTH_SCALE": self.length_scale,
            }),
            LuaFragment(fragment / "01_lengths.lua", defines=("T",)),
            # `z_noise` is drawn BEFORE the call now rather than between two calls -- it is sized from
            # the token count alone, so moving it earlier leaves the RNG draw order untouched and the
            # waveform bit-identical. That is what makes P4.15f's merge checkable.
            LuaFragment(fragment / "02_z_noise.lua", reads=("T", "NOISE_SCALE_W"),
                        defines=("z_noise",)),
            SubgraphCallComponent(
                topology="text", outputs=("stats", "logw"), length=seq_len,
                inputs={"tokens": token_ids, "z_noise": Var("z_noise")},
                note="--- Phase 1: TextEncoder ONCE -> both heads (BACKLOG.md P4.15f). stats =\n"
                     "    [m_p;logs_p], T-fast: stats[c*T+t] (0-based c/t); logw = the stochastic\n"
                     "    duration predictor's [T] logits. z_noise is host-sampled and ALREADY scaled\n"
                     "    by noise_scale_w (matching TextWrapper's convention: the graph itself\n"
                     "    applies no further noise_scale multiply). ---"),
            LuaFragment(fragment / "03_durations.lua", reads=("logw", "T", "LENGTH_SCALE"),
                        defines=("w_ceil", "y_length")),
            LuaFragment(fragment / "04_expand_z_p.lua",
                        reads=("stats", "w_ceil", "y_length", "T", "INTER_CHANNELS", "NOISE_SCALE"),
                        defines=("noise_scale", "z_p", "out_frame", "noise_idx", "gaussian_pool")),
            SubgraphCallComponent(
                topology="flow_vocoder", outputs=("waveform",), inputs={"z_p": Var("z_p")},
                length=y_length,
                note="--- Phase 2: coupling flow (reverse) + HiFi-GAN vocoder -> waveform ---"),
            DriverReturn(values=("waveform",)),
        ]
    dummy_t: int = 42

    __unchecked__ = {
        "checkpoint_path": Unchecked(
            "path to the Piper Lightning .ckpt. The recognizer's own detect() already established the "
            "structure this config depends on -- it probes the checkpoint's pickle opcodes without "
            "unpickling (checkpoint_probe), which is also what tells VITS's .ckpt apart from Matcha's "
            "-- and phases() load_state_dict's it with strict=True, which is a far stronger check than "
            "any path link. A 'this path exists' link would check the weaker property while reading as "
            "if it checked the stronger one."
        ),
        "dummy_t": Unchecked(
            "the phoneme count both phases are traced at. Every axis over it is declared dynamic "
            "(ct.RangeDim(1, 512)), so this number picks a concrete trace length and constrains nothing "
            "the checkpoint could disagree with."
        ),
        "hp": Unchecked(
            "the architecture SynthesizerTrn is built from; load_model() load_state_dict's the checkpoint "
            "into it, which refuses any width or count that disagrees"
        ),
        "noise_scale": Unchecked("a synthesis DEFAULT the driver binds and a caller may override"),
        "noise_scale_w": Unchecked("same"),
        "length_scale": Unchecked("same"),
    }

    def load_model(self):
        """`SynthesizerTrn(**self.hp)` with the Lightning checkpoint's generator loaded, strictly."""
        full_sd = load_piper_checkpoint(self.checkpoint_path)
        sd = {k[len("model_g."):]: v for k, v in full_sd.items() if k.startswith("model_g.")}
        # The vocabulary is the voice's own: Piper's 256 is a default, not the architecture, and a
        # voice trained on another phoneme set has another row count.
        self.hp["n_vocab"] = sd["enc_p.emb.weight"].shape[0]
        model = SynthesizerTrn(**self.hp)
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, (missing, unexpected)
        return model

    def phases(self) -> List[ExportPhase]:
        # The Piper checkout and this module's trace patches, before anything is traced.
        load_piper()
        print(f"Loading checkpoint {self.checkpoint_path}...")
        model = self.load_model().eval()
        HP = self.hp
        check_ids_fit(self.phoneme_table(), HP["n_vocab"])
        # TextWrapper walks the duration predictor's flows by index, which is n_flows=4's layout.
        assert len(model.dp.flows) == 9, f"duration predictor has {len(model.dp.flows)} flows, not 9"

        seq_dim = ct.RangeDim(1, 512)
        dummy_tokens = torch.randint(1, HP["n_vocab"], (1, self.dummy_t), dtype=torch.long)
        dummy_z_noise = torch.randn(1, 2, self.dummy_t) * 0.8
        dummy_zp = torch.randn(1, HP["inter_channels"], 8) * 0.5

        print("Tracing both phases...")
        return [
            ExportPhase(
                name="text", wrapper=TextWrapper(model.enc_p, model.dp).eval(),
                dummy_inputs=(dummy_tokens, dummy_z_noise),
                mil_inputs=[
                    ct.TensorType(name="tokens", shape=(1, seq_dim), dtype=np.int32),
                    ct.TensorType(name="z_noise", shape=(1, 2, seq_dim), dtype=np.float32),
                ],
            ),
            ExportPhase(
                name="flow_vocoder", wrapper=FlowVocoderWrapper(model.flow, model.dec).eval(),
                dummy_inputs=(dummy_zp,),
                mil_inputs=[ct.TensorType(name="z_p", shape=(1, HP["inter_channels"], seq_dim), dtype=np.float32)],
            ),
        ]


# phoonnx.json's framing keys with the values that give Piper's assembly, which `phoneme_table` declares.
PIPER_FRAMING = {"use_eos_bos": True, "add_blank_char": True, "add_blank_word": False,
                 "blank_at_start": True, "blank_at_end": True}
PIPER_SPECIAL_IDS = {"bos": 1, "eos": 2, "blank": 0}


def check_piper_framing(config: Path, data: dict, id_map: dict) -> None:
    """Refuse a phoonnx voice whose declared framing is not Piper's: it would export, and be fed the
    wrong ids, with nothing failing."""
    wrong = {key: data.get(key) for key, want in PIPER_FRAMING.items() if data.get(key, want) != want}
    for key, want in PIPER_SPECIAL_IDS.items():
        symbol = data.get(key)
        if symbol is not None and id_map.get(symbol) != [want]:
            wrong[key] = f"{symbol!r} -> {id_map.get(symbol)}"
    # A blank only after the listed symbols, not between every symbol. phoonnx tests `is not None`, so an
    # empty list is a voice with no blanks at all, and is refused too.
    if data.get("blank_after") is not None:
        wrong["blank_after"] = data["blank_after"]
    # phoonnx then splits a multi-character symbol per character, and `PhonemeVocab::encode` does not.
    if data.get("fold_compounds") is False and any(len(symbol) > 1 for symbol in id_map):
        wrong["fold_compounds"] = False
    if wrong:
        raise NotImplementedError(
            f"{config} declares a framing that is not Piper's ({wrong}); this export declares only "
            f"[BOS, blank, p1, blank, ..., pn, blank, EOS] with BOS 1, EOS 2 and blank 0")


def _symbols_by_id(config: Path, map_key: str, id_map: dict) -> tuple:
    """The symbols of one map in id order, and the first id. Refuses an id clash or gap."""
    by_id: dict = {}
    for symbol, ids in id_map.items():
        ids = ids if isinstance(ids, list) else [ids]
        if len(ids) != 1:
            raise ValueError(f"{config}: {map_key} gives {symbol!r} the ids {ids}, not one id")
        if ids[0] in by_id:
            raise ValueError(f"{config}: {map_key} gives id {ids[0]} to {by_id[ids[0]]!r} and {symbol!r}")
        by_id[ids[0]] = symbol
    first, last = min(by_id), max(by_id)
    gaps = sorted(set(range(first, last + 1)) - set(by_id))
    if gaps:
        raise ValueError(f"{config}: {map_key} has no symbol for the ids {gaps[:8]}")
    return [by_id[i] for i in range(first, last + 1)], first


def phonevits_table(config: Path, data: dict) -> dict:
    """The phone table and the grapheme table of a PhoneVITS voice (loom.cpp ADR-150).

    Refuses what the engine's grapheme reading cannot reproduce."""
    if not data.get("grapheme_id_map"):
        raise ValueError(f"{config}: a PhoneVITS config has a `grapheme_id_map` with one entry or more")
    phones, first_phone = _symbols_by_id(config, "phoneme_id_map", data["phoneme_id_map"])
    graphemes, first_id = _symbols_by_id(config, "grapheme_id_map", data["grapheme_id_map"])
    if first_phone != 0:
        raise ValueError(f"{config}: the first phone id is {first_phone}, not 0")
    if first_id < len(phones):
        raise ValueError(f"{config}: grapheme id {first_id} is not above the last phone id {len(phones) - 1}")
    for grapheme in graphemes:
        if len(grapheme) != 1 or unicodedata.normalize("NFC", grapheme) != grapheme:
            raise ValueError(f"{config}: the grapheme {grapheme!r} is not one NFC codepoint")
    if " " not in phones:
        raise ValueError(f'{config}: phoneme_id_map has no " ", the id each whitespace character gives')
    casing = data.get("text_casing", "ignore")
    if casing != "ignore":
        raise NotImplementedError(
            f"{config}: text_casing is {casing!r}; the engine reads the text with its case as written, "
            f"so this export accepts only 'ignore'")
    if data.get("inference", {}).get("add_diacritics"):
        raise NotImplementedError(
            f"{config}: inference.add_diacritics is true; the engine has no diacritizer, and written "
            f"text would reach the voice without the diacritics it was trained on")
    return {
        "symbols": phones,
        "ids": list(range(len(phones))),
        "grapheme_tokens": graphemes,
        "grapheme_first_id": first_id,
        "grapheme_space_id": phones.index(" "),
    }


def check_ids_fit(table: dict, n_rows: int) -> None:
    """An id at or past the embedding's row count reaches the engine as an out-of-range GET_ROWS.

    Grapheme ids index the same embedding as phone ids."""
    if max(table["ids"]) >= n_rows:
        raise ValueError(f"the phoneme map has id {max(table['ids'])}, but the embedding has {n_rows} rows")
    if "grapheme_tokens" in table:
        last = table["grapheme_first_id"] + len(table["grapheme_tokens"]) - 1
        if last >= n_rows:
            raise ValueError(f"the grapheme map has id {last}, but the embedding has {n_rows} rows")


def _is_vits(path: Path) -> bool:
    """Real structural check (BACKLOG.md P4.0.1): a Lightning `.ckpt` file whose state dict carries
    piper-VITS's own `model_g.`-prefixed generator weights.

    P4.0.1 filed VITS as explicit-only ("no self-describing config"), which probing the real checkpoint
    disproved: the `.ckpt` describes itself perfectly well, just in its state-dict key namespace rather
    than in a config blob. `model_g.`/`model_d.` is piper's own generator/discriminator split, and the
    Lightning marker keeps it from matching a bare state dict saved with the same prefixes.

    Both halves are needed because Matcha's checkpoint is *also* a Lightning `.ckpt` -- see
    `matcha_export._is_matcha` for the other side of that pair. Note the asymmetry with every other
    recognizer here: this one is handed a FILE (the checkpoint itself), not a model directory, matching
    `TTSVitsExportConfig.checkpoint_path`."""
    probe = probe_torch_checkpoint(path)
    if probe is None:
        return False
    if not {"pytorch-lightning_version", "state_dict"}.issubset(probe.strings):
        return False
    return any(key.startswith("model_g.") for key in probe.strings)


def _build_vits(path: Path, output_path: str) -> TTSVitsExportConfig:
    return TTSVitsExportConfig(architecture="vits_mil", output_path=output_path, checkpoint_path=str(path))


# ---- Upstream VITS (jaywalnut310/vits) checkpoints ----
#
# The architecture Piper forked: `piper_train.vits` is upstream's `models.py`/`modules.py`/
# `attentions.py` reformatted, with the same module tree and parameter names, so an upstream generator
# loads into Piper's `SynthesizerTrn` as it is and every trace patch above applies unchanged. What
# differs is everything AROUND the generator: upstream trains from a JSON config (`configs/*.json`) and
# saves `{"model": state_dict, ...}` with no `model_g.` prefix, it frames ids with `commons.intersperse`
# (a blank between phonemes and at both ends, no BOS/EOS ids), and its symbol table is keithito's.
#
# `text/symbols.py` of jaywalnut310/vits, which a checkpoint trained on espeak phonemes
# (`english_cleaners2`) indexes. Kept here rather than imported, because the checkpoint directories
# that ship it ship it as code; the export checks the embedding's row count against it.
VITS_SYMBOLS = (["_"] + list(';:,.!?¡¿—…"«»“” ')
                + list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                + list("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"))

# Upstream's own `inference.ipynb` defaults. A checkpoint's repo may state others (see the card).
VITS_NOISE_SCALE = 0.667
VITS_NOISE_SCALE_W = 0.8


def _upstream_vits_files(path: Path):
    """`(config.json, weights)` of an upstream-VITS checkpoint directory, or None. The weights are
    `model.pth` or upstream's own `G_<step>.pth`, exactly one of them."""
    path = Path(path)
    config = path / "config.json"
    if not path.is_dir() or not config.is_file():
        return None
    weights = [w for w in [path / "model.pth"] if w.is_file()] or sorted(path.glob("G_*.pth"))
    if len(weights) != 1:
        return None
    return config, weights[0]


@dataclass(kw_only=True)
class TTSUpstreamVitsExportConfig(TTSVitsExportConfig):
    """An upstream-VITS checkpoint directory: the same two phases and driver as Piper's, with the
    architecture read from the training config and upstream's framing. The directory is read when the
    config is made, if it is there; a config made over nothing keeps Piper's architecture, which is what
    the package-wide declaration checks build it for."""

    model_dir: str = ""
    checkpoint_path: str = ""
    # Read from the training config; upstream's own `configs/ljs_base.json` rate until then.
    sample_rate: int = 22050
    # `loom.tts.phoneme_style` (loom.cpp ADR-071), declared per checkpoint because it is measured per
    # checkpoint: Piper's full-size VITS heard ipa-dict's IPA better unfolded, and none is declared.
    phoneme_style: str = ""

    def __post_init__(self):
        import json

        super_post = getattr(super(), "__post_init__", None)
        if super_post is not None:
            super_post()
        files = _upstream_vits_files(Path(self.model_dir)) if self.model_dir else None
        if files is None:
            return
        config_path, weights = files
        config = json.loads(config_path.read_text())
        data, model = config["data"], config["model"]
        if int(data.get("n_speakers", 0)) > 1:
            raise NotImplementedError(
                f"{config_path} declares {data['n_speakers']} speakers; this export traces the "
                f"single-speaker path (no speaker embedding reaches the flow or the vocoder)")
        if not data.get("add_blank", True):
            raise NotImplementedError(
                f"{config_path} trains without `add_blank`; every upstream-VITS checkpoint seen so far "
                f"interleaves the blank, and this export declares only that framing")
        self.checkpoint_path = str(weights)
        self.sample_rate = int(data["sampling_rate"])
        self.hp = dict(
            n_vocab=len(VITS_SYMBOLS),
            spec_channels=data["filter_length"] // 2 + 1,
            segment_size=config["train"]["segment_size"] // data["hop_length"],
            n_speakers=1, gin_channels=model.get("gin_channels", 0),
            # `use_spectral_norm` is the discriminator's, which inference never builds.
            **{k: (tuple(map(tuple, v)) if k == "resblock_dilation_sizes" else
                   tuple(v) if isinstance(v, list) else v)
               for k, v in model.items() if k not in ("use_spectral_norm", "gin_channels")},
        )

    @classmethod
    def from_directory(cls, path: Path, output_path: str, **kwargs) -> "TTSUpstreamVitsExportConfig":
        kwargs.setdefault("noise_scale", VITS_NOISE_SCALE)
        kwargs.setdefault("noise_scale_w", VITS_NOISE_SCALE_W)
        return cls(architecture="vits_mil", output_path=output_path, model_dir=str(path), **kwargs)

    def load_model(self):
        """The `model` state dict, loaded strictly except for the posterior encoder: `enc_q` encodes
        a spectrogram in training only, and a release may strip it (Vaniq-Edge does)."""
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        sd = ckpt.get("model", ckpt)
        rows = sd["enc_p.emb.weight"].shape[0]
        if rows != len(VITS_SYMBOLS):
            raise ValueError(f"{self.checkpoint_path}: the text embedding has {rows} rows, upstream's "
                             f"symbol table {len(VITS_SYMBOLS)}; a different table needs its own symbols")
        model = SynthesizerTrn(**self.hp)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("enc_q.")]
        assert not missing and not unexpected, (missing, unexpected)
        return model

    def hparams(self) -> dict:
        hparams = {"sample_rate": self.sample_rate}
        if self.phoneme_style:
            hparams["tts.phoneme_style"] = self.phoneme_style
        return hparams

    def contract(self) -> dict:
        contract = super().contract()
        contract["sample_rate"] = self.sample_rate
        return contract

    def phoneme_table(self) -> dict:
        """keithito's table with `commons.intersperse(ids, 0)`: `[0, p1, 0, ..., pn, 0]`. Declared as
        Matcha's is (Matcha copied the same front end): the opening 0 is `bos`, every phoneme is followed
        by the blank, and `eos` stays -1 because the last blank already closes the sequence."""
        return {"symbols": list(VITS_SYMBOLS), "ids": list(range(len(VITS_SYMBOLS))),
                "bos": 0, "eos": -1, "blank": 0, "interleave_blank": True}

    __unchecked__ = {
        **TTSVitsExportConfig.__unchecked__,
        "model_dir": Unchecked("the checkpoint directory; its config is read in __post_init__ and its "
                               "weights load strictly but for the posterior encoder"),
        "sample_rate": Unchecked("the training config's `data.sampling_rate`; nothing in the weights "
                                 "states it"),
        "phoneme_style": Unchecked("a measured property of the checkpoint (see the field)"),
    }


def _is_upstream_vits(path: Path) -> bool:
    """A directory holding an upstream-VITS training config (`model.inter_channels`, `model.resblock`,
    `data.add_blank`) beside one generator checkpoint."""
    import json

    files = _upstream_vits_files(path)
    if files is None:
        return False
    try:
        config = json.loads(files[0].read_text())
    except (OSError, ValueError):
        return False
    model, data = config.get("model"), config.get("data")
    return (isinstance(model, dict) and isinstance(data, dict)
            and {"inter_channels", "resblock", "upsample_rates"} <= model.keys()
            and "add_blank" in data)


def _build_upstream_vits(path: Path, output_path: str) -> TTSUpstreamVitsExportConfig:
    return TTSUpstreamVitsExportConfig.from_directory(path, output_path)


# Abiray/Vaniq-Edge: an upstream-VITS checkpoint whose repo synthesises with its own defaults,
# `VaniqTTS.synthesize`'s `noise_scale=0.333, noise_scale_w=0.8` in its `inference.py` (and the same two
# in `onnx/inference_onnx.py`). Nothing machine-readable states them, so they are bound here, as
# DEFAULTS a caller may still override like Piper's.
#
# It was trained on espeak-ng's IPA (`english_cleaners2`), and at 8.9M parameters it does not hear
# through the door's conventions the way Piper's 31M VITS does: Whisper-small WER on 30 LibriSpeech
# sentences through the door, 2026-10-25, ipa-dict 174% as phonemized and 21.7% folded to espeak's,
# misaki 57% and 18.3%, the CMUdict lexicon folded 24.7% (9.8% on upstream's own espeak ids). So it
# declares the style.
VANIQ_NOISE_SCALE = 0.333
VANIQ_NOISE_SCALE_W = 0.8


def _is_vaniq_edge(path: Path) -> bool:
    """An upstream-VITS directory whose `inference.py` is Vaniq-Edge's (`class VaniqTTS`)."""
    script = Path(path) / "inference.py"
    return (_is_upstream_vits(path) and script.is_file()
            and "class VaniqTTS" in script.read_text(errors="replace"))


def _build_vaniq_edge(path: Path, output_path: str) -> TTSUpstreamVitsExportConfig:
    return TTSUpstreamVitsExportConfig.from_directory(
        path, output_path, noise_scale=VANIQ_NOISE_SCALE, noise_scale_w=VANIQ_NOISE_SCALE_W,
        phoneme_style="espeak")


def register(registry) -> None:
    from .registry import ModelRecognizer, TaskRegistryEntry

    registry.register(TaskRegistryEntry(
        task="text-to-speech",
        config_class=BaseMultiPhaseModelExportConfig,
        recognizers=[ModelRecognizer(name="vits", detect=_is_vits, build_config=_build_vits),
                     ModelRecognizer(name="vaniq-edge", detect=_is_vaniq_edge,
                                     build_config=_build_vaniq_edge),
                     # Every upstream-VITS directory, so it yields to a specific checkpoint's entry.
                     ModelRecognizer(name="vits-upstream", detect=_is_upstream_vits,
                                     build_config=_build_upstream_vits, fallback=True)],
    ))
