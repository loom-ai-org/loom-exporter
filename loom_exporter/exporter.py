import hashlib
import json
import math
import re
import os
from dataclasses import dataclass, field

import numpy as np
import sympy
from coremltools.converters.mil.mil import Block, Function, Operation, Var

from . import axes
from .driver_ir import (
    Argmax, Assign, BinOp, Break, Call, FieldAccess, If, Index, Len, Lit, Local, LocalDecl,
    LuaCodegen, OutputRef, RawBlock, RawExpr, Return, SubgraphCall, UnaryOp, Var as IRVar, While,
    check_subgraph_calls, validate,
)
from .driver_ir import Function as IRFunction
from .driver_builder import DriverContext, DriverScript
from .driver_components import (
    CALLER, CAUSAL_MASK_INPUT_NAMES, DEFAULTED, HOST_COMPUTED_INPUT_NAMES, MASK, NOISE, POSITION,
    POSITION_INPUT_NAMES, SYNTHESIZED_BUILDERS, ArgmaxEpilogue, ChainStage, CtcGreedyEpilogue,
    DriverInputs, ModularChain,
    DriverReturn, MonolithicCall, PrefillDecodeLoop, TokenLabelsEpilogue,
)
from .pad_axes import pad_weight_axes
from .passes import apply_loom_mil_passes
from .quant_flavours import PER_CHANNEL_KEY, ggml_type_name, is_per_channel, quantize_q8_0_per_channel
from .shape_expr import (
    as_expr, floor_div, has_dynamic_symbol, render, sub_dynamic_symbols,
)
from .symbols import DYNAMIC_SYMBOL_RE
from .topology_ops import TopologyContext, lookup_topology_rule
from .topology_cse import eliminate_common_subexpressions
from .value_facts import ValueFacts, is_const_producer, static_array, static_scalar, static_value

def _binding_kind(name: str, noise_inputs=(), defaulted_inputs=()) -> str:
    """How the driver obtains one traced-model input: computed host-side, or read from the caller.

    The two host-computed sets live in `driver_components.py` alongside the component that acts on
    them (P4.0.6/C.2). A traced model's own `cache_position`/`position_ids`/`attention_mask` inputs
    exist because passing them explicitly is what keeps the sequence length genuinely dynamic under
    `torch.jit.trace`; the driver knows `n_tokens`/`n_past` and fills them in, so a caller never has to
    know they are there.

    The third host-computed kind is NAMED BY THE EXPORT rather than by a set of names here, and the
    difference is real: `cache_position` is `cache_position` in every model that has one, while a noise
    leaf is whatever its wrapper called it and carries a per-input length ratio only the export knows.
    Guessing it from a name would be guessing the ratio too.

    The fourth kind is named by the export for the same reason, and is a CALLER binding with a fallback
    rather than a host-computed one: the caller may set it, and the value it falls back to is a fact
    about the checkpoint (family 5's prompt row ids) that nothing about the name could supply."""
    if name in noise_inputs:
        return NOISE
    if name in defaulted_inputs:
        return DEFAULTED
    if name in POSITION_INPUT_NAMES:
        return POSITION
    if name in CAUSAL_MASK_INPUT_NAMES:
        return MASK
    return CALLER


#: How much of a tensor `_payload_digest` reads at a time. 8 MiB: large enough that the per-chunk
#: overhead is noise against a multi-GB weight set, small enough that a memmapped spill stays paged.
_DIGEST_CHUNK_BYTES = 8 << 20


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _payload_digest(array: np.ndarray) -> str:
    """The content address of one tensor's on-disk payload: its dtype and shape, then its bytes.

    Streamed in chunks rather than hashed as one `tobytes()`, which is not a micro-optimisation
    (BACKLOG.md P5.0): under `--isolate-phases` a weight reaching here is a `np.memmap` over a phase's
    spill file, and `tobytes()` would fault the whole tensor into anonymous memory to hash it -- the
    exact cost the spill exists to avoid, paid one tensor at a time instead of all at once. A chunked
    read leaves the pages evictable.
    """
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode("ascii"))
    hasher.update(str(array.shape).encode("ascii"))
    flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    for start in range(0, flat.size, _DIGEST_CHUNK_BYTES):
        hasher.update(flat[start:start + _DIGEST_CHUNK_BYTES].tobytes())
    return hasher.hexdigest()


PAD_AXES_CHOICES = ("auto", "off")
PAD_WEIGHTS_KEY = "loom.pad.weights"
PAD_OUT_KEY = "loom.pad.out_features"
PAD_IN_KEY = "loom.pad.in_features"


@dataclass
class WeightPacking:
    """What `pack_weights` did, and -- via `raw_dtypes` -- which names it has already done it to.

    **Why this is a record rather than local variables in `write_gguf`** (BACKLOG.md P5.0). Packing
    used to happen once, over the merged weight dict, at write time; a multi-phase export therefore
    carried every phase's weights at full F32 width from the moment that phase converted until the
    last one had, which is a sum over phases of the quantity the export is trying to bound. Packing is
    per-phase now, so the counters a caller sees at the end are accumulated from N packings rather
    than computed in one, and `raw_dtypes` is what makes a second pack over an already-packed weight a
    no-op instead of a quantization of quantized bytes.

    `raw_dtypes` is keyed by every packed name (value `None` for one left in its float form), so
    membership -- not truthiness -- is the "already packed" test.
    """

    #: {weight name: the GGML type it was packed to, or None if it was left as-is}. Its KEYS are the
    #: packed set; `write_gguf` reads the values back as `add_tensor`'s `raw_dtype`.
    raw_dtypes: dict = field(default_factory=dict)
    n_folded: int = 0
    #: Eligible by OP and declined for SHAPE -- a different question from `n_folded` and reported
    #: separately, because merging the two is what made the original cause unfindable. See
    #: `_fold_conv_kernels_for_quantization`.
    n_declined_shape: int = 0
    #: Bytes, not just tensor counts, because the count answers the wrong question. A convolutional
    #: model can report "44 tensor(s) quantized" and have shrunk by a fifth, since the weights that
    #: dominate it are conv kernels and those were not eligible -- see `_collect_mul_mat_weight_names`.
    #: What tells a caller that is the FRACTION of the file that actually moved, which is these three.
    quantized_bytes_before: int = 0
    quantized_bytes_after: int = 0
    float_bytes_total: int = 0
    #: The names written per channel at `--quantize Q8_0_PC` (ADR-076): the rest of its Q8_0 tensors are
    #: ordinary blocks. `write_gguf` lists these under `loom.quantize.per_channel`.
    per_channel: set = field(default_factory=set)
    #: {name: (true out_features, true in_features or 0 for a bias)} for every tensor the axis pad
    #: widened (ADR-081). `write_gguf` lists them under `loom.pad.*` so a tool reading a weight by name
    #: can strip the zeros.
    padded: dict = field(default_factory=dict)

    @property
    def n_quantized(self) -> int:
        return sum(1 for qtype in self.raw_dtypes.values() if qtype is not None)

    def absorb(self, other: "WeightPacking") -> "WeightPacking":
        """Fold a phase's packing into this one. Names cannot collide -- every multi-phase weight
        carries its own phase's `{func_name}.` prefix, which `MultiPhase.export` re-checks against the
        merged topologies rather than trusting."""
        self.raw_dtypes.update(other.raw_dtypes)
        self.n_folded += other.n_folded
        self.n_declined_shape += other.n_declined_shape
        self.quantized_bytes_before += other.quantized_bytes_before
        self.quantized_bytes_after += other.quantized_bytes_after
        self.float_bytes_total += other.float_bytes_total
        self.per_channel |= other.per_channel
        self.padded.update(other.padded)
        return self


def write_phoneme_table(w, table: dict) -> None:
    """`tokenizer.ggml.*` for a phoneme vocabulary; `loom::PhonemeVocab` reads it back."""
    from gguf import GGUFValueType

    symbols, ids = table["symbols"], table["ids"]
    tokens = [f"<unused{i}>" for i in range(max(ids) + 1)]
    for symbol, token_id in zip(symbols, ids):
        tokens[token_id] = symbol
    w.add_string("tokenizer.ggml.model", "phonemes")
    w.add_array("tokenizer.ggml.tokens", tokens)
    # The assembly around the lookup, which is a property of this checkpoint and not of the
    # table: piper builds [BOS, p1, blank, p2, ..., pn, blank, EOS]. Declared so the engine
    # applies it and no caller reimplements it.
    w.add_int32("tokenizer.ggml.phoneme.bos_id", int(table["bos"]))
    w.add_int32("tokenizer.ggml.phoneme.eos_id", int(table["eos"]))
    w.add_int32("tokenizer.ggml.phoneme.blank_id", int(table["blank"]))
    w.add_bool("tokenizer.ggml.phoneme.interleave_blank", bool(table["interleave_blank"]))
    # piper-phonemize's build puts a blank right after BOS as well; a model trained through it
    # declares so. Written only when true, so every file before this key is byte-identical.
    if table.get("blank_after_bos"):
        w.add_bool("tokenizer.ggml.phoneme.blank_after_bos", True)
    # A PhoneVITS voice: one id space of phones (0) and graphemes (1), the same character
    # possibly in both. The grapheme lookup reads the kinds; text mode frames with no blanks.
    if "symbol_kinds" in table:
        w.add_key_value("tokenizer.ggml.phoneme.symbol_kinds", table["symbol_kinds"],
                        GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT8)
        w.add_int32("tokenizer.ggml.phoneme.word_blank_id", int(table["word_blank"]))
        w.add_string("tokenizer.ggml.phoneme.text_casing", table["text_casing"])
        w.add_string("loom.model.engine", "phonevits")
        w.add_array("loom.text.input_modes", table["input_modes"])
        w.add_string("loom.text.phoneme_type", table["phoneme_type"])


class LoomGGUFExporter:
    # A mapping from standard/custom MIL op_types to Loom's C++ register_op primitives.
    OP_MAP = {
        "add": "ADD",
        "sub": "SUB",
        "mul": "MUL",
        "div": "DIV",
        "real_div": "DIV",
        # `floor_div` (PyTorch `//`) is genuinely NOT the same op as `real_div` -- it floors the
        # quotient. Mapping it to the same plain "DIV" primitive as `real_div` silently dropped that
        # floor -- confirmed as a real, load-bearing bug on Conformer-CTC's NeMo-style `calc_length()`
        # subsampled-length formula (BACKLOG.md): the resulting fractional "current_lengths" value
        # (32.5 instead of 33) fed a `LESS` comparison that incorrectly zeroed out the last valid
        # subsampled frame via the CNN-subsampling padding mask, corrupting the entire encoder output
        # from the very first conv stage onward. See op_floor_div (src/ops/primitives_basic.cpp) for why
        # this can't just be a MIL-graph-level FLOOR node instead: coremltools' own tracing had already
        # eliminated the standalone `torch.floor()` op as a no-op for the specific dummy trace length
        # used, so `floor_div` is the only place this exporter can still recover the real semantics.
        "floor_div": "FLOOR_DIV",
        "matmul": "MUL_MAT",
        "relu": "RELU",
        "gelu": "GELU",
        "silu": "SILU",
        "softmax": "SOFTMAX",
        "reshape": "RESHAPE",
        "transpose": "PERMUTE",
        "concat": "CONCAT",
        "gather": "GET_ROWS",
        "reduce_mean": "MEAN",
        "layer_norm": "LAYER_NORM",
        # No "rms_norm" entry, deliberately: MIL has no such op (its only *norm* core ops are
        # batch/instance/l2/layer/local_response), so this mapped an op that could never arrive, and
        # would have emitted a `RMS_NORM` node with no `eps` attr -- which the engine raises on -- if one
        # ever did. RMS normalization reaches the primitive through `passes.py`'s fuse_rms_norm and the
        # `loom_rms_norm` rule in topology_ops.py instead.
        "sigmoid": "SIGMOID",
        "tanh": "TANH",
        "exp": "EXP",
        "sin": "SIN",
        "cos": "COS",
        "atan": "ATAN",
        "atan2": "ATAN2",
        "floor": "FLOOR",
        # VoxCPM2's scalar quantizer. ggml's is `roundf` (ties away from zero), torch's ties to even: see
        # `op_round` in the engine for why no oracle can tell them apart.
        "round": "ROUND",
        "clamp": "CLAMP",
        "pow": "POW",
        "square": "SQR",  # MIL's dedicated unary x**2 op (e.g. SnakeBeta's torch.pow(x,2)) -- ggml
                          # already has this exact primitive (SQR), just wasn't wired into OP_MAP yet
                          # (same category of gap as the pre-existing sqrt/log entries above).
        "rsqrt": "RSQRT",
        "sqrt": "SQRT",
        "softplus": "SOFTPLUS",  # ggml already has this primitive (used by e.g. Mish = x*tanh(softplus(x))
                                 # in Matcha-TTS's/SupertonicTTS's own bespoke conversions); just wasn't
                                 # wired into OP_MAP yet, same category of gap as "square"/sqrt/log above.
        "log": "LOG",
        "logical_and": "MUL",
        "shape": "SHAPE",
        "range_1d": "RANGE_1D",
        "expand_dims": "RESHAPE",
        "squeeze": "RESHAPE",
        "less_equal": "LESS_EQUAL",
        "greater_equal": "GREATER_EQUAL",
        "less": "LESS",
        "greater": "GREATER",
        "equal": "EQUAL",
        "not_equal": "NOT_EQUAL",
        "logical_not": "NOT",
        "select": "SELECT",
        "abs": "ABS",
        "neg": "NEG",
        "sign": "SIGN",
        "minimum": "MINIMUM",
        "maximum": "MAXIMUM",
        "reduce_sum": "REDUCE_SUM",
        "identity": "IDENTITY",
        # Specialized Loom dialect ops:
        "loom_fused_attention": "ATTENTION",
        "loom_spline": "RQ_SPLINE_INVERSE",
        "loom_rope": "ROPE",
        "loom_group_norm": "GROUP_NORM",
        "loom_istft": "ISTFT",
        "loom_stft": "STFT",
    }

    def __init__(self, program, **kwargs):
        import os
        self.program = program
        self.kwargs = kwargs
        self.weights = {}
        self.topologies = {}
        # The fused-node geometry behind `topologies` when this exporter has no `program` of its own --
        # the multi-phase case, where each phase was converted by its own exporter and only the finished
        # topologies were handed over. `{kind: [(op name, geometry tuple), ...]}` as
        # `fused_geometry()` returns it, accumulated across phases by `decomposition.MultiPhase` and
        # read by `_kv_cache_geometry`/`_conv_state_geometry`, which is how a KV-cached phase's cache
        # geometry still reaches the GGUF. Empty for every other path.
        #
        # Was the phase PROGRAMS until P5.0's first reduction. Holding them was what made peak memory a
        # sum over phases: a MIL program's constants are the phase's whole parameter set, and they are
        # the only thing the torch module's own tensors are still shared with, so keeping one program
        # per phase pinned every phase's weights twice over for the sake of these few integers.
        self.phase_geometry = {}
        # What `pack_weights` has already turned into on-disk bytes, and the counters the export
        # reports at the end. A multi-phase export packs each phase as it converts and hands the
        # phase's packing to the output exporter's (`absorb`), so this is either one packing or a sum
        # of N -- and either way it is what `write_gguf` reads `add_tensor`'s `raw_dtype` out of.
        self.packing = WeightPacking()
        # {declared input name: window}, filled by `_route_windowed_masks` as each topology is
        # generated and read by the driver assembly, which is what turns a synthesized mask input into
        # a `loom.causal_mask(n_tokens, n_past, window)` call (BACKLOG.md P4.0.11a).
        self.mask_windows = {}
        # The built driver (`driver_builder.DriverScript`: top-level prelude chunks + the entry
        # function), set by whichever of the three paths `export()` dispatches to. Was a bare
        # `IRFunction` until P4.0.6/C.2 -- a driver is a Lua module, not a function, and the two
        # synthesized paths now reach it through a `DriverBuilder` rather than building it inline.
        self.driver_script = None
        # Whether this export writes weights into ONE flat namespace instead of prefixing each with its
        # own topology's name (`{func_name}.{weight}`). Read by `topology_ops.py` in 8 places, always as
        # `func_name == "main_topology" or self.flat_namespace`.
        #
        # Was `profile` ("monolithic"/None) until BACKLOG.md P4.0.3's rename. That name described the
        # caller's export shape rather than the switch's effect, and it carried a second, unrelated
        # meaning: `profile is None` also used to enable the bespoke hand-built-Program path, which is
        # now decided structurally by `is_bespoke` alone (no caller ever passed a profile to suppress
        # it -- both are checked in `export()`). The correlation is real but partial: a flattened
        # single-topology export wants a flat namespace, while a modular or multi-phase export needs its
        # per-function prefixes, which is why those paths simply leave this False.
        self.flat_namespace = bool(kwargs.get("flat_namespace"))
        self.output_path = kwargs.get("output_path") or os.environ.get("LOOM_OUTPUT_PATH", "model.gguf")
        self.quantize = kwargs.get("quantize") or os.environ.get("LOOM_QUANTIZE", None)
        # Weights a family keeps at F32 whatever `quantize` asks for, by their written name. For a
        # tensor that is eligible by op and by shape but whose precision the model cannot spare: a DFT
        # basis feeding a log (WakeHuBERT), where F16's 11-bit mantissa in a near-empty bin moves the
        # log by more than the quantized layers after it do. Every name must exist (`pack_weights`
        # raises otherwise), so a renamed tensor cannot silently fall out of its exemption.
        self.keep_float = frozenset(kwargs.get("keep_float") or ())
        # The weights of a family's float phases (`float_phases`, Paradee's ALBERT): kept float like
        # `keep_float`, but not required to exist -- a phase's names include constants the passes after
        # it fold away, which this export then does not write.
        self.float_weights = frozenset(kwargs.get("float_weights") or ())
        # A family's opt-in to quantizing tables read only through GET_ROWS, which `quantize` otherwise
        # leaves at F32 (they are nobody's MUL_MAT operand). ggml gathers rows out of a packed table
        # directly and the engine serves that path bit-exactly (ADR-075). Opt-in rather than the
        # default because turning it on moves every quantized export that has an embedding: it exists
        # for a multi-phase export whose TIED table is two names, one per phase (`{phase}.{weight}`),
        # so the head's copy quantizes and the embedding's stays F32 beside it -- oruk-loop-153M's
        # 303 MB of a 546 MB Q8_0 file. Quantized alike, the two copies are identical bytes and the
        # content addressing in `write_gguf` stores them once.
        self.quantize_gathered = bool(kwargs.get("quantize_gathered"))
        # ADR-081: zero-pad weight axes to what the kernels need ("auto") or write them as traced
        # ("off", the escape hatch). An export with every axis aligned is byte-identical either way.
        self.pad_axes = kwargs.get("pad_axes") or os.environ.get("LOOM_PAD_AXES") or "auto"
        if self.pad_axes not in PAD_AXES_CHOICES:
            raise ValueError(f"pad_axes={self.pad_axes!r}: expected one of {PAD_AXES_CHOICES}")
        # {topology name: {var name: MIL Var}}, kept by `generate_graph_topology` for the axis pad, which
        # needs an unpadded tensor's symbolic shape to slice its padded rows back. Vars rather than
        # shapes so only the few slice points it asks about pay for `get_var_info`.
        self.topology_vars = {}
        # This topology's ONE true dynamic quantity's real name (EXPORT-ROADMAP.md R1, axes.py) --
        # "n_tokens" unless the caller says otherwise. The engine's own dynamic-shape support is
        # genuinely single-axis (see get_var_info's own docstring): every symbolic dim ordinarily
        # collapses to whichever single symbol this names, which SymbolEnv resolves at build time.
        # Conformer-CTC/Parakeet declare "n_samples" here (raw audio samples, never a token count);
        # Kokoro's decoder_vocoder phase declares "n_enc_frames" (see `declared_axes` below for why that
        # phase ALSO needs more than just this one name).
        self.root_axis = kwargs.get("root_axis") or "n_tokens"
        # {raw MIL symbol string (e.g. "is531") -> replacement expression (e.g. "2*n_enc_frames")},
        # resolved from the human-facing `declared_axes` kwarg ({input name: {torch axis: expression}})
        # against `program`'s own real traced Vars -- see `_resolve_declared_axes`. Needed whenever a
        # topology has more than one independently-varying dynamic axis (first hit by Kokoro's
        # "decoder_vocoder" phase: asr's own frame count vs. f0_curve/n_curve's fixed-2x/noise_in's
        # fixed-600x/wsum's fixed-600x+20 lengths -- none of these are op-derived from asr, they're
        # independently-traced LEAF inputs, so there's no data-flow path this exporter could use to
        # infer the ratio on its own). A caller who DOES know the real ratio (because it's inherent to
        # how their own wrapper module's forward() signature is shaped, not something recoverable from
        # the graph) declares it per input name and axis position; this exporter looks up the input's
        # own real MIL symbol so nothing here is guessed from string patterns.
        self._axis_overrides = self._resolve_declared_axes(program, kwargs.get("declared_axes"))
        self._validate_input_axes(program)
        # The one place any "what is this Var's compile-time value?" question gets answered, for both
        # this class and the op-handler table -- see value_facts.py's own module docstring.
        self.facts = ValueFacts(self)
        # Set by `_ensure_mil_passes_applied` the first time it runs (or decides not to, for the
        # bespoke/MockOperation workflow) -- see that method's own docstring.
        self._mil_passes_applied = False

    def _resolve_declared_axes(self, program, declared_axes):
        """`{input name: {torch axis: expression}}` -> `{raw MIL symbol name: expression}`, by reading
        each named input's own real traced shape out of `program`'s main function. Moves the "read the
        real symbol off the traced Var" step (`export_kokoro_mil.py`'s own former `root_symbol()`
        helper) inside the exporter, so a caller declares an axis by input name and position -- a
        first-class fact about the model, matching R1's design sketch -- rather than by a raw
        coremltools-internal symbol string it has to extract itself."""
        if not declared_axes or program is None:
            return {}
        main_func = getattr(program, "functions", {}).get("main")
        if main_func is None:
            return {}
        overrides = {}
        for input_name, per_axis in declared_axes.items():
            input_var = main_func.inputs.get(input_name)
            if input_var is None or input_var.shape is None:
                raise KeyError(
                    f"declared_axes: no input {input_name!r} in the traced program's main function"
                )
            for axis, expr in per_axis.items():
                dim = input_var.shape[axis]
                # A declaration for an axis that isn't actually dynamic is dead code that reads as
                # live: `str(4000)` is a perfectly good dict key that no MIL symbol will ever match, so
                # without this the entry would silently do nothing (BACKLOG.md P4.0.2).
                if not has_dynamic_symbol(dim):
                    raise ValueError(
                        f"declared_axes: {input_name!r} axis {axis} is static ({dim}), so declaring it "
                        f"as {expr!r} would have no effect -- either make that axis a ct.RangeDim in "
                        f"this phase's mil_inputs, or drop the declaration"
                    )
                overrides[str(dim)] = expr
        self._reject_shared_symbol_overrides(program, declared_axes, overrides)
        return overrides

    def _reject_shared_symbol_overrides(self, program, declared_axes, overrides):
        """An override keyed on a symbol that ANOTHER, undeclared input also carries rewrites that input
        too, silently.

        `_sub_symbol` substitutes per raw MIL symbol, not per input -- so declaring one input's axis
        moves every input sharing its `ct.RangeDim` instance. For the axes `declared_axes` was written
        for (Kokoro's f0_curve/n_curve/noise_in/wsum) the question never arises: those are independently
        traced leaves with their own range dims and their own symbols.

        Where it does arise is the causal-LM family, whose `tokens`/`cache_position`/`attention_mask`
        share ONE `ct.RangeDim` deliberately (see `causal_lm_export.build_trace`) -- so the obvious way
        to give the fused mask its own `n_kv` axis is to declare it here, and the obvious way is wrong:
        it would retype `tokens` and `cache_position` as well. That is why `axes.N_KV` is applied to the
        emitted topology instead, and why this raises rather than letting the attempt look like it
        worked."""
        if not overrides:
            return
        declared_sites = {
            (input_name, axis)
            for input_name, per_axis in declared_axes.items()
            for axis in per_axis
        }
        collisions = {}
        for input_name, axis, symbol_name in self._input_axis_symbols(program):
            if symbol_name in overrides and (input_name, axis) not in declared_sites:
                collisions.setdefault(symbol_name, []).append(f"{input_name}[{axis}]")
        if not collisions:
            return
        detail = "; ".join(
            f"{sym} (declared as {overrides[sym]!r}) is also carried by {', '.join(where)}"
            for sym, where in sorted(collisions.items())
        )
        raise ValueError(
            f"declared_axes: {detail}. Substitution is per MIL symbol, not per input, so this "
            f"declaration would silently retype those inputs too -- inputs sharing one ct.RangeDim "
            f"instance cannot be given different axes here. If this is a fused causal LM's mask, its "
            f"'n_kv' axis is applied to the emitted topology after fusion instead (axes.N_KV); "
            f"otherwise give the input its own ct.RangeDim in this phase's mil_inputs."
        )

    def _input_axis_symbols(self, program):
        """`[(input name, axis index, raw MIL symbol name)]` for every dynamic axis of every declared
        input of `program`'s main function.

        Returns `[]` rather than raising for anything that has no such function to read: no program at
        all (the write-only exporter `multi_phase_export.export()` builds to merge already-generated
        topologies), or a modular-blueprint Program, which has one Function per submodule and no "main"
        (see `export()`). The modular path therefore gets no axis validation -- a real limit of this
        check, not an oversight: `apply_modular_export` synthesizes its own leaf inputs and their axes
        rather than taking them from a caller."""
        main_func = getattr(program, "functions", {}).get("main") if program is not None else None
        if main_func is None:
            return []
        found = []
        for input_name, input_var in (main_func.inputs or {}).items():
            shape = getattr(input_var, "shape", None)
            if shape is None:
                continue
            for axis, dim in enumerate(shape):
                for free in as_expr(dim).free_symbols:
                    if DYNAMIC_SYMBOL_RE.fullmatch(free.name):
                        found.append((input_name, axis, free.name))
        return found

    def _validate_input_axes(self, program):
        """Every dynamic input axis must be accounted for: either declared via `declared_axes`, or
        carrying the SAME MIL symbol as every other undeclared one, in which case it is this topology's
        `root_axis`.

        This is the rule the exporter has always relied on and never checked (BACKLOG.md P4.0.2).
        `_sub_symbol` rewrites any symbol it wasn't given an override for into `root_axis`, so two
        genuinely independent dynamic quantities silently collapse into one name and the emitted shape
        expressions are wrong -- not malformed, just wrong, which no downstream gate catches. The fix
        callers already use is one of two things, and the error says both: share a single `ct.RangeDim`
        INSTANCE across inputs that really do move together (coremltools then gives them one symbol, as
        `causal_lm_export`'s tokens/cache_position/attention_mask do deliberately), or declare the real
        relationship (as Kokoro's `decoder_vocoder` phase does for f0_curve/n_curve/noise_in/wsum, whose
        lengths are fixed multiples of `asr`'s and are not derivable from the graph).

        **`axes.N_KV` is deliberately invisible here, and that is not a hole.** A fused causal LM's mask
        carries `n_kv` in the *emitted topology*, applied after `fuse_loom_attention` by
        `_retype_fused_mask_input`. It cannot come from the trace at all -- two independent `ct.RangeDim`s
        over one attention block fail coremltools' type inference (KV-CACHE.md §2) -- so the traced
        program a fused causal LM presents to this check still has exactly one dynamic symbol, and passes
        it for the same reason it always did."""
        uncovered = {}
        for input_name, axis, symbol_name in self._input_axis_symbols(program):
            if symbol_name in self._axis_overrides:
                continue
            uncovered.setdefault(symbol_name, []).append(f"{input_name}[{axis}]")
        if len(uncovered) <= 1:
            return
        groups = "; ".join(f"{sym} -> {', '.join(where)}" for sym, where in sorted(uncovered.items()))
        raise ValueError(
            f"this topology has {len(uncovered)} independent dynamic input axes, but only one can be "
            f"the root axis ({self.root_axis!r}); the rest would silently collapse onto it. Found: "
            f"{groups}. Either share one ct.RangeDim instance across inputs whose lengths always match, "
            f"or declare the others via declared_axes={{input: {{axis: expression}}}}."
        )

    def _sub_symbol(self, dim):
        """Replaces every symbolic MIL dim (e.g. "is531") in `dim` with its `self._axis_overrides`
        entry if the caller declared one for that exact raw symbol, else this topology's own
        `self.root_axis`. See `root_axis`/`declared_axes`' own docstrings in __init__.

        Substitution happens on the sympy expression MIL itself handed us -- coremltools' own `Symbol`
        subclasses `sympy.Symbol`, so a compound dim like `4*is2 + 20` keeps its algebra rather than
        being rebuilt from its printed form (see shape_expr.py's module docstring)."""
        return sub_dynamic_symbols(dim, self._axis_overrides, default=self.root_axis)

    def safe_name(self, name: str) -> str:
        """
        Sanitizes MIL SSA variable/op names to be safe for Lua identifiers
        by replacing characters like %, ., / and prepending _ if starts with a digit.
        """
        for c in "%./-+$#@!&*()[]{}|<>?;:":
            name = name.replace(c, "_")
        if name and name[0].isdigit():
            name = "_" + name
        return name

    def _infer_dynamic_dim_expr(self, var, torch_axis, _seen=None):
        """Memoizing entry point for the shape-expression walk below, returning a **sympy expression**
        (or None) -- see `ValueFacts.dim_expr` for why the memo is load-bearing rather than an
        optimization, and shape_expr.py for why the walk composes algebra rather than strings. `_seen`
        is accepted and ignored (every recursive call site still threads it; the walk itself has had no
        cycle guard since a29ffe5)."""
        return self.facts.dim_expr(var, torch_axis)

    def _infer_dynamic_dim_expr_uncached(self, var, torch_axis, _seen=None):
        """
        Best-effort derivation of the REAL SymbolEnv expression for one symbolic MIL shape dimension, by
        walking `var`'s own producer chain backward through ops that are known to either preserve or
        transform that dimension via a real formula -- rather than `get_var_info`'s default of collapsing
        every symbolic dim straight to the bare string "n_tokens".

        That default is correct when the symbol is a pure pass-through of the topology's one true dynamic
        input (the common case, and the only one exercised before this), but wrong when a real
        *derived* quantity is involved -- confirmed on Conformer-CTC's STFT-via-CONV_1D mel frontend:
        `torch.stft`'s conv-based framing turns the raw sample count ("n_tokens") into a frame count via
        `floor((n_tokens + 2*pad - kernel) / stride) + 1`, a materially different number
        (101 vs. 16000 for a 1-second clip) that a bare substitution silently gets wrong -- not a syntax
        error, a wrong shape fed straight into a RESHAPE/CONV_1D_DW/etc. downstream.

        Deliberately narrow and safe to fail out of: only handles `cast` (pure alias, recurse unchanged)
        and `conv` (real 1D/2D stride/pad/kernel formula, recursing into the same spatial axis of its own
        `x` input) -- any other producer, or a producer this walk can't fully explain, falls back to
        `get_var_info`'s original bare-substitution behavior, so every case this doesn't specifically
        understand is byte-identical to before this method existed.

        Returns a **sympy expression** (see shape_expr.py), not a string: MIL hands this walk sympy
        objects to begin with (`coremltools...mil.Symbol` subclasses `sympy.Symbol`), and composing the
        conv/pool/pad formulas below as algebra rather than as f-strings is what lets an expression like
        `floor(1 * n_tokens * 512 / 512)` collapse back to `n_tokens` instead of accumulating into the
        unreadable nested-`floor` strings this used to emit. Rendering into the engine's expression
        language happens once, where a shape attribute is actually emitted (`get_var_info`), so an
        expression the engine could not parse raises there -- naming the construct -- rather than
        shipping inside a GGUF and failing at model load.
        """
        # No cycle guard: MIL/SSA graphs are acyclic by construction (an op's inputs always name EARLIER-
        # defined vars, never itself), so a genuine infinite loop here isn't possible. A guard keyed on
        # `id(var)` alone WAS added once, then found to actively corrupt correct answers instead -- the
        # "concat" case just above is the first branching walk in this function (recursing into multiple
        # operands from one call), and two operands legitimately sharing a common upstream ancestor (a
        # real DAG diamond, not a cycle -- confirmed on Kokoro's SineGen: `rad0.unsqueeze(1)` and
        # `rad_values[:,1:,:]` both trace back to the SAME `rad_values` var) would hit a per-walk `_seen`
        # set's SECOND visit and silently return None, exactly the bug already root-caused and fixed the
        # identical way in `facts.scalar_expr`'s own cycle guard for VITS (see BACKLOG.md).
        if var.shape is None or torch_axis >= len(var.shape):
            return None
        dim = var.shape[torch_axis]
        if not has_dynamic_symbol(dim):
            return as_expr(dim)

        op = var.op
        if op is None:
            # A genuine (sub)function input with no producer -- ordinarily this IS the topology's own
            # `root_axis` (e.g. "waveform" itself), but not always: a topology with more than one
            # independently-traced dynamic LEAF input (Kokoro's "decoder_vocoder" -- see
            # `declared_axes`' own docstring in __init__) has NO data-flow path here to tell that apart
            # from the ordinary case, so an explicit caller-declared axis always wins when present.
            return self._sub_symbol(dim)

        _UNARY_PASSTHROUGH_OPS = {
            "cast", "log", "exp", "sqrt", "rsqrt", "abs", "neg", "sign", "floor", "round", "clamp", "clip",
            "tanh", "sigmoid", "relu", "gelu", "softplus", "identity", "softmax", "logical_not", "silu",
            "leaky_relu", "cumsum", "atan", "sin", "cos", "square",
            # `elu` is EnCodec's, and it arrived with the same failure every entry above was added
            # for: the walk stops at the first op it does not know, falls back to the bare root axis,
            # and the export succeeds with a wrong length. Its decoder puts one between every
            # transposed convolution and the block that follows, so without this the FIRST upsampling
            # stage is the last one whose length is related to the root.
            "elu",
            # `loom_scale` is this exporter's OWN dialect op -- `lower_reduce_mean` rewrites every
            # `reduce_mean` into `reduce_sum` + this -- and it divides by a compile-time constant, so it
            # preserves every axis exactly. It has been missing for as long as the op has existed, which
            # means the walk stops dead at every lowered `reduce_mean` and falls back to the bare root
            # axis. Family 5 found it: `x.mean(dim=2, keepdim=True)` one op upstream of a position
            # table, where the answer came out as one row per audio SAMPLE.
            "loom_scale",
            # `batch_norm` is per-channel affine, so every axis passes through. It is absent from every
            # export before family 13 because coremltools folds a batch norm into the convolution that
            # feeds it -- and speechbrain's `TDNNBlock` is conv -> ReLU -> batch norm, so its norms
            # survive as ops. ECAPA's first export lost the frame count at the first one and every
            # downstream frame axis, the Res2Net split's included, came out as `n_samples`.
            "batch_norm",
            # This exporter's own dialect ops whose type is their `x`'s (dialect.py: `return
            # self.x.sym_type`). `loom_rms_norm` cost VoxCPM2 its token axis: its feature encoder reads
            # `h[:, 0, :]` after a norm, MIL mints a fresh symbol for that slice, and this walk stopped
            # at the norm -- so `feat_encode` was exported as ONE row whatever `n_tokens` was, and every
            # call failed at the first retained copy. It had been missing since the op existed; VoxCPM2
            # only reached it when `fuse_rms_norm` learned `x * x` (exporter 94416f4, 2026-11-12) and its
            # norms started fusing. `loom_rope` and `loom_spline` are the same kind of op, waiting to
            # fail the same way at the first shape-derived slice downstream of one.
            "loom_rms_norm", "loom_rope", "loom_spline",
        }
        if op.op_type in _UNARY_PASSTHROUGH_OPS:
            # Pure unary, shape-preserving ops -- the axis's real expression is whatever its single
            # input's already is. Needed for the SAME reason the elementwise-broadcast case is: a chain
            # like log(x+eps) sitting between the true dynamic source and a "shape" op that reads this
            # var's real (built) tensor dimensions back out (confirmed on Conformer-CTC's mel-frontend
            # length tracking -- `gather(shape(real_div(...(log(...(matmul with the STFT conv's own
            # output)...)))))` -- every one of those intermediate unary ops needed to be walked through,
            # not just the ones this file happened to hit first).
            #
            # `square` and `clip` were the next two, found by GigaAM v3 (BACKLOG.md P4.2) and both from
            # the same three lines of mel frontend. `spec.abs()` on a COMPLEX tensor lowers to
            # `sqrt(square(re) + square(im))`, so a `.abs()`-based magnitude puts a `square` immediately
            # downstream of the STFT conv whose frame-count formula this walk exists to derive -- and
            # `torch.clamp` converts to MIL's `clip`, not to `clamp`, so the entry above it never
            # matched anything. Both gaps were invisible until now because NeMo's own preprocessor
            # spells the same magnitude `view_as_real(...).pow(2).sum(-1)` (`pow` is elementwise-binary,
            # `reduce_sum` has its own case) and never calls either. The failure they produced is worth
            # recording: not an error, a silent fallback to the bare root axis, so the encoder's frame
            # count came out as `floor(floor((n_samples - 1)/2)/2) + 1` -- the subsampling formula with
            # the STFT's own /160 simply missing -- and the export succeeded. It failed at RUN time, in
            # the engine, as a rotary-table VIEW asking for 44000 rows of a 10000-row constant.
            inner = op.inputs.get("x") or op.inputs.get("data") or op.inputs.get("input")
            if inner is not None:
                return self._infer_dynamic_dim_expr(inner, torch_axis, _seen)
            return None

        if op.op_type in ("layer_norm", "instance_norm", "loom_group_norm"):
            # Shape-preserving over EVERY axis (normalizes in place, never changes rank or size) -- the
            # real expression for any symbolic output axis is just its input's own, unchanged. Needed
            # for the same reason the elementwise-broadcast case is: `layer_norm`'s own composed
            # LAYER_NORM+MUL+ADD translation (see the "layer_norm" op_type branch below) sits directly
            # upstream of every Q/K/V linear projection's reshape in Conformer-CTC's encoder, and a
            # `gather(shape(...), 0)` reading the (always-1) batch axis back out needs to walk straight
            # through it rather than giving up and falling back to a bare "n_tokens" substitution.
            # `instance_norm` (added alongside `layer_norm` here, not as its own separate case -- same
            # formula, no per-axis distinction needed since NEITHER changes any dim) is Kokoro's own
            # `AdaIN1d`/`AdainResBlk1d` normalization, used inside every Generator resblock/noise_res
            # call -- without this, a length several conv_transpose/upsample hops downstream of an
            # instance_norm output fell through to bare substitution, silently corrupting the SECOND
            # (i=1) Generator upsample stage's own input length (confirmed: produced literal "31"
            # instead of the real "20*n_tokens"-derived 601, a `x = x + x_source` shape mismatch two
            # ops later at `ups[1]`'s own conv_transpose). `loom_group_norm` (Matcha-TTS's `Block1D`,
            # see group_norm_op.py) sits directly upstream of the Decoder U-Net's own `conv_transpose`
            # (every `ResnetBlock1D` has two GroupNorms, always ahead of the next downsample/upsample) --
            # without this case, the SAME class of bug hit again: the crop-target shape derived for
            # `up_blocks[0]`'s real ConvTranspose1d silently fell back to bare substitution once the
            # backward walk hit this custom op and stopped, confirmed via a real `ggml_conv_transpose_1d`
            # VIEW-crop-out-of-bounds crash (target shape assumed a longer input than the real one).
            inner = op.inputs.get("x")
            if inner is not None:
                return self._infer_dynamic_dim_expr(inner, torch_axis, _seen)

        if op.op_type == "fill_like":
            # `fill_like(ref_tensor, value)` has `ref_tensor`'s shape, axis for axis -- the simplest
            # case in this walk, and absent until family 5 because nothing had produced the op before.
            # `fill`'s sibling: see `topology_ops._op_fill_like` on why the same `ones_like` reaches
            # this exporter spelled two different ways.
            ref_var = op.inputs.get("ref_tensor") or op.inputs.get("x")
            if ref_var is not None and ref_var.shape is not None and torch_axis < len(ref_var.shape):
                return self._infer_dynamic_dim_expr(ref_var, torch_axis, _seen)
            return None

        if op.op_type in ("reshape", "fill"):
            # Unlike `expand_dims`/`squeeze`, a general `reshape` (or a dynamically-shaped `fill`, which
            # has the exact same "shape" INPUT structure -- see the "fill" op_type translation branch
            # above) has no per-axis correspondence formula
            # to the INPUT at all (elements get freely redistributed) -- the only reliable source of a
            # symbolic output axis's true value is the op's own "shape" INPUT, resolved the exact same
            # way the "reshape" translation branch (above, in `export()`) already does when building this
            # very node's JSON. Reusing `facts.reshape_shape` here (rather than duplicating
            # that logic) is what makes THAT already-correct answer visible to a completely different
            # consumer: a `gather(shape(q), 2)` reading Q's own post-reshape sequence length back out one
            # step further downstream (confirmed on Conformer-CTC's `rel_shift`, whose `b, h, qlen,
            # pos_len = x.size()` queries `matrix_bd`'s shape, which recurses through `matmul` into the
            # Q/K/V reshape's own output -- without this case, that walk gave up at "reshape" (no case
            # existed for it at all) and fell back to the same "n_tokens" substitution the Q reshape
            # itself needed `facts.reshape_shape` to avoid).
            resolved = self.facts.reshape_shape_exprs(op)
            if resolved is not None and torch_axis < len(resolved):
                if resolved[torch_axis] != -1:
                    return resolved[torch_axis]
                # A literal -1 at this axis is PyTorch's own "infer this dim" marker (real, correctly
                # left as-is for op_reshape's OWN build-time element-count inference when THIS node's
                # JSON gets built -- see the "reshape" translation branch above) -- but a caller here
                # needs an actual FORMULA, not a runtime-only placeholder. The general, always-correct
                # answer (by definition of what "-1" means) is `total_elements(x) / product(every OTHER
                # resolved target axis)` -- NOT a per-axis positional correspondence to `x`'s own shape:
                # an earlier version of this code assumed the `-1` axis maps to `x`'s SAME-position axis,
                # which is only true when the reshape doesn't reorder which physical axis holds which
                # logical quantity. Confirmed wrong on Conformer-CTC's `rel_shift`: `x_29` (shape
                # `(b,h,qlen,pos_len+1)`) reshaped to `(b,h,-1,qlen)` PUTS `pos_len+1` at the "-1"
                # position, swapping `x_29`'s own trailing two axes rather than passing either through
                # positionally -- the same-position guess silently returned `qlen` (WRONG, `x_29`'s own
                # axis 2) instead of `pos_len+1` (`x_29`'s own axis 3). The total/other formula sidesteps
                # needing to know WHICH input axis correspond to which output axis at all.
                x_var = op.inputs.get("x") or op.inputs.get("data")
                if x_var is not None and x_var.shape is not None:
                    # Each axis is resolved with its OWN fresh cycle-guard set, not the shared `_seen`
                    # threaded down from the caller -- these are independent explorations of `x`'s
                    # several axes, not a single recursive path, and reusing `_seen` across them made an
                    # already-visited-by-a-SIBLING-axis id(var) look like a genuine cycle, incorrectly
                    # returning None and poisoning the whole total-element-count computation.
                    x_axis_exprs = [self._infer_dynamic_dim_expr(x_var, a) for a in range(len(x_var.shape))]
                    other_exprs = [resolved[a] for a in range(len(resolved)) if a != torch_axis]
                    if all(e is not None for e in x_axis_exprs) and all(e != -1 for e in other_exprs):
                        total_expr = math.prod(x_axis_exprs, start=as_expr(1))
                        other_expr = math.prod(other_exprs, start=as_expr(1))
                        # The division is exact whenever the reshape is (it redistributes the same
                        # elements), so this is where carrying algebra pays for itself most visibly:
                        # StyleTTS2's diffusion axis, `floor(1 * n_tokens * 512 / 512)`, cancels back
                        # to plain `n_tokens` instead of nesting another floor() around the last one.
                        return floor_div(total_expr, other_expr)

        if op.op_type == "range_1d" and torch_axis == 0:
            # `range_1d`'s own output LENGTH is a real formula over its start/end/step, using the exact
            # same resolution `facts.range_scalar`/`facts.gather_shape_value` already apply when
            # emitting this op's own JSON node -- needed one level further downstream than that node
            # itself: a `reshape`/`repeat` consuming THIS range's real output (e.g. broadcasting a
            # length-validity arange up before a comparison) queries ITS OWN declared shape, which is
            # this range's element count, not a bare "n_tokens" substitution.
            start_e = self.facts.range_scalar(op.inputs.get("start"))
            end_e = self.facts.range_scalar(op.inputs.get("end"))
            step_e = self.facts.range_scalar(op.inputs.get("step"))
            if start_e is not None and end_e is not None and step_e is not None:
                start_e, end_e, step_e = as_expr(start_e), as_expr(end_e), as_expr(step_e)
                if start_e == 0 and step_e == 1:
                    return end_e
                return floor_div(end_e - start_e, step_e)

        if op.op_type == "conv":
            x_var = op.inputs.get("x")
            weight_var = op.inputs.get("weight")
            strides = static_value(op.inputs.get("strides"))
            pad = static_value(op.inputs.get("pad"))
            dilations = static_value(op.inputs.get("dilations"))
            if x_var is None or weight_var is None or strides is None or pad is None or x_var.shape is None:
                return None
            rank = len(var.shape)
            # MIL conv is NC(D...) -- axis 0 is batch, axis 1 is out-channels (from the weight, not
            # derived from `x`, genuinely unresolvable here), and the remaining `rank - 2` axes are the
            # real spatial ones this formula applies to, in the same order for `x` and its output
            # (conv never permutes spatial axes).
            #
            # **The batch axis RECURSES rather than answering 1**, which is the same correction P4.2
            # made to `gather_shape_value` and for the same reason. Conv preserves the batch axis, so
            # "whatever `x`'s axis 0 is" is a real formula; `1` was an architectural assumption that
            # happens to hold for every model whose batch is genuinely one -- and those still resolve
            # to a literal 1 through the recursion, so nothing about them changes. Family 3's audio
            # encoder is the counterexample: it folds the CHUNK COUNT into the batch axis so the
            # convolutional stem sees a fixed 100-frame window per chunk, and reading that as 1 did not
            # fail -- it silently made the post-stem sequence length 13 instead of 13 per chunk, which
            # surfaced hundreds of ops later as a mask whose two sides had different lengths
            # (BACKLOG.md P4.3).
            #
            # The old fallback is preserved exactly: this function's own trailing "torch_axis == 0 ->
            # batch = 1" answer still applies when the recursion has nothing better, which is the case
            # the comment this replaces was really recording (Conformer-CTC's GLU-split VIEW, whose
            # `x` operand's own axis-0 walk bottoms out here).
            if torch_axis == 0:
                batch_expr = self._infer_dynamic_dim_expr(x_var, 0, _seen)
                return batch_expr if batch_expr is not None else as_expr(1)
            if torch_axis == 1:
                return None
            spatial_idx = torch_axis - 2
            n_spatial = rank - 2
            if n_spatial not in (1, 2) or spatial_idx >= n_spatial:
                return None
            stride = int(strides[spatial_idx]) if spatial_idx < len(strides) else 1
            dilation = int(dilations[spatial_idx]) if dilations is not None and spatial_idx < len(dilations) else 1
            kernel = int(weight_var.shape[2 + spatial_idx])
            eff_kernel = dilation * (kernel - 1) + 1
            # `pad` is [before, after] per spatial axis, flattened (2D conv: [top, bottom, left, right]).
            pad_before = int(pad[2 * spatial_idx]) if 2 * spatial_idx < len(pad) else 0
            pad_after = int(pad[2 * spatial_idx + 1]) if 2 * spatial_idx + 1 < len(pad) else 0
            in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
            if in_expr is None:
                return None
            return floor_div(in_expr + (pad_before + pad_after) - eff_kernel, stride) + 1

        if op.op_type == "max_pool":
            # `[batch, channels, time]` -> `floor((time - k) / s) + 1` on the time axis, the other two
            # passed through -- the unpadded floor-mode pool `topology_ops`' rule is the only one that
            # lowers (pyannote's SincNet). Without this case the walk falls back to the root axis and
            # every frame count after the first pool reads as a sample count.
            x_var = op.inputs.get("x")
            kernel = static_value(op.inputs.get("kernel_sizes"))
            strides = static_value(op.inputs.get("strides"))
            if x_var is not None and kernel is not None and len(kernel) == 1 and len(var.shape) == 3:
                if torch_axis < 2:
                    return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                in_expr = self._infer_dynamic_dim_expr(x_var, 2, _seen)
                if in_expr is not None:
                    k = int(kernel[0])
                    s_ = int(strides[0]) if strides is not None and len(strides) else k
                    return floor_div(in_expr - k, s_) + 1

        if op.op_type in ("upsample_nearest_neighbor", "upsample_bilinear"):
            # MIL's `upsample_nearest_neighbor`/`upsample_bilinear` (core ops, see the matching op_type
            # branch in `export()`'s main loop for the node-emission side of this) always operate on the
            # LAST TWO axes (height=-2, width=-1), scaling each independently by its own constant
            # scale_factor_height/scale_factor_width -- floor(H1*sfh)/floor(W1*sfw). Without this case,
            # get_var_info's default fallback for this op's OWN output var collapsed to a bare "n_tokens"
            # substitution regardless of the real scale, silently corrupting every consumer downstream
            # (confirmed on Kokoro's f0_upsamp: a real "600*n_tokens" length read back as literal
            # "n_tokens", a 600x error that produced a genuinely zero-length tensor a few ops later once
            # SineGen's own 1/300 downsample floor()'d it back down).
            x_var = op.inputs.get("x")
            if x_var is None or x_var.shape is None:
                return None
            rank = len(var.shape)
            if torch_axis not in (rank - 2, rank - 1):
                # Any other axis passes straight through unscaled.
                return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
            sfh_obj = op.inputs.get("scale_factor_height")
            sfw_obj = op.inputs.get("scale_factor_width")
            sfh = float(static_scalar(sfh_obj, 1.0))
            sfw = float(static_scalar(sfw_obj, 1.0))
            scale = sfh if torch_axis == rank - 2 else sfw
            in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
            if in_expr is None:
                return None
            if scale == 1.0:
                return in_expr
            return sympy.floor(in_expr * as_expr(scale))

        if op.op_type == "loom_stft":
            # torch_patches.py item 5 (ADR-080): the frames of a valid-mode window over the padded
            # signal, as the strided convolution it replaces counted them.
            if torch_axis == 0:
                return as_expr(1)
            if torch_axis == 1:
                return None
            x = op.inputs.get("x")
            in_expr = self._infer_dynamic_dim_expr(x, 1, _seen) if x is not None else None
            if in_expr is None:
                return None
            n_fft, hop = int(op.inputs["n_fft"].val), int(op.inputs["hop"].val)
            return sympy.floor((in_expr - n_fft) / as_expr(hop)) + 1

        if op.op_type == "loom_istft":
            # istft.py's ISTFT (ADR-080): every frame becomes `hop` samples, plus one window's tail,
            # less a window when it is centered -- the same length the conv_transposes it replaces gave
            # and their center crop then took.
            if torch_axis == 0:
                return as_expr(1)
            real = op.inputs.get("real")
            in_expr = self._infer_dynamic_dim_expr(real, 2, _seen) if real is not None else None
            if in_expr is None:
                return None
            n_fft, hop = int(op.inputs["n_fft"].val), int(op.inputs["hop"].val)
            crop = n_fft if int(op.inputs["center"].val) else 0
            return (in_expr - 1) * hop + n_fft - crop

        if op.op_type == "conv_transpose":
            # Mirrors the "conv" case just above, using ConvTranspose1d/2d's own inverse length
            # formula: L_out = (L_in-1)*stride - (pad_before+pad_after) + eff_kernel (dilation=1,
            # output_padding=0 always -- this exporter's own conv_transpose translation already rejects
            # anything else). First needed by HiFi-GAN's upsample stages (VITS): stage 0's real output
            # length is "(n_tokens-1)*8 - 8 + 16" = "n_tokens*8", NOT a bare "n_tokens" substitution --
            # confirmed wrong via the same class of bug this whole method exists to avoid. `weight`'s
            # layout for conv_transpose is [in_channels, out_channels/groups, *kernel] -- kernel starts
            # at axis 2, same offset as "conv"'s own weight layout.
            x_var = op.inputs.get("x")
            weight_var = op.inputs.get("weight")
            strides = static_value(op.inputs.get("strides"))
            pad = static_value(op.inputs.get("pad"))
            dilations = static_value(op.inputs.get("dilations"))
            if x_var is None or weight_var is None or strides is None or x_var.shape is None:
                return None
            rank = len(var.shape)
            if torch_axis == 0:
                return as_expr(1)
            if torch_axis == 1:
                return None
            spatial_idx = torch_axis - 2
            n_spatial = rank - 2
            if n_spatial not in (1, 2) or spatial_idx >= n_spatial:
                return None
            stride = int(strides[spatial_idx]) if spatial_idx < len(strides) else 1
            dilation = int(dilations[spatial_idx]) if dilations is not None and spatial_idx < len(dilations) else 1
            kernel = int(weight_var.shape[2 + spatial_idx])
            eff_kernel = dilation * (kernel - 1) + 1
            pad_before = int(pad[2 * spatial_idx]) if pad is not None and 2 * spatial_idx < len(pad) else 0
            pad_after = int(pad[2 * spatial_idx + 1]) if pad is not None and 2 * spatial_idx + 1 < len(pad) else 0
            in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
            if in_expr is None:
                return None
            return (in_expr - 1) * stride - (pad_before + pad_after) + eff_kernel

        if op.op_type == "matmul":
            # `matmul(x, y, transpose_x, transpose_y)`'s output rank-2 axes: the last axis comes from
            # `y`'s own last axis (or second-to-last if transpose_y), the second-to-last comes from `x`'s
            # own second-to-last axis (or last if transpose_x); any earlier (batch) axes broadcast from
            # whichever operand is symbolic there, same as the elementwise case below. Needed for
            # Conformer-CTC's mel-filterbank projection (`mel_spec = filterbank_const @ power_spectrum`,
            # a real matmul with one static and one dynamic operand) sitting in the middle of the same
            # length-tracking chain the unary-passthrough case above documents.
            x_var = op.inputs.get("x")
            y_var = op.inputs.get("y")
            tx_var = op.inputs.get("transpose_x")
            ty_var = op.inputs.get("transpose_y")
            transpose_x = bool(static_value(tx_var, False))
            transpose_y = bool(static_value(ty_var, False))
            rank = len(var.shape)
            if x_var is not None and y_var is not None and torch_axis == rank - 1:
                y_axis = len(y_var.shape) - 2 if transpose_y else len(y_var.shape) - 1
                return self._infer_dynamic_dim_expr(y_var, y_axis, _seen)
            if x_var is not None and y_var is not None and torch_axis == rank - 2:
                x_axis = len(x_var.shape) - 1 if transpose_x else len(x_var.shape) - 2
                return self._infer_dynamic_dim_expr(x_var, x_axis, _seen)
            if x_var is not None and y_var is not None and torch_axis < rank - 2:
                # A leading (batch) axis -- MIL matmul batch-broadcasts these numpy-style, right-aligned
                # against the trailing 2 "real" matmul axes each operand always has. Every batched matmul
                # actually seen so far (Conformer-CTC's per-head attention Q@K^T/attn@V) keeps BOTH
                # operands at the model's one true batch rank with no broadcast-insertion, so a direct
                # same-`torch_axis` correspondence (whichever operand has that many dims) is sufficient;
                # a genuinely differently-ranked-batch matmul would need the fuller right-aligned formula,
                # not implemented since nothing here has needed it yet.
                for operand in (x_var, y_var):
                    if operand.shape is not None and torch_axis < len(operand.shape) - 2:
                        inferred = self._infer_dynamic_dim_expr(operand, torch_axis, _seen)
                        if inferred is not None:
                            return inferred

        if op.op_type == "pad":
            # `pad` adds its own constant amounts to the padded axis and changes nothing else. MIL's
            # `pad` applies its `[before, after]` pairs to the LAST `len(pad) // 2` axes, so an axis
            # ahead of that window is a pure passthrough.
            #
            # EnCodec needed this, for the same reason `slice_by_index` below was needed: its decoder
            # reflect-pads before every convolution inside a residual block, which sits between the
            # transposed convolution that multiplies the length and the crop that reads it. Without it
            # the walk gave up at the first pad of each stage and the emitted crop read `n_codes + 2`
            # where the tensor was `8*n_codes + 2` -- no error, and a waveform a fraction of its
            # proper length.
            x_var = op.inputs.get("x") or op.inputs.get("data")
            pad_vals = static_array(op.inputs.get("pad"))
            if x_var is not None and pad_vals is not None and getattr(x_var, "shape", None) is not None:
                pad_list = [int(v) for v in np.asarray(pad_vals).reshape(-1)]
                rank = len(x_var.shape)
                n_padded = len(pad_list) // 2
                in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                if in_expr is not None:
                    first_padded_axis = rank - n_padded
                    if torch_axis < first_padded_axis:
                        return in_expr
                    i = torch_axis - first_padded_axis
                    return in_expr + pad_list[2 * i] + pad_list[2 * i + 1]

        if op.op_type == "slice_by_index":
            # `slice_by_index` over a dynamic axis, for the one shape this walk can state exactly: a
            # CONSTANT begin/end at stride 1 with nothing squeezed, whose output length is
            # `end - begin` with negative bounds taken from the input's own (symbolic) length.
            #
            # Needed by every mel frontend that is genuinely dynamic. Whisper's drops the final STFT
            # frame the same way (`(stft.abs() ** 2)[..., :-1]`) and never needed this because its clip
            # is always 30 s, so every dim downstream is a literal; family 3's is variable-length, and
            # without this case the walk gave up exactly here and returned -1 -- which is not an error
            # anywhere, just a wrong number that reached a POOL_1D span as `-128` (BACKLOG.md P4.3).
            #
            # Deliberately narrow, and it falls through rather than guessing: a strided or
            # rank-changing slice has a real formula too, and inventing one here that nothing in this
            # tree exercises is how a silently wrong length gets shipped.
            x_var = op.inputs.get("x")
            # Explicit `is None` throughout: these are numpy arrays, whose truthiness raises rather
            # than answering, so an `or []` fallback is a crash and not a default.
            squeeze_mask = static_array(op.inputs.get("squeeze_mask"))
            begins = static_array(op.inputs.get("begin"))
            ends = static_array(op.inputs.get("end"))
            strides = static_array(op.inputs.get("stride"))
            begin_mask = static_array(op.inputs.get("begin_mask"))
            begin_mask = [] if begin_mask is None else list(begin_mask)
            end_mask = static_array(op.inputs.get("end_mask"))
            end_mask = [] if end_mask is None else list(end_mask)
            squeeze_mask = [] if squeeze_mask is None else list(squeeze_mask)
            # A SQUEEZING slice is handled by mapping the axis, not by giving up. `begin`/`end`/
            # `stride` and both masks are indexed by INPUT axis, while `torch_axis` counts output
            # axes -- so a slice that drops an axis shifts every axis after it, and using the output
            # index against the input-indexed arrays reads the wrong entry.
            #
            # Family 11 is what needed this, and it needed it on the most ordinary indexing expression
            # in the file: an RVQ decode is `audio_codes[:, i, :]` per codebook, which drops the
            # codebook axis. Before this, the walk bailed here and the dynamic length came back as a
            # LITERAL 1 -- so every transposed convolution downstream was cropped to
            # `(1 - 1) * stride + kernel - pad`, the export ran, and the model returned one frame's
            # worth of audio for any input. Nothing raised at any point (BACKLOG.md P5 family 11).
            surviving = [j for j in range(len(begins) if begins is not None else 0)
                         if not (j < len(squeeze_mask) and bool(squeeze_mask[j]))]
            src_axis = surviving[torch_axis] if torch_axis < len(surviving) else None
            if (x_var is not None and begins is not None and ends is not None
                    and src_axis is not None
                    and src_axis < len(begins) and src_axis < len(ends)
                    and (strides is None or int(strides[src_axis]) == 1)):
                in_expr = self._infer_dynamic_dim_expr(x_var, src_axis, _seen)
                if in_expr is not None:
                    masked_begin = src_axis < len(begin_mask) and bool(begin_mask[src_axis])
                    masked_end = src_axis < len(end_mask) and bool(end_mask[src_axis])
                    begin = as_expr(0) if masked_begin else as_expr(int(begins[src_axis]))
                    end = in_expr if masked_end else as_expr(int(ends[src_axis]))
                    # MIL keeps torch's negative-index convention: measured back from this axis's own
                    # length, which here is symbolic rather than known.
                    if not masked_begin and int(begins[src_axis]) < 0:
                        begin = in_expr + int(begins[src_axis])
                    if not masked_end and int(ends[src_axis]) < 0:
                        end = in_expr + int(ends[src_axis])
                    return end - begin

        if op.op_type == "linear":
            # `linear(x, weight, bias)` computes `x @ weight.T + bias`: same rank as `x`, every axis
            # unchanged except the last (which becomes `weight`'s static D_out) -- a direct passthrough
            # for every OTHER axis. Needed for the exact same reason `layer_norm` was: Conformer-CTC's
            # Q/K/V linear projections sit directly between a `gather(shape(...), 0)` reading the
            # (always-1) batch axis and the LAYER_NORM chain upstream of them -- without this, the walk
            # gave up at `linear` too.
            x_var = op.inputs.get("x")
            rank = len(var.shape)
            if x_var is not None and x_var.shape is not None and torch_axis < rank - 1 and torch_axis < len(x_var.shape):
                return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)

        if op.op_type == "tile":
            # A real, constant `reps` (unlike the GQA repeat_kv case passes.py's fuse_gqa_repeat_kv
            # already handles, where `reps.val` is poisoned to None under tracing) needs the SAME
            # care as conv: `reps[axis] == 1` is a no-op for that axis (the value is unchanged, so the
            # correct expression is the INPUT's own, not a fresh "n_tokens" collapse) -- confirmed on
            # Conformer-CTC's `torch.arange(T).unsqueeze(0).tile(B, 1)` batch-broadcast: this engine's
            # "batch is always 1" design means axis 0's `reps` is always 1, but MIL's own shape algebra
            # still mints a genuine opaque symbol for that axis instead of simplifying it to the
            # literal 1 -- get_var_info's bare-substitution default would otherwise collapse THAT
            # symbol to "n_tokens" too, indistinguishable from the genuine time axis, corrupting any
            # downstream RESHAPE that (correctly) expects this axis to stay whatever it started as.
            reps_var = op.inputs.get("reps")
            x_var = op.inputs.get("x")
            reps_val = static_value(reps_var)
            # Live reps whose target the facts can derive (`expand_as`, or `repeat` with a shape-read
            # rep) are answered from the same derivation `_op_tile` emits the REPEAT from, so the walk
            # and the node cannot disagree about an axis.
            live_target = self.facts.tile_target_exprs(op) if reps_val is None else None
            if live_target is not None and torch_axis < len(live_target):
                return live_target[torch_axis]
            if reps_val is not None and x_var is not None and torch_axis < len(reps_val):
                rep = int(reps_val[torch_axis])
                in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                if in_expr is not None:
                    return in_expr if rep == 1 else in_expr * rep
            elif x_var is not None and x_var.shape is not None and torch_axis < len(x_var.shape):
                # `reps` itself is unavailable (poisoned by the same "computed via a runtime shape
                # query" tracing artifact as the GQA case), so the real multiplier can't be read for
                # EITHER axis of a `tile`. Two sub-cases, both heuristic but bounded:
                if x_var.shape[torch_axis] == 1:
                    # The input axis is a literal, static 1 -- exactly the shape a batch-broadcast tile
                    # has, and this exporter's whole design never targets real multi-batch inference
                    # (every declared model input's own batch axis is a literal 1) -- resolves to "1".
                    return as_expr(1)
                # The input axis is ALREADY dynamic (not a static 1) -- a genuine multiplicative tile of
                # an already-dynamic axis is exactly what passes.py's dedicated `fuse_gqa_repeat_kv` MIL
                # pass exists to intercept and compose correctly (see EXPORT-BACKLOG.md); any plain
                # `tile` MIL op an exporter walk still sees here, with unreadable `reps`, is therefore
                # overwhelmingly likely NOT that case (it would have been fused away already) -- treat
                # `reps[axis]` as 1 (identity passthrough) and recurse. Confirmed on Conformer-CTC's
                # `arange(T).unsqueeze(0).tile(B, 1)`: axis 1 (the real, already-dynamic time axis) has
                # `reps[1]=1` structurally (only axis 0, the newly-unsqueezed one, is ever multiplied by
                # this idiom), but MIL's own shape algebra still mints a fresh, unrelated opaque symbol
                # for it regardless of the value actually changing.
                return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)

        if op.op_type in ("expand_dims", "squeeze"):
            # Both insert/remove only genuine size-1 axes at known positions -- every OTHER axis has a
            # direct 1:1 correspondence to the input, just shifted by the inserted/removed position(s).
            # Needed alongside the elementwise-broadcast case above: `expand_dims`'s own declared output
            # shape is what generate_graph_topology's "reshape" branch actually queries (via
            # `get_var_info(out_var)`, not the input), so a symbol on an expand_dims/squeeze output needs
            # its OWN producer-chain walk here too, one level removed from wherever the real value comes
            # from (confirmed on Conformer-CTC's `valid_mask.unsqueeze(1)`).
            x_var = op.inputs.get("x") or op.inputs.get("data")
            axes_var = op.inputs.get("axes") or op.inputs.get("axis")
            axes_val = static_value(axes_var)
            if x_var is not None and axes_val is not None and x_var.shape is not None:
                out_rank = len(var.shape)
                in_rank = len(x_var.shape)
                norm_axes = sorted((int(a) + out_rank if a < 0 else int(a)) for a in axes_val) if op.op_type == "expand_dims" else \
                            sorted((int(a) + in_rank if a < 0 else int(a)) for a in axes_val)
                if op.op_type == "expand_dims":
                    if torch_axis in norm_axes:
                        return as_expr(1)
                    shift = sum(1 for a in norm_axes if a < torch_axis)
                    in_axis = torch_axis - shift
                    if 0 <= in_axis < in_rank:
                        return self._infer_dynamic_dim_expr(x_var, in_axis, _seen)
                else:  # squeeze: output axis maps back to input by re-inserting the removed positions
                    in_axis = torch_axis
                    for a in norm_axes:
                        if a <= in_axis:
                            in_axis += 1
                    if 0 <= in_axis < in_rank:
                        return self._infer_dynamic_dim_expr(x_var, in_axis, _seen)

        if op.op_type == "reduce_sum":
            # Same "output axis maps back to input by re-inserting the removed position(s)" logic as
            # `squeeze` above -- a `keep_dims=False` reduction genuinely drops the reduced axis, so
            # every axis AFTER it shifts down by one. Needed for the SAME STFT-magnitude chain the
            # elementwise-broadcast/pow cases document: `sum((real,imag)**2, axis=-1)` sits directly
            # between the STFT conv (whose frame-count formula this whole file exists to derive) and the
            # log/matmul/div chain a length-tracking `gather(shape(...))` reads back out.
            x_var = op.inputs.get("x")
            axes_var = op.inputs.get("axes")
            keep_dims_var = op.inputs.get("keep_dims")
            axes_val = static_value(axes_var)
            keep_dims_val = bool(static_value(keep_dims_var, False))
            if x_var is not None and x_var.shape is not None and axes_val is not None and len(axes_val) == 1:
                in_rank = len(x_var.shape)
                reduced_axis = int(axes_val[0])
                if reduced_axis < 0:
                    reduced_axis += in_rank
                if keep_dims_val:
                    # `keep_dims=True` removes no axis, so the correspondence is the identity and the
                    # reduced axis itself is a literal 1. The case above had only ever been reached with
                    # `keep_dims=False` (NeMo's STFT magnitude sums the complex pair away), so a kept
                    # dimension fell straight through to the bare root-axis substitution -- family 5's
                    # `x.mean(dim=2, keepdim=True)`, one op upstream of the position table, came out one
                    # row per audio SAMPLE. Every axis but the reduced one is its input's own.
                    if torch_axis == reduced_axis:
                        return as_expr(1)
                    if 0 <= torch_axis < in_rank:
                        return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                    return None
                in_axis = torch_axis
                if reduced_axis <= in_axis:
                    in_axis += 1
                if 0 <= in_axis < in_rank:
                    return self._infer_dynamic_dim_expr(x_var, in_axis, _seen)

        if op.op_type == "pad":
            # MIL `pad` only ever pads the LAST n_padded dims of `x` (see the "pad" translation branch
            # above, which also REJECTS anything but a constant `pad` array and anything padding other
            # than the single trailing/fastest-varying axis -- so by the time a real "pad" op reaches
            # here, its shape delta is always a known constant on exactly one axis). Every other axis is
            # an unchanged passthrough; the padded axis's real expression is the input's own plus the
            # constant `lp+rp`. Needed for Conformer-CTC's `rel_shift` (`F.pad(matrix_bd, pad=(1, 0))`
            # immediately before the `x.view(b, h, -1, qlen)` this file's "reshape" case already
            # resolves) -- without this, a `gather(shape(x_29), ...)` reading the PADDED tensor's own
            # shape back out gave up at "pad" and fell back to "n_tokens".
            x_var = op.inputs.get("x") or op.inputs.get("data")
            pad_var = op.inputs.get("pad")
            pad_val = static_value(pad_var)
            if x_var is not None and x_var.shape is not None and pad_val is not None:
                rank = len(x_var.shape)
                n_padded = len(pad_val) // 2
                padded_axis = rank - 1  # the only axis the "pad" translation branch ever allows non-zero
                if torch_axis != padded_axis or n_padded == 0:
                    if torch_axis < len(var.shape):
                        return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                else:
                    lp, rp = int(pad_val[-2]), int(pad_val[-1])
                    in_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                    if in_expr is not None:
                        return in_expr if lp == 0 and rp == 0 else in_expr + (lp + rp)

        if op.op_type == "slice_by_index":
            # A `pe[:, start:end]`-style dynamic slice: the real length on `torch_axis` is `end - begin`,
            # resolved independently for `begin` (only a literal, non-negative int or a mask is
            # understood -- MIL's own "ignore this value, use the full extent" convention) and `end`
            # (a mask, a literal, or a gather-derived concat element). Needed for several distinct real
            # cases: `self.pe[:, start:end]` (positional-encoding table crop, begin/end both dynamic but
            # begin resolves via mask), `rel_shift`'s `x[:, :, 1:]` (literal non-zero begin=1, end
            # masked), and `att_mask = fill[0:current_lengths, 0:current_lengths]` (literal begin=0, end
            # a genuinely data-dependent value -- see the "n_tokens" special-case below). Falls through to
            # the blind substitution if EITHER side can't be resolved this way, same as before this case
            # existed.
            x_var = op.inputs.get("x")
            begin_var = op.inputs.get("begin")
            end_var = op.inputs.get("end")
            begin_mask_var = op.inputs.get("begin_mask")
            end_mask_var = op.inputs.get("end_mask")
            begin_mask_val = static_value(begin_mask_var)
            end_mask_val = static_value(end_mask_var)
            is_begin_masked = begin_mask_val is not None and len(begin_mask_val) > torch_axis and bool(begin_mask_val[torch_axis])
            is_end_masked = end_mask_val is not None and len(end_mask_val) > torch_axis and bool(end_mask_val[torch_axis])

            # `begin` may resolve to either a plain non-negative literal (the common case) or a genuine
            # SymbolEnv expression string (e.g. RelPositionalEncoding's `start_pos = center_pos -
            # gather(shape(x), 1)`, resolved via `facts.scalar_expr`'s arithmetic-walk) -- both are
            # equally valid as the subtrahend in `end - begin` below, so both are kept, not just ints.
            if is_begin_masked:
                begin_expr = as_expr(0)
            else:
                resolved_begin = self.facts.slice_axis_value(begin_var, torch_axis)
                if isinstance(resolved_begin, int) and resolved_begin >= 0:
                    begin_expr = as_expr(resolved_begin)
                elif isinstance(resolved_begin, sympy.Basic):
                    begin_expr = resolved_begin
                else:
                    begin_expr = None

            end_expr = None
            end_is_guess = False
            if x_var is not None and x_var.shape is not None and torch_axis < len(x_var.shape):
                if is_end_masked:
                    end_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                else:
                    resolved_end = self.facts.slice_axis_value(end_var, torch_axis)
                    if resolved_end is not None:
                        end_expr = as_expr(resolved_end)
                    end_is_guess = self.facts.slice_axis_is_guess(end_var, torch_axis)
                if end_expr is None or end_is_guess:
                    # An `end` that resolved to nothing, or only to `facts.scalar_expr`'s producer-less
                    # fallback, is this walk bottoming out inside the `end` chain rather than a genuine
                    # answer -- confirmed on two distinct real cases: Conformer-CTC's
                    # `att_mask = fill[0:current_lengths, 0:current_lengths]` (`current_lengths` derived
                    # from the REAL "length" graph INPUT's own runtime VALUE via ADD/DIV/floor_div,
                    # architecturally impossible to resolve into a SymbolEnv shape expression at all --
                    # SymbolEnv only ever binds compile-time shape quantities like n_tokens, never a
                    # tensor's actual data, the same "value only exists after graph compute" limit
                    # `facts.gather_shape_value`'s docstring documents for RANGE_1D) and the
                    # positional-encoding table crop (`self.pe[:, start:end]`, whose `end` is a real
                    # ARITHMETIC EXPRESSION over a gather -- `center + t` -- that `facts.range_scalar`'s
                    # narrower "exact gather(shape(x), idx)" pattern match can't see through at all,
                    # returning None outright). But this whole exporter already assumes single-utterance,
                    # no-padding inference everywhere else (e.g. the always-1 batch axis) -- under that
                    # assumption BOTH values are ALWAYS numerically equal to `x`'s own real (allocated)
                    # extent, so trusting `x`'s own extent here is correct for every case this exporter
                    # targets, not just a guess.
                    #
                    # The test is `facts.slice_axis_is_guess`, i.e. the *provenance* of the answer, not
                    # its spelling. It used to be a comparison against the literal string "n_tokens",
                    # which worked only because a genuinely-derived length happened to come out spelled
                    # `floor((n_tokens + 0 - 1) / 1) + 1` instead. Normalizing expressions made those
                    # two identical and broke the accident in two models at once: SupertonicTTS's VFE
                    # (a const `text_attn.increments` table of declared shape (1, 1000, 1) cropped to
                    # `[:, :n_tokens]`, which then took the literal 1000) and VITS's relative-position
                    # reshape (whose `x` extent is `n_tokens + 1`, one too many). Both are real
                    # derivations off a `gather(shape(...))`, and both must be kept. See BACKEND.md.
                    x_full_expr = self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)
                    # Compared against THIS topology's own root axis, not the literal "n_tokens" --
                    # Conformer-CTC (the CMVN case this whole block's comment is about) now declares
                    # "n_samples" here (EXPORT-ROADMAP.md R1). A bare re-derivation of the root axis
                    # itself is exactly as uninformative as it always was; it just isn't spelled
                    # "n_tokens" for every model any more.
                    if x_full_expr is not None and x_full_expr != as_expr(self.root_axis):
                        end_expr = x_full_expr
            if end_expr is not None and begin_expr is not None:
                return end_expr if begin_expr == 0 else end_expr - begin_expr

        if op.op_type == "split":
            # `split(x, axis, num_splits/split_sizes)` divides `x` into N outputs along `axis` -- every
            # OTHER axis is a direct, unchanged passthrough to `x`'s own corresponding axis. Needed for
            # Conformer-CTC's combined Q/K/V (or similar) linear projection split before `rel_shift`'s
            # `matrix_bd`/`matrix_ac` computation queries its own shape back out -- only the passthrough
            # case is implemented (the split axis ITSELF, if queried, falls through to the blind
            # substitution below; nothing seen so far has needed it).
            x_var = op.inputs.get("x")
            axis_var = op.inputs.get("axis")
            axis_val = static_value(axis_var)
            if x_var is not None and x_var.shape is not None and axis_val is not None and torch_axis < len(x_var.shape):
                rank = len(x_var.shape)
                split_axis = int(axis_val) + rank if int(axis_val) < 0 else int(axis_val)
                if torch_axis != split_axis:
                    return self._infer_dynamic_dim_expr(x_var, torch_axis, _seen)

        if op.op_type == "concat":
            # Any axis OTHER than the concat axis has a direct 1:1 correspondence to ANY ONE of the
            # operands (they must all agree there by construction); the concat axis itself is the SUM of
            # every operand's own real expression, not any single operand's. Needed for Kokoro's SineGen:
            # `torch.cat([rad0.unsqueeze(1), rad_values[:,1:,:]], dim=1)` rebuilds the SAME total length
            # (a 1-element slice + an (L-1)-element slice) by replacing just the first row -- without this
            # case the walk gave up at "concat" and fell back to a bare "n_tokens" substitution for what
            # is actually a 600x-derived length, corrupting SineGen's own downsample factor.
            values = op.inputs.get("values")
            axis_var = op.inputs.get("axis")
            axis_val = static_value(axis_var)
            if values is not None and axis_val is not None and len(values) > 0:
                first = values[0]
                if isinstance(first, Var) and first.shape is not None:
                    out_rank = len(var.shape)
                    cat_axis = int(axis_val) + out_rank if axis_val < 0 else int(axis_val)
                    if torch_axis != cat_axis:
                        return self._infer_dynamic_dim_expr(first, torch_axis, _seen)
                    parts = []
                    for operand in values:
                        if not (isinstance(operand, Var) and operand.shape is not None and torch_axis < len(operand.shape)):
                            return None
                        part_expr = self._infer_dynamic_dim_expr(operand, torch_axis, _seen)
                        if part_expr is None:
                            return None
                        parts.append(part_expr)
                    return sum(parts, as_expr(0))

        if op.op_type == "transpose":
            # `output.shape[i] = input.shape[perm[i]]` (MIL's own semantics, same as the "transpose"
            # translation branch above uses) -- a symbolic output axis's real expression is just its
            # corresponding INPUT axis under `perm`, recursed into directly (no formula of its own).
            # Needed for the mel-frontend's `x_19 = processed_signal.permute(1, 0, 2, 3)` immediately
            # before the subsampling reshape: without this, the walk gave up at `transpose` and fell back
            # to a bare "n_tokens" substitution for the STFT frame-count axis (which is NOT the raw
            # sample count `n_tokens` -- see the `conv`/`range_1d` cases' own formulas), producing an
            # invalid multi-"n_tokens" RESHAPE target downstream.
            x_var = op.inputs.get("x")
            perm_var = op.inputs.get("perm") or op.inputs.get("axes")
            perm_val = static_value(perm_var)
            if x_var is not None and perm_val is not None and x_var.shape is not None:
                rank = len(var.shape)
                norm_perm = [(int(p) + rank) if int(p) < 0 else int(p) for p in perm_val]
                if torch_axis < len(norm_perm):
                    in_axis = norm_perm[torch_axis]
                    if 0 <= in_axis < len(x_var.shape):
                        return self._infer_dynamic_dim_expr(x_var, in_axis, _seen)

        if op.op_type in ("gather", "gather_along_axis"):
            # `gather(x, indices, axis=a)` replaces x's axis `a` with the INDICES' own shape:
            # `out.shape = x.shape[:a] + indices.shape + x.shape[a+1:]`. So an output axis inside the
            # indices' block takes its expression from `indices`, and every other one passes through
            # from `x` at its shifted position.
            #
            # The case that needs this is the most ordinary one imaginable and had simply never been
            # hit: an **embedding lookup at the start of a topology**. `nn.Embedding(vocab, C)` traces
            # to `gather(weight, tokens, axis=0)`, whose output length IS the token count -- and with no
            # case here the walk gave up, so the dynamic axis fell out of a downstream RESHAPE target as
            # a literal, and the topology failed to build with "target shape [1,512,1] has 512 elements
            # but input has 3584". Found exporting Kokoro's `text_encoder_cnn`; the same shape as the
            # `leaky_relu`/`conv_transpose` gaps `vits_export.py`'s own docstring records.
            x_var = op.inputs.get("x")
            idx_var = op.inputs.get("indices")
            axis = static_scalar(op.inputs.get("axis"))
            if x_var is not None and idx_var is not None and x_var.shape is not None \
                    and idx_var.shape is not None:
                a = int(axis) if axis is not None else 0
                if a < 0:
                    a += len(x_var.shape)
                idx_rank = len(idx_var.shape)
                if a <= torch_axis < a + idx_rank:
                    return self._infer_dynamic_dim_expr(idx_var, torch_axis - a, _seen)
                src_axis = torch_axis if torch_axis < a else torch_axis - idx_rank + 1
                if 0 <= src_axis < len(x_var.shape):
                    return self._infer_dynamic_dim_expr(x_var, src_axis, _seen)
            return None

        if op.op_type == "stack":
            # Inserts one new axis (like expand_dims) but from N same-shaped operands rather than one --
            # any axis OTHER than the new one has a direct 1:1 correspondence to (any one of, they're
            # all identical there by construction) the stacked operands, just shifted. Needed for the
            # SAME STFT-magnitude chain: `stack([real, imag], axis=-1)` is the exporter's own composed
            # RESHAPE+CONCAT (see the "stack" op_type translation), but the ORIGINAL MIL op this walk
            # sees is still the real `stack`.
            values = op.inputs.get("values")
            axis_var = op.inputs.get("axis")
            axis_val = static_value(axis_var)
            if values is not None and axis_val is not None and len(values) > 0:
                first = values[0]
                if isinstance(first, Var) and first.shape is not None:
                    out_rank = len(var.shape)
                    stack_axis = int(axis_val) + out_rank if axis_val < 0 else int(axis_val)
                    if torch_axis == stack_axis:
                        return as_expr(len(values))
                    shift = 1 if stack_axis < torch_axis else 0
                    in_axis = torch_axis - shift
                    if 0 <= in_axis < len(first.shape):
                        return self._infer_dynamic_dim_expr(first, in_axis, _seen)

        _ELEMENTWISE_BROADCAST_OPS = {
            "less", "greater", "less_equal", "greater_equal", "equal", "not_equal",
            "add", "sub", "mul", "real_div", "floor_div", "mod", "logical_and", "logical_or",
            "maximum", "minimum", "pow",
        }
        if (op.op_type in _ELEMENTWISE_BROADCAST_OPS or op.op_type == "select"
                or op.op_type == "loom_broadcast_to"):
            # Elementwise binary ops (and `select(cond, a, b)`, a ternary op with the exact same
            # broadcast-and-preserve-axes semantics over its `a`/`b` operands) preserve per-axis
            # correspondence between operands and output (only ever broadcasting a size-1 operand up,
            # never reshuffling axes) -- the real expression for a symbolic output axis is whichever
            # operand ISN'T just a static/size-1 broadcast target there. Needed because get_var_info's
            # blind substitution has no way to tell "this symbol is the genuine dynamic axis, inherited
            # from one real operand" apart from "this symbol is an unrelated one CoreML happened to mint
            # for a different (e.g. always-1 batch) axis" -- confirmed on Conformer-CTC's length-validity
            # mask (`torch.arange(T) < length`, broadcast across an always-1 batch axis via an upstream
            # `tile`): both axes of the `less` op's own output are bare symbols, but only one of them is
            # genuinely `n_tokens`. The `select` case specifically was needed for the CMVN per-utterance
            # std-dev's `torch.where(mask, std, fallback)`, whose own output feeds an `expand_dims` whose
            # declared shape a downstream RESHAPE trusts verbatim (see the `expand_dims`/`squeeze` case
            # above) -- without this, the walk gave up at `select` and fell back to a bare "n_tokens"
            # substitution for what is actually always-1 batch axis, producing an invalid RESHAPE target.
            # `loom_broadcast_to(x, like)` is this exporter's OWN dialect op (passes.py splices a pair
            # of them in front of every mutually-broadcasting add/mul), and it belongs here rather than
            # anywhere else: its output is `x` broadcast against `like`, so its per-axis rule is the
            # elementwise rule with `like` in `y`'s place. It was missing, and the failure was the one
            # every entry in the unary set above was added for -- the walk did not recognise the op,
            # fell through to the bare root-axis substitution, and the REPEAT `_op_loom_broadcast_to`
            # emits from this very answer claimed one row per audio SAMPLE. Family 5 found it, on a
            # position table broadcast against a (1, rows, 1) column; it was reachable before then by
            # anything whose two broadcast operands are both size-1 on an axis the other is dynamic on.
            if op.op_type == "select":
                operand_keys = ("a", "b")
            elif op.op_type == "loom_broadcast_to":
                operand_keys = ("x", "like")
            else:
                operand_keys = ("x", "y")
            # Both operands can independently report a DYNAMIC symbol at this axis under MIL's own type
            # inference (it doesn't always manage to prove one side is a literal 1, even when it truly
            # broadcasts from one) -- so picking whichever operand happens to be checked FIRST, as an
            # earlier version of this code did, is a real bug whenever the two operands DISAGREE on what
            # this axis truly is: confirmed on Conformer-CTC's `att_mask = pad_mask_for_att_mask *
            # att_mask_3`, where `pad_mask_for_att_mask` (a `tile`-broadcast) reports opaque dynamic
            # symbols on EVERY axis (including its own genuinely-1 batch axis), while `att_mask_3`'s
            # SAME axis is the real, non-degenerate quantity -- checking "x" first silently returned the
            # batch-1 operand's own (wrong) value instead of ever considering "y". Instead, resolve every
            # matching operand and prefer whichever ISN'T a plain literal "1" (a real broadcast target
            # never carries useful information at its own broadcast axis) -- falling back to the first
            # resolved value only if EVERY operand bottoms out at "1".
            first_resolved = None
            for operand_key in operand_keys:
                operand = op.inputs.get(operand_key)
                if operand is None or not isinstance(operand, Var) or operand.shape is None or torch_axis >= len(operand.shape):
                    continue
                if not has_dynamic_symbol(operand.shape[torch_axis]):
                    continue
                inferred = self._infer_dynamic_dim_expr(operand, torch_axis, _seen)
                if inferred is not None and inferred != 1:
                    return inferred
                if first_resolved is None:
                    first_resolved = inferred
            if first_resolved is not None:
                return first_resolved

        if torch_axis == 0 and len(var.shape) >= 2:
            # Bottomed out (no case above understood the full producer chain) on what -- by this whole
            # exporter's own stated architecture (every declared model input's own batch axis is a
            # literal 1, the same assumption `facts.gather_shape_value`'s own dedicated
            # torch_axis==0 shortcut already relies on) -- can ONLY be a batch axis. Needed for
            # Conformer-CTC's CMVN std-dev: `x_std`'s own axis 0 walk runs through a long, twisted
            # select/sub/pow/tile chain this file doesn't have (and doesn't need) a specific case for,
            # bottoming out here; blindly substituting "n_tokens" there was flatly wrong (confirmed: it
            # produced an element-count-changing RESHAPE target, not just an imprecise one) since axis 0
            # is never genuinely the sequence-length axis for any real input this exporter targets. A
            # model that genuinely needed a non-1 batch axis 0 would surface as a numerical mismatch
            # against the reference model here, not a syntax error.
            return as_expr(1)

        # Any other producer (pad/expand_dims/squeeze/etc.): not a transform this walk understands, but
        # also not necessarily wrong to keep walking from -- fall back to a bare symbol substitution
        # (identical to get_var_info's own long-standing default) rather than giving up outright. This
        # matters for e.g. a reflect-pad immediately upstream of a conv (confirmed on Conformer-CTC's
        # STFT: the pre-conv `expand_dims` var's own shape is the COMPOSITE expression "is1639 + 512",
        # not a bare symbol) -- substituting the base symbol there ("n_tokens + 512") and letting the
        # conv branch above apply its own formula on top gives the right answer without this walk needing
        # to specifically understand every intermediate op type between the true input and the first conv.
        return self._sub_symbol(dim)

    def _find_range_1d_var(self, var, depth=0, _seen=None):
        """
        Backward-walks `var`'s producer chain through shape-preserving passthrough ops, returning the
        `range_1d` Var itself iff `var` is (an alias/broadcast of) a bare `torch.arange(N)`-style index
        vector, else None. Shares its walk set with (and is the basis of) `_traces_to_range_1d` --
        deliberately a SMALL, conservative set of ops (never arithmetic), since anything beyond a pure
        alias/broadcast would mean this var is no longer just "the position index," which is the one
        thing this check needs to be sure of.
        """
        if _seen is None:
            _seen = set()
        if depth > 8 or var is None or not isinstance(var, Var) or id(var) in _seen:
            return None
        _seen.add(id(var))
        if var.op is None:
            return None
        if var.op.op_type == "range_1d":
            return var
        if var.op.op_type in ("cast", "reshape", "expand_dims", "squeeze", "identity", "tile"):
            for v in var.op.inputs.values():
                if isinstance(v, Var):
                    found = self._find_range_1d_var(v, depth + 1, _seen)
                    if found is not None:
                        return found
        return None

    def _traces_to_range_1d(self, var, depth=0, _seen=None):
        """
        Returns True iff `var` (an alias/broadcast of) a bare `torch.arange(N)`-style index vector --
        see `_find_range_1d_var` (which this wraps) for the walk itself. Used alongside
        `_traces_to_length_input` to recognize the `torch.arange(T) < length`-style length-validity
        comparison pattern (see the "less" op_type translation below).
        """
        return self._find_range_1d_var(var, depth, _seen) is not None

    def _traces_to_length_input(self, var, depth=0, _seen=None):
        """
        Backward-walks `var`'s producer chain through arithmetic/passthrough ops, returning True iff it
        reaches the graph's own declared "length" INPUT directly (a genuine function input with no
        producer, named "length"). Used alongside `_traces_to_range_1d` to recognize the
        `torch.arange(T) < length`-style length-validity comparison pattern -- see the "less" op_type
        translation below for why this pattern's result is always-true for this exporter's target use
        case (single-utterance, no real padding), regardless of whatever arithmetic chain computed the
        comparison's actual bound. Walks a broader op set than `_traces_to_range_1d` (real arithmetic is
        expected here -- NeMo's own `calc_length()`-style formula), checking every Var-typed input of a
        walkable op rather than specific named inputs, so it doesn't need to special-case `select`'s
        `cond`/`a`/`b` vs. a binary op's `x`/`y`.
        """
        if _seen is None:
            _seen = set()
        if depth > 16 or var is None or not isinstance(var, Var) or id(var) in _seen:
            return False
        _seen.add(id(var))
        if var.op is None:
            return var.name == "length"
        _WALKABLE = {
            "cast", "reshape", "expand_dims", "squeeze", "identity", "select",
            "add", "sub", "mul", "real_div", "floor_div", "equal", "not_equal",
            "less", "greater", "less_equal", "greater_equal",
        }
        if var.op.op_type not in _WALKABLE:
            return False
        for v in var.op.inputs.values():
            if isinstance(v, Var) and self._traces_to_length_input(v, depth + 1, _seen):
                return True
        return False

    def get_var_info(self, var):
        """
        Extracts dtype ('f32' or 'i32') and shape in fastest-varying (ne-order) reversed list.
        """
        name = self.safe_name(var.name)
        dtype_str = str(var.dtype)
        if "fp" in dtype_str or "float" in dtype_str or "double" in dtype_str:
            dtype = "f32"
        elif "int" in dtype_str:
            dtype = "i32"
        else:
            dtype = "f32"

        shape = []
        if hasattr(var, "shape") and var.shape is not None:
            for dim in var.shape:
                # All shape entries in Loom topologies must be serialized as string expressions for C++
                # parsing. Every symbolic dim (CoreML stringifies these as "isN") collapses to the single
                # "n_tokens" symbol GraphBuilder/SymbolEnv resolve at build time -- the engine's
                # dynamic-shape support is genuinely single-axis (EXPORT-BACKLOG.md item 3), so this
                # exporter only ever targets models with exactly one true dynamic quantity (sequence
                # length), matching every model on the current roadmap (batch/hidden/heads are always
                # architecturally static). A topology routinely contains SEVERAL distinct "isN" names for
                # that one same quantity, not just one: CoreML's shape algebra mints a fresh opaque symbol
                # at any derivation step it can't simplify back to the original input symbol (confirmed
                # empirically -- an LFM2 ShortConv layer's causal pad+conv+slice, which provably preserves
                # sequence length, produces 4 distinct "isN" names downstream of its one "is0" input; the
                # modular-export path's own inter-slice boundaries surface even more of these as separate
                # declared inputs of a single slice). There is no cheap, reliable way to tell "several
                # names, one true quantity" apart from "two genuinely independent dynamic axes" from the
                # dim strings alone -- CoreML doesn't expose symbol-equality at this level, and an
                # input-count-based heuristic tried here produced false positives on real, correct
                # modular slices. If a future model genuinely needs a second independent dynamic axis, that would
                # surface as a numerical mismatch against the reference model, not a syntactic error here.
                #
                # Substituting each symbol OCCURRENCE (not the whole dim string) matters: a dim isn't
                # always bare "is936" -- coremltools' own shape inference can report a full ARITHMETIC
                # EXPRESSION over several such symbols, e.g. a reshape's "-1"-inferred axis surfacing as
                # "is936*is937*is938*is939*is940/1024" (confirmed on LFM2's GQA key/value reshape, which
                # crashed ggml_reshape_4d's element-count assertion once this was collapsed to the bare
                # string "n_tokens", discarding the "/1024" entirely). SymbolEnv's own expression evaluator
                # (src/core/symbol_env.cpp) supports `+ - * / ()`, so substituting every symbol occurrence
                # with "n_tokens" and keeping the surrounding arithmetic intact lets GraphBuilder evaluate
                # the whole expression correctly at build time instead.
                if has_dynamic_symbol(dim):
                    # Always try the real conv/cast/pad/concat/upsample-aware derivation first (see
                    # _infer_dynamic_dim_expr's own docstring for why blind substitution isn't always
                    # correct) -- this used to be gated behind "only for a BARE lone symbol, or an
                    # explicit per-op-type allowlist" on the theory that an already-composite MIL shape
                    # expression (e.g. "is936*is937.../1024") was safer left to plain substitution. That
                    # theory doesn't hold: `_infer_dynamic_dim_expr` ITSELF falls back to the exact same
                    # `self._sub_symbol(str(dim))` substitution for any op type (or any axis) it doesn't
                    # specifically understand -- so calling it unconditionally can never produce a WORSE
                    # answer than the gated version did, only occasionally a better one. The gate was
                    # real, growing technical debt in practice: every one of "pad"/"concat"/
                    # "upsample_nearest_neighbor"/"upsample_bilinear" needed adding to it by hand after
                    # each one's OWN correct `_infer_dynamic_dim_expr` case was silently unreachable from
                    # here (confirmed on Kokoro's STFT reflect-pad: `_infer_dynamic_dim_expr`'s "pad" case
                    # already computed the right answer, but this function's gate never called it, since
                    # MIL's own composite "isN + 20" string for a pad output isn't a bare fullmatch and
                    # "pad" wasn't yet on the allowlist -- blind-substituting just the embedded symbol gave
                    # "n_tokens + 20" instead of the real "600*n_tokens + 20").
                    torch_axis = list(var.shape).index(dim)
                    inferred = self._infer_dynamic_dim_expr(var, torch_axis)
                    shape.append(render(inferred if inferred is not None else self._sub_symbol(dim)))
                else:
                    shape.append(str(dim))
        
        # Loom expects fast-varying dimension first, so reverse standard shape order
        reversed_shape = list(reversed(shape))
        return {"name": name, "dtype": dtype, "shape": reversed_shape}

    def _ensure_mil_passes_applied(self):
        """Idempotently runs `apply_loom_mil_passes` (EXPORT-IMPROVEMENT-BACKLOG.md item 3) plus
        `annotate_dynamic_shapes` (EXPORT-ROADMAP.md R2b) over `self.program`, exactly once.

        `generate_graph_topology` calls this itself, at the top -- so it no longer matters whether a
        caller reaches it through `export()`'s own monolithic/modular dispatch, or (like every small
        TTS model's export script: Kokoro/VITS/StyleTTS2/Supertonic/Matcha's own `_build_topology`
        helpers) constructs a `LoomGGUFExporter` directly and calls `generate_graph_topology` without
        ever calling `export()` at all. Before this method existed, only the first group actually got
        the passes: `insert_explicit_broadcasts` (R2a) silently never ran for the second, since nothing
        there ever called `apply_loom_mil_passes` -- confirmed the hard way, via a snapshot diff against
        a pre-R2a baseline showing a genuinely dropped mutual-broadcast REPEAT in Matcha's encoder_logw
        mask computation. Memoized so a caller building several topologies off the same exporter/program
        only pays for the walk once.

        Skipped for the bespoke/advanced workflow (`export()`'s own comment on why): that path exists
        specifically to accept hand-built Programs (see test_compiler.py's MockOperation) that were
        never traced through `ct.convert()`'s standard pipeline and may contain synthetic ops standing
        in for ones MIL itself doesn't have -- a real MIL pass (`dead_code_elimination` in particular,
        which insists on internally-consistent var/op child-tracking) isn't meaningful there and isn't
        safe to run over a graph assembled by directly splicing Python op lists rather than through
        MIL's own block-mutation API. The same "is this bespoke" test `export()` used to run once at its
        own top now lives here, so every caller -- not just `export()` -- gets the same skip.
        """
        if self._mil_passes_applied or self.program is None:
            return
        is_bespoke = len(self.program.functions) > 1 and "main" in self.program.functions
        if not is_bespoke:
            # `fuse_attention` is opt-in per export (KV-CACHE.md decision 4): the SDPA pattern is
            # generic, so running it unconditionally would give the non-autoregressive TTS families an
            # ATTENTION node -- and a KV cache -- they must never have. `fuse_conv` is opt-in for the
            # identical reason, one op family over (BACKLOG.md P4.0.10): `conv_state` also defaults to
            # true, so a non-autoregressive model matching the causal-conv pattern would acquire
            # persistent state it must never have.
            apply_loom_mil_passes(self.program,
                                   fuse_attention=bool(self.kwargs.get("fuse_attention")),
                                   fuse_conv=bool(self.kwargs.get("fuse_conv")),
                                   attention_window=self.kwargs.get("attention_window"),
                                   number_across_functions=bool(
                                       self.kwargs.get("fuse_across_functions")),
                                   dense_attention=bool(self.kwargs.get("dense_attention")))
            self.facts.annotate_dynamic_shapes(self.program)
        self._mil_passes_applied = True

    def export(self):
        """
        Traverses the MIL program:
          - 'main' function becomes the embedded Lua driver script.
          - Other functions represent heavy submodules and become static topologies.
          - Weights and assets are serialized to GGUF.
        """
        is_bespoke = len(self.program.functions) > 1 and "main" in self.program.functions
        self._ensure_mil_passes_applied()

        if is_bespoke:
            # 1. Advanced / Bespoke Exporting Workflow
            print("Exporting via Advanced/Bespoke workflow...")
            for func_name, func in self.program.functions.items():
                if func_name == "main":
                    # MIL's own function name on the left, the emitted Lua entry point's on the right
                    # -- they were the same string until KV-CACHE.md's N.1 and are unrelated concepts.
                    self.transpile_to_lua(func, name="infer")
                else:
                    self.topologies[func_name] = self.generate_graph_topology(func, func_name)
            driver_script = self._finalize_driver()
        elif self.kwargs.get("modular_layout") is not None:
            # Modular-export blueprint (EXPORT-IMPROVEMENT-BACKLOG.md item 2): `self.program` here is
            # NOT a single flattened trace -- it has no "main" function at all, just one Function per
            # independently-traced submodule (prefix/aux/layer_i/suffix_i) -- so there is no monolithic
            # fallback to degrade to on failure; a bug here should fail loudly, not silently produce a
            # working-looking but wrong export.
            self.apply_modular_export()
            driver_script = self._finalize_driver()
        else:
            self.apply_monolithic_export()
            driver_script = self._finalize_driver()

        # 3. Serialization Phase
        self.write_gguf(driver_script)
        return self.output_path

    def _finalize_driver(self) -> str:
        """Runs the driver IR's own two checks over whichever path built the script, then codegens it.

        Every path lands here. The two synthesized ones now build their script through a
        `DriverBuilder`, which has already run both of these -- they are idempotent, and keeping them
        here is what holds the bespoke transpile path (which has no builder, because it lowers a MIL
        `main` function op by op rather than assembling components) to exactly the same two checks."""
        validate(self.driver_script.entry)
        check_subgraph_calls(self.driver_script.entry, self.topologies)
        script = self.driver_script.render()
        # A synthesized driver plus a hand-written top-level chunk beside it (`driver_appendix`): a
        # function a HOST calls by name, which runs no topology -- PLaMo's `translation_prompt`, which
        # builds a PFML3 prompt's ids (loom.cpp ADR-132). Refused if it names `loom.run_subgraph`: a
        # chunk that ran a graph would bypass both checks above.
        appendix = self.kwargs.get("driver_appendix")
        if appendix:
            if "run_subgraph" in appendix:
                raise ValueError("driver_appendix runs a topology; it is for host-called helpers only")
            script = script + "\n" + appendix
        return script

    def _driver_context(self, topologies=None) -> DriverContext:
        """What a `DriverComponent` emits against. Every topology this exporter produces shares one
        root axis (`self.root_axis`) -- unlike a multi-phase export, where each phase declares its
        own -- so the map is built by filling that in for each."""
        names = self.topologies if topologies is None else topologies
        return DriverContext(
            topologies=self.topologies,
            axes={name: self.root_axis for name in names},
            weights=None,
        )

    def apply_monolithic_export(self):
        print("Exporting via Automatic Monolithic path...")
        main_func = self.program.functions["main"]
        self.topologies["main_topology"] = self.generate_graph_topology(main_func, "main_topology")

        first_input = "tokens"
        feature_scale = 1
        if main_func.inputs:
            first_input_var = list(main_func.inputs.values())[0]
            first_input = self.safe_name(list(main_func.inputs.keys())[0])
            if hasattr(first_input_var, "shape") and len(first_input_var.shape) == 3:
                # For 3D shapes [batch, seq, feature], scale tokens by the last dimension (feature size)
                try:
                    feature_scale = int(first_input_var.shape[2])
                except (ValueError, TypeError):
                    pass

        n_tokens_expr = Len(first_input)
        if feature_scale > 1:
            n_tokens_expr = BinOp("floordiv", Len(first_input), Lit(feature_scale))

        # The traced function's own declared-input order IS the emission order here: the host-computed
        # bindings read `n_tokens_expr`, which reads the first input, so anything that reordered this
        # would produce a driver reading a symbol before it is bound -- which `driver_ir.validate`
        # catches, but only after the fact.
        # {input name: samples per unit of the root axis} for the graph's stochastic leaves, from the
        # family's own `backend_kwargs` -- see `_binding_kind`.
        noise_inputs = dict(self.kwargs.get("noise_inputs") or {})
        defaulted_inputs = dict(self.kwargs.get("defaulted_inputs") or {})
        bindings = tuple(
            (self.safe_name(name),
             _binding_kind(self.safe_name(name), noise_inputs, defaulted_inputs))
            for name in main_func.inputs.keys()
        )
        # The synthesized windowed masks have no MIL var, so they are not in `main_func.inputs` -- they
        # exist only on the emitted topology (`_route_windowed_masks`). Appended rather than merged in
        # traced order because they are host-computed like every other MASK binding and read only
        # `n_tokens`/`n_past`, which the traced inputs above have already bound.
        bindings = bindings + tuple(
            (name, MASK) for name in sorted(self.mask_windows) if name not in dict(bindings)
        )
        input_names = tuple(name for name, _ in bindings)

        # Through `SYNTHESIZED_BUILDERS` rather than by naming the class, so the table P4.0.7's
        # catalogue attributes components to models with is the one the exporter really builds from.
        # A second entry, `infer_with_past`, only for a topology whose ATTENTION nodes carry a cache
        # (KV-CACHE.md 3.3). Derived from the emitted graph rather than from `fuse_attention`, for the
        # same reason `GraphTopology::uses_kv_cache()` is derived on the engine side (decision 5): the
        # request to fuse and the presence of a fused node are two different facts, and a block the
        # pattern declined to match would otherwise get a decode loop with nothing to decode against.
        # A frame-wise classifier reduces its whole output rather than one row of it, so it gets its own
        # builder rather than a mode of the causal-LM one (BACKLOG.md P4.0.17). NAMED by the family
        # through `backend_kwargs()` rather than inferred here, because this is the one case where the
        # decomposition does not determine the orchestration -- Conformer-CTC is a `Flattened` export
        # like Qwen3 and shares none of its host-side shape. Naming it is also what keeps P4.0.7's
        # catalogue honest: `component_registry.usage()` reads the same declaration, so it cannot
        # attribute `argmax_epilogue` to a model that does not use it.
        if self.kwargs.get("driver_builder") == "CtcGreedy":
            self.apply_ctc_greedy_export(bindings, input_names, n_tokens_expr)
            return

        # And the token classifier's (P5, family 12), which is the same single forward pass reduced a
        # third way: every row, no collapse. Named by the family through `backend_kwargs()` for the
        # reason the CTC branch above is -- both are `Flattened` exports whose orchestration the
        # decomposition does not determine.
        if self.kwargs.get("driver_builder") == "TokenLabels":
            self.apply_token_labels_export(bindings, input_names, n_tokens_expr)
            return

        # And family 11's, which reduces nothing at all: a codec decoder's output is the waveform.
        # Family 13's embeddings and class probabilities are the same shape of driver.
        if self.kwargs.get("driver_builder") in ("CodecDecode", "ReturnOutput"):
            self.apply_codec_decode_export(bindings, input_names, n_tokens_expr)
            return

        # The checkpoint's own decode facts, from the family's `backend_kwargs` (P4.23/P4.24). Both are
        # absent for every family that does not generate text, and absent is what emits the driver Lua
        # that was emitted before either existed.
        #
        # `eos_token_ids` is the FULL set: the first is what `tokenizer.ggml.eos_token_id` also holds
        # and what the host passes as `inputs.eos_token`, the rest are `extra_eos_tokens` -- the ids an
        # instruction-tuned turn actually ends on. A loop that knows only the first runs to
        # `max_new_tokens` on every utterance, which is the runaway half of P4.23.
        eos_ids = list(self.kwargs.get("eos_token_ids") or [])
        sampling = self.kwargs.get("sampling_defaults")

        cached = self._topology_uses_kv_cache(self.topologies["main_topology"])
        decode = None
        if cached:
            blockers = self._non_cached_sequence_state(self.topologies["main_topology"])
            if blockers:
                print(f"  no infer_with_past: {', '.join(blockers)} mixes across the token axis with "
                      f"state the KV cache does not hold, so a decode step at n_tokens=1 cannot see "
                      f"its own history. Exporting infer (prefill) only.")
            else:
                decode = PrefillDecodeLoop(topology="main_topology", bindings=bindings,
                                           inputs=input_names, mask_windows=self.mask_windows,
                                           default_eos_token=eos_ids[0] if eos_ids else -1,
                                           extra_eos_tokens=tuple(eos_ids[1:]),
                                           sampling=sampling)
        # Retain and reduce by name for KV-cached topologies -- the causal LMs, whose vocab is what
        # makes the Lua marshalling cap reachable at all (BACKLOG.md P4.0.14). Every other family keeps
        # returning its tensor, so no ASR/TTS driver text moves. One `cached` for both halves: which
        # component binds the logits and which one reads them is a single decision, and splitting it
        # across two independently-computed conditions is how the two ends of an edge drift apart.
        self.driver_script = SYNTHESIZED_BUILDERS["Flattened"](
            inputs=DriverInputs(bindings=bindings, n_tokens=n_tokens_expr,
                                 mask_windows=self.mask_windows),
            call=MonolithicCall(topology="main_topology", inputs=input_names, n_tokens=n_tokens_expr,
                                 retained=cached),
            epilogue=ArgmaxEpilogue(out_var="_mono_out", shape_var="_mono_shape",
                                    n_tokens=n_tokens_expr,
                                    retained_module="main_topology" if cached else None,
                                    sampling=sampling if cached else None),
            decode=decode,
        ).build(self._driver_context())

    def apply_codec_decode_export(self, bindings, input_names, n_tokens_expr):
        """The codec-decoder driver: one forward pass over the codes, and hand back what came out.

        NOT retained, unlike the other two orchestration-keyed paths. Retaining exists so a reduction
        can happen engine-side and the tensor never becomes a Lua table -- but here the tensor IS the
        return value, so it has to cross the boundary either way, and retaining would only add a
        second call to fetch it.
        """
        chunk = dict(self.kwargs.get("codec_chunk") or {})
        inputs = DriverInputs(bindings=bindings, n_tokens=n_tokens_expr,
                              noise=dict(self.kwargs.get("noise_inputs") or {}))
        if chunk.get("chunk_frames"):
            # A codec whose reference decodes in bounded windows (Qwen3-TTS's 12 Hz tokenizer is the
            # first). The loop replaces the single call and binds a different local, so the epilogue
            # returns that one -- everything else about the driver is unchanged.
            from .driver_components import ChunkedCodecCall
            from .lua_library import LuaLibrary

            call = ChunkedCodecCall(
                topology="main_topology", inputs=input_names,
                codes_var=input_names[0],
                codes_per_frame=int(chunk["codes_per_frame"]),
                hop_length=int(chunk["hop_length"]),
                chunk_frames=int(chunk["chunk_frames"]),
                left_context_frames=int(chunk["left_context_frames"]),
            )
            self.driver_script = SYNTHESIZED_BUILDERS["CodecDecode"](
                inputs=inputs, call=call,
                library=LuaLibrary(uses=("array_slice",)),
                epilogue=DriverReturn(values=(call.out_var,)),
            ).build(self._driver_context())
            return

        if chunk.get("frames_per_block"):
            # One call, padded to whole blocks and trimmed (MOSS-Audio-Tokenizer is the first).
            from .driver_components import PaddedCodecCall
            from .lua_library import LuaLibrary

            call = PaddedCodecCall(
                topology="main_topology", inputs=input_names,
                codes_var=input_names[0],
                codes_per_frame=int(chunk["codes_per_frame"]),
                frames_per_block=int(chunk["frames_per_block"]),
                samples_per_frame=int(chunk["samples_per_frame"]),
                pad_code=int(chunk["pad_code"]),
            )
            self.driver_script = SYNTHESIZED_BUILDERS["CodecDecode"](
                inputs=inputs, call=call,
                library=LuaLibrary(uses=("array_slice",)),
                epilogue=DriverReturn(values=(call.out_var,)),
            ).build(self._driver_context())
            return

        self.driver_script = SYNTHESIZED_BUILDERS["CodecDecode"](
            inputs=inputs,
            call=MonolithicCall(topology="main_topology", inputs=input_names, n_tokens=n_tokens_expr,
                                 retained=False),
            epilogue=DriverReturn(values=("_mono_out",)),
            # A frame model's live door, when the family measured one (loom.cpp ADR-120).
            stream=tuple(self.kwargs.get("stream_components") or ()),
        ).build(self._driver_context())

    def apply_token_labels_export(self, bindings, input_names, n_tokens_expr):
        """The token-classifier driver: one forward pass over the sentence, then one label per token.

        Takes the same three precomputed pieces `apply_ctc_greedy_export` does, and for the same
        reason: the declared-input bindings and the root-axis expression are properties of the traced
        graph, and three paths that each recomputed them could disagree about them.

        Unlike the CTC branch there is nothing to validate here. That branch needs a blank id only the
        checkpoint knows; this one needs no constant at all, which is what makes family 12 the smallest
        template on the roadmap -- the label NAMES are metadata a host reads (`loom.labels`), not
        something the driver has to hold.
        """
        self.driver_script = SYNTHESIZED_BUILDERS["TokenLabels"](
            inputs=DriverInputs(bindings=bindings, n_tokens=n_tokens_expr),
            call=MonolithicCall(topology="main_topology", inputs=input_names, n_tokens=n_tokens_expr,
                                 retained=True),
            epilogue=TokenLabelsEpilogue(retained_module="main_topology"),
        ).build(self._driver_context())

    def apply_ctc_greedy_export(self, bindings, input_names, n_tokens_expr):
        """The NeMo CTC driver: one forward pass over the waveform, then greedy decode (P4.0.17).

        Takes the pieces `apply_monolithic_export` has already computed rather than recomputing them --
        the declared-input bindings and the root-axis expression are properties of the traced graph, not
        of what the host does with its output, and the two paths must not be able to disagree about
        them.
        """
        if self.kwargs.get("ctc_blank_id") is None:
            raise ValueError(
                "driver_builder='CtcGreedy' was requested without `ctc_blank_id`. The blank is the "
                "head's last class and only the checkpoint knows how many there are, so the family "
                "must supply it (ASRNemoEncoderExportConfig reads it during build_trace)."
            )
        blank_id = int(self.kwargs["ctc_blank_id"])
        self.driver_script = SYNTHESIZED_BUILDERS["CtcGreedy"](
            # `defaults` is empty for families 1 and 4, whose graphs take the waveform and nothing
            # else, so their drivers do not move. Family 5's graph takes a prompt beside it.
            inputs=DriverInputs(bindings=bindings, n_tokens=n_tokens_expr,
                                defaults=dict(self.kwargs.get("defaulted_inputs") or {})),
            # Retained for the same reason a large-vocab LM retains: the reduction is engine-side, so
            # the [n_classes, n_frames] logits never become a Lua table.
            call=MonolithicCall(topology="main_topology", inputs=input_names, n_tokens=n_tokens_expr,
                                 retained=True),
            epilogue=CtcGreedyEpilogue(retained_module="main_topology", blank_id=blank_id),
            # The pipeline's strided chunks, live, when the family declares them (loom.cpp ADR-126).
            stream=tuple(self.kwargs.get("stream_components") or ()),
        ).build(self._driver_context())

    # Ops that mix along the TOKEN axis and carry their own cross-step state, which the KV cache does
    # not hold: it stores K/V per attention block and nothing else. A topology containing one of these
    # cannot be stepped a token at a time, because the op would be handed a length-1 window with no
    # history -- semantically wrong even where the shapes happen to work out.
    #
    # Found by running it: LFM2-350M is a hybrid, 6 attention blocks and 10 ShortConv ones, and its
    # `infer_with_past` failed inside the first conv layer's own slice ("VIEW: resolved shape
    # [1,1024,1,] ... needs 16380 bytes but parent has 12288"). The shape error is the symptom; the
    # cause is that a causal depthwise convolution is stateful across steps and has no cache.
    #
    # An allow-list by exclusion rather than by enumeration, because the safe set is the open one:
    # everything else in a decoder block (MUL_MAT, ADD, the norms, ROPE, SILU, ...) is position-wise or
    # head-wise and computes the same thing for token t whether or not tokens 0..t-1 are present.
    # This set SHRINKS -- one entry per op that gains a state slot. `SHORT_CONV` is deliberately absent
    # rather than listed-and-excepted: it mixes along the token axis AND carries its own history, which
    # is exactly the property that makes an op safe here, so the rule reads the same for it as for
    # MUL_MAT. `CONV_1D_DW` stays, because an UNFUSED causal conv is still stateless -- a topology gets
    # a decode loop only if the fusion actually replaced its convs (BACKLOG.md P4.0.10).
    _NON_CACHED_SEQUENCE_STATE_OPS = frozenset({
        "CONV_1D", "CONV_1D_DW", "CONV_2D", "CONV_2D_DW", "CONV_TRANSPOSE_1D", "CONV_TRANSPOSE_2D",
        "CONV_FLOW_REVERSE", "SSM_CONV", "SSM_SCAN", "RWKV_WKV6", "RWKV_WKV7",
    })

    @classmethod
    def _non_cached_sequence_state(cls, topo: dict) -> list:
        """The op types in `topo` that make a token-at-a-time decode step invalid, sorted."""
        return sorted({
            node["op"] for node in topo.get("nodes", [])
            if node["op"] in cls._NON_CACHED_SEQUENCE_STATE_OPS
        })

    @staticmethod
    def _topology_uses_kv_cache(topo: dict) -> bool:
        """Does this topology contain an `ATTENTION` node with a cache -- the engine-side
        `GraphTopology::uses_kv_cache()` question, asked on the exporter's own dict.

        `kv_cache` defaults to TRUE in `op_attention`, so reading a missing attr as false would report
        exactly the models that need a cache as not needing one (the same trap KV-CACHE.md 1.2 records
        on the C++ side)."""
        return any(
            node["op"] == "ATTENTION" and node.get("attrs", {}).get("kv_cache", True)
            for node in topo.get("nodes", [])
        )

    def apply_modular_export(self):
        """
        Synthesizes the driver for a modular-export blueprint (`kwargs["modular_layout"]`, a
        `ModularExportResult` from modular_export.py): one real, independently-traced Function per
        prefix/aux/layer_i/suffix_i submodule. Every function is self-contained by construction (no
        cross-slice variable leakage to detect, unlike partitioning a single flattened trace by scope
        would), so this only has to generate each function's topology directly
        (`generate_graph_topology(func, name)`, no ops_list/inputs_dict reconstruction) and chain
        SubgraphCalls prefix -> [aux] -> layer_0..N-1 -> suffix_0..M-1 -> argmax.
        """
        print("Exporting via Modular-Blueprint path...")
        layout = self.kwargs["modular_layout"]
        functions = self.program.functions
        special_names = set(HOST_COMPUTED_INPUT_NAMES)

        def is_aux_input(name):
            return layout.aux_kwarg and (name == layout.aux_kwarg or name.startswith(layout.aux_kwarg + "_"))

        has_aux = layout.aux_output_names is not None
        stage_names = ["prefix"] + (["aux"] if has_aux else []) \
            + [f"layer_{i}" for i in range(layout.num_layers)] + layout.suffix_names

        # 1. Generate topologies for every submodule function. generate_graph_topology drops any
        # declared input no node actually reads (post dead-node-pruning) -- e.g. LFM2's conv-type
        # layers never touch `position_embeddings`, only its attention-type layers do, so which inputs
        # survive can differ PER LAYER even though they were traced with an identical call signature.
        # Wiring below must therefore consult each stage's own post-filter declared inputs, never a
        # single shared name list.
        for name in stage_names:
            self.topologies[name] = self.generate_graph_topology(functions[name], name)

        def declared_inputs(name):
            return [inp["name"] for inp in self.topologies[name]["inputs"]]

        prefix_input_names = declared_inputs("prefix")
        chain_in_names = [n for n in prefix_input_names if n not in special_names]
        if len(chain_in_names) != 1:
            raise ValueError(f"prefix submodule must declare exactly one non-special input, got {prefix_input_names}")
        first_input = self.safe_name(chain_in_names[0])
        n_tokens_expr = Len(first_input)

        # 2. `first_input` (the caller-supplied token-ids input) must be bound before anything below
        # reads n_tokens_expr, mirroring apply_monolithic_export's own ordering. The host-computed
        # names follow it, sorted -- unlike the monolithic path there is no single traced function
        # whose declared-input order could be used, since each stage declares its own subset.
        special_needed = set()
        for name in stage_names:
            special_needed.update(n for n in declared_inputs(name) if n in special_names)
        bindings = [(first_input, CALLER)] + [
            (self.safe_name(name), _binding_kind(name)) for name in sorted(special_needed)
        ]
        # The windowed masks `_route_windowed_masks` synthesized on the emitted topologies, host-computed
        # like every other MASK binding (see `apply_monolithic_export`). None for any model without
        # sliding-window attention, LFM2 included.
        bindings += [(name, MASK) for name in sorted(self.mask_windows)
                     if name not in dict(bindings)]

        # 3. Prefix.
        #
        # From here on every stage RETAINS its output (BACKLOG.md P4.0.12): a chain edge is a
        # `[n_embd, n_tokens]` hidden state the driver only threads onward, and marshalling it made two
        # copies of a value nobody looks at -- a device->host->device round trip per edge per step once
        # a second backend exists. Each stage's consumer therefore names the producing MODULE
        # (`OutputRef`) instead of a Lua local, and `driver_ir.check_subgraph_calls` is what checks that
        # the two agree, since a module name is invisible to `validate`.
        stages = [ChainStage(
            topology="prefix", outputs=(), retained=True,
            inputs={self.safe_name(n): IRVar(self.safe_name(n)) for n in prefix_input_names},
        )]
        chain_src = OutputRef("prefix")

        # 4. Auxiliary submodule (computed once, shared across every repeated-block call below) -- e.g.
        # LFM2's rotary-embedding table, computed once in Lfm2Model.forward and threaded into every
        # decoder layer as `position_embeddings=(cos, sin)`.
        aux_refs = None
        if has_aux:
            aux_input_names = declared_inputs("aux")
            aux_chain_names = [n for n in aux_input_names if n not in special_names]
            if len(aux_chain_names) > 1:
                raise ValueError(f"aux submodule must declare at most one non-special input, got {aux_input_names}")
            aux_inputs_tbl = {}
            for n in aux_input_names:
                safe_n = self.safe_name(n)
                # The aux submodule's own non-special input (if it has one -- it may not, e.g. LFM2's
                # pos_emb is called with the real hidden_states value purely for its dtype/device, which
                # the traced graph never ends up actually depending on) plays the same "current chain
                # tensor" role a repeated-block call's primary input does -- feed it the same value.
                aux_inputs_tbl[safe_n] = chain_src if n in aux_chain_names else IRVar(safe_n)
            # The aux submodule's i-th declared OUTPUT, addressed positionally exactly as before -- the
            # index is now the store's 1-based one rather than a local's position in a capture list.
            aux_refs = [OutputRef("aux", index=i + 1) for i in range(len(layout.aux_output_names))]
            stages.append(ChainStage(
                topology="aux", outputs=(), retained=True, inputs=aux_inputs_tbl,
            ))

        # 5. Repeated block, threading `chain_var` (hidden_states) from one layer's output into the
        # next's input. Each layer's OWN declared inputs are consulted independently (see the comment on
        # step 1).
        for i in range(layout.num_layers):
            layer_name = f"layer_{i}"
            layer_inputs = declared_inputs(layer_name)
            chain_names_i = [n for n in layer_inputs if n not in special_names and not is_aux_input(n)]
            if len(chain_names_i) != 1:
                raise ValueError(f"repeated block must declare exactly one non-special, non-aux input, got {layer_inputs}")
            chain_name_i = chain_names_i[0]

            inputs_tbl = {}
            for n in layer_inputs:
                safe_n = self.safe_name(n)
                if n == chain_name_i:
                    inputs_tbl[safe_n] = chain_src
                elif is_aux_input(n):
                    idx = 0 if n == layout.aux_kwarg else int(n[len(layout.aux_kwarg) + 1:])
                    inputs_tbl[safe_n] = aux_refs[idx]
                else:
                    inputs_tbl[safe_n] = IRVar(safe_n)

            stages.append(ChainStage(
                topology=layer_name, outputs=(), retained=True, inputs=inputs_tbl,
            ))
            chain_src = OutputRef(layer_name)

        # 6. Suffix chain (e.g. final norm + lm_head).
        for name in layout.suffix_names:
            in_names = declared_inputs(name)
            if len(in_names) != 1:
                raise ValueError(f"suffix submodule '{name}' must declare exactly one input, got {in_names}")
            stages.append(ChainStage(
                topology=name, outputs=(), retained=True,
                inputs={self.safe_name(in_names[0]): chain_src},
            ))
            chain_src = OutputRef(name)

        # 7. The last stage is no exception (BACKLOG.md P4.0.14). Its output is not an intermediate --
        # it is the logits the epilogue argmaxes, a genuinely host-side control decision -- but the
        # *decision* is one integer, and marshalling a [n_vocab, n_tokens] table to compute it is what
        # capped this path at ~2048 prompt tokens on a 65536-wide vocab. The epilogue reduces the
        # retained output by module name instead, so the only value this chain ever moves across the
        # boundary is the token id itself.
        #
        # `check_subgraph_calls` is what holds the two halves together: the epilogue names the module
        # the last stage retained, and a mismatch is an export-time error rather than a read of
        # something that was never stored.
        final_module = stages[-1].topology

        # 8. A generation loop beside `infer` when the chain's blocks carry caches -- the monolithic
        # path's rule, asked of every stage: a decode step runs the whole chain, so one stage left
        # with token-axis state the caches do not hold (an unfused conv) makes every step wrong.
        eos_ids = list(self.kwargs.get("eos_token_ids") or [])
        sampling = self.kwargs.get("sampling_defaults")
        stage_topologies = [self.topologies[stage.topology] for stage in stages]
        cached = any(self._topology_uses_kv_cache(topo) for topo in stage_topologies)
        decode = None
        if cached:
            blockers = sorted({op for topo in stage_topologies
                               for op in self._non_cached_sequence_state(topo)})
            if blockers:
                print(f"  no infer_with_past: {', '.join(blockers)} mixes across the token axis with "
                      f"state the caches do not hold. Exporting infer (prefill) only.")
                cached = False
            else:
                decode = PrefillDecodeLoop(
                    topology=final_module, bindings=tuple(bindings),
                    inputs=tuple(declared_inputs(final_module)), mask_windows=self.mask_windows,
                    default_eos_token=eos_ids[0] if eos_ids else -1,
                    extra_eos_tokens=tuple(eos_ids[1:]), sampling=sampling, chain=tuple(stages),
                )

        # 9. Same argmax epilogue the monolithic path uses -- two of this builder's three components
        # are shared with it, which is the smallest real instance of P4.0.7's reuse claim, and since
        # P4.0.14 they are shared in the same MODE as well: both paths retain and reduce by name.
        self.driver_script = SYNTHESIZED_BUILDERS["Modular"](
            inputs=DriverInputs(bindings=tuple(bindings), n_tokens=n_tokens_expr,
                                mask_windows=self.mask_windows),
            chain=ModularChain(stages=tuple(stages), n_tokens=n_tokens_expr),
            epilogue=ArgmaxEpilogue(n_tokens=n_tokens_expr, retained_module=final_module,
                                    sampling=sampling if cached else None),
            decode=decode,
        ).build(self._driver_context())

    def transpile_to_lua(self, func: Function, name="infer"):
        """
        Transpiles the main MIL orchestration function to a Lua JIT driver script. `name` is the
        emitted Lua entry point (`DriverBuilder.entry_name`'s equivalent for the path that has no
        builder), not the MIL function's own name.
        """
        # Track the first input variable name to dynamically derive n_tokens
        self.first_input = "tokens"
        if func.inputs:
            self.first_input = self.safe_name(list(func.inputs.keys())[0])

        body = []
        # Unpack incoming inputs
        for inp_name in func.inputs.keys():
            safe_inp = self.safe_name(inp_name)
            body.append(Local(safe_inp, FieldAccess("inputs", safe_inp)))

        # Transpile operations inside function block
        body.extend(self.transpile_block(func))

        # Unpack and return outputs
        output_names = [self.safe_name(v.name) for v in func.outputs]
        body.append(Return([IRVar(n) for n in output_names]))

        # No builder: this path lowers a hand-built MIL `main` function op by op rather than assembling
        # components, which is what `Decomposition.driver_builder` returning None records. It still
        # produces the same artifact, so `_finalize_driver` holds it to the same two checks.
        self.driver_script = DriverScript(prelude=[], entry=IRFunction(name, ["inputs"], body))

    def transpile_block(self, block: Block) -> list:
        stmts = []
        for op in block.operations:
            stmts.extend(self.transpile_operation(op))
        return stmts

    def transpile_operation(self, op: Operation) -> list:
        op_type = op.op_type
        output_names = [self.safe_name(v.name) for v in op.outputs]

        # A. Constant Serialization
        if op_type == "const":
            val = op.val.val
            if isinstance(val, np.ndarray) and val.size > 100:
                weight_name = self.safe_name(op.outputs[0].name)
                self.weights[weight_name] = val
                return [RawBlock([f"-- Weight {weight_name} packaged in GGUF"])]
            return [Local(output_names[0], RawExpr(self.format_lua_val(val)))]

        # B. Autoregressive / Loop Control Flow
        if op_type == "while_loop":
            cond_block = op.blocks[0]
            body_block = op.blocks[1]

            cond_stmts = self.transpile_block(cond_block)
            cond_var = self.safe_name(cond_block.outputs[0].name)
            body_stmts = self.transpile_block(body_block)
            loop_body = cond_stmts + [If(UnaryOp("not", IRVar(cond_var)), [Break()])] + body_stmts
            return [While(Lit(True), loop_body)]

        # C. Conditional Branches
        if op_type == "cond":
            true_block = op.blocks[0]
            false_block = op.blocks[1]
            pred_var = self.safe_name(op.inputs["pred"].name)

            true_stmts = self.transpile_block(true_block)
            false_stmts = self.transpile_block(false_block)

            # `cond`'s own output(s) are each block's own returned var (true_block.outputs[i] /
            # false_block.outputs[i] map positionally to op.outputs[i]) -- neither branch's own `local`
            # declarations survive past the if/else in Lua (block-scoped), so the result name is declared
            # OUTSIDE the if/else via LocalDecl and plain-assigned (Assign, no `local`) from inside each
            # arm. Previously this case didn't bind op.outputs at all, silently leaving any use of the
            # cond's result reading an undeclared global (nil) -- caught by validate() once the IR
            # rewrite made "read before defined" a mechanical, export-time check instead of a runtime bug.
            decls = []
            for i, out_var in enumerate(op.outputs):
                out_name = self.safe_name(out_var.name)
                decls.append(LocalDecl(out_name))
                true_stmts = true_stmts + [Assign(out_name, IRVar(self.safe_name(true_block.outputs[i].name)))]
                false_stmts = false_stmts + [Assign(out_name, IRVar(self.safe_name(false_block.outputs[i].name)))]

            return decls + [If(IRVar(pred_var), true_stmts, false_stmts)]

        # D. Submodule Dispatch
        if op_type in self.program.functions:
            inputs_tbl = {k: IRVar(self.safe_name(v.name)) for k, v in op.inputs.items() if hasattr(v, "name")}
            n_tokens_expr = Len(self.first_input)
            n_past_expr = Lit(0)
            if "n_tokens" in op.inputs:
                n_tokens_expr = IRVar(self.safe_name(op.inputs["n_tokens"].name))
            if "n_past" in op.inputs:
                n_past_expr = IRVar(self.safe_name(op.inputs["n_past"].name))
            return [SubgraphCall(outputs=output_names, module=op_type,
                                  axes={self.root_axis: n_tokens_expr, "n_past": n_past_expr},
                                  inputs=inputs_tbl)]

        # E. Fast Host Math Mapping
        if op_type == "argmax":
            x_name = self.safe_name(op.inputs["x"].name)
            # Retrieve shape to get vocabulary size (ne0 dimension)
            x_info = self.get_var_info(op.inputs["x"])
            n_vocab = int(x_info["shape"][0])
            # Row index is the last row (seq_len - 1), which is #first_input - 1
            row_expr = BinOp("-", Len(self.first_input), Lit(1))
            return [Argmax(output_names[0], x_name, Lit(n_vocab), row_expr)]

        if op_type == "range":
            start = self.safe_name(op.inputs["start"].name)
            end = self.safe_name(op.inputs["end"].name)
            return [Local(output_names[0], Call("loom.range", [IRVar(start), IRVar(end)]))]

        if op_type == "causal_mask":
            n_tokens = self.safe_name(op.inputs["n_tokens"].name)
            n_past = self.safe_name(op.inputs["n_past"].name)
            return [Local(output_names[0], Call("loom.causal_mask", [IRVar(n_tokens), IRVar(n_past)]))]

        if op_type in ("random_normal", "random_uniform"):
            # Unlike generate_graph_topology's own static-topology walk (which can NEVER satisfy a
            # random op -- see that function's own comment), this driver-level walk CAN: `main`'s body
            # is genuine Lua, already calling host functions mid-script (range/causal_mask above), so a
            # random op here maps directly onto the existing loom.gaussian_array/loom.uniform_array host
            # RNG functions (src/core/lua_bridge.cpp) real hand-written drivers already use.
            shape_var = op.inputs.get("shape")
            if static_value(shape_var) is None:
                raise NotImplementedError(
                    f"{op_type} op '{op.name}' has a non-constant 'shape' input, which this exporter "
                    "doesn't support (the sample count passed to loom.gaussian_array/uniform_array must "
                    "be a compile-time constant)."
                )
            n = 1
            for d in shape_var.val:
                n *= int(d)

            if op_type == "random_normal":
                mean_var, stddev_var = op.inputs.get("mean"), op.inputs.get("stddev")
                mean = float(static_scalar(mean_var, 0.0))
                stddev = float(static_scalar(stddev_var, 1.0))
                if mean != 0.0 or stddev != 1.0:
                    raise NotImplementedError(
                        f"random_normal op '{op.name}' has mean={mean}/stddev={stddev} -- this exporter "
                        "only supports the standard N(0,1) case loom.gaussian_array itself draws "
                        "(compose an explicit MUL/ADD after it for any other mean/stddev)."
                    )
                return [Local(output_names[0], Call("loom.gaussian_array", [Lit(n)]))]

            low_var, high_var = op.inputs.get("low"), op.inputs.get("high")
            low = float(static_scalar(low_var, 0.0))
            high = float(static_scalar(high_var, 1.0))
            if low != 0.0 or high != 1.0:
                raise NotImplementedError(
                    f"random_uniform op '{op.name}' has low={low}/high={high} -- this exporter only "
                    "supports the standard U(0,1) case loom.uniform_array itself draws (compose an "
                    "explicit MUL/ADD after it for any other range)."
                )
            return [Local(output_names[0], Call("loom.uniform_array", [Lit(n)]))]

        # F. Fallback for generic SSA arithmetic
        inputs = [self.safe_name(v.name) for k, v in op.inputs.items() if hasattr(v, "name")]
        if len(inputs) == 2:
            op_symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(op_type)
            if op_symbol:
                return [Local(output_names[0], BinOp(op_symbol, IRVar(inputs[0]), IRVar(inputs[1])))]
        return [RawBlock([f"-- Fallback: host math implementation for {op_type}"])]

    def format_lua_val(self, val):
        if isinstance(val, (int, float, bool)):
            return str(val).lower()
        if isinstance(val, str):
            return f"'{val}'"
        if isinstance(val, np.ndarray):
            return "{" + ", ".join(map(str, val.flatten())) + "}"
        return "nil"

    def generate_graph_topology(self, func: Function, func_name: str, ops_list=None, inputs_dict=None) -> dict:
        """
        Walks a heavy submodule MIL graph and serializes it to a static graph topology.
        """
        self._ensure_mil_passes_applied()
        ctx = TopologyContext(func_name)
        nodes = ctx.nodes
        topo_inputs = ctx.topo_inputs
        aliases = ctx.aliases

        inputs = inputs_dict if inputs_dict is not None else (func.inputs if func else {})
        operations = ops_list if ops_list is not None else (func.operations if func else [])

        # EXPORT-IMPROVEMENT-BACKLOG.md item 4: an "lstm" op can't be translated into ordinary static
        # topology nodes the way every other op_type below is -- ggml has no native LSTM/GRU op, and
        # unlike e.g. `linear`/`matmul`, correct recurrence needs a genuine host-side per-timestep loop
        # (see recurrent.py's own module docstring and loom_exporter/test_recurrent.py's
        # verified topology-generation logic), not a fixed sequence of graph nodes. `generate_graph_topology`
        # only ever returns ONE static topology for the whole `operations` list it's given; splitting a
        # function at an "lstm" op boundary into "pre-LSTM topology -> recurrent stepper call ->
        # post-LSTM topology" driver segments is real, unimplemented follow-up work, not something this
        # call can do safely.
        # Fail loudly and specifically here rather than either silently mistranslating (there's no OP_MAP
        # entry for "lstm" so it would otherwise hit the generic "missing a ggml mapping" message, which
        # doesn't explain why or point at the real fix) or leaving a caller to guess.
        if any(op.op_type in ("lstm", "gru") for op in operations):
            raise NotImplementedError(
                f"generate_graph_topology('{func_name}'): contains an '{next(op.op_type for op in operations if op.op_type in ('lstm', 'gru'))}' "
                "op. ggml has no native LSTM/GRU op -- correct recurrence needs a real per-timestep "
                "stepper (see loom_exporter/recurrent.py and the new "
                "LoomLuaBridge::l_run_recurrent C++ binding, which generalizes the existing "
                "BiLstmStepper), not a static topology. Auto-wiring this into the generic export "
                "profiles (monolithic/modular-blueprint driver synthesis) is unimplemented "
                "follow-up work -- for now, build the per-timestep topologies directly via "
                "recurrent.build_lstm_cell_topologies() and drive them with loom.run_recurrent() in a "
                "hand-written driver script, the same way tools/convert_kokoro/kokoro_driver.lua does "
                "today via BiLstmStepper."
            )

        resolve = ctx.resolve

        # Track inputs to the submodule and standardize the first input name to "hidden_states" for decoder layers
        first_input_var = None
        for name, var in inputs.items():
            if first_input_var is None:
                first_input_var = var
                
        if first_input_var is not None:
            orig_name = self.safe_name(first_input_var.name)
            
            if func_name.startswith("layer_"):
                # A submodule traced standalone with its real parameter name already literally
                # "hidden_states" (e.g. the modular-export blueprint, EXPORT-IMPROVEMENT-BACKLOG.md
                # item 2) would otherwise alias it to itself here -- `resolve()` walks `aliases` in a
                # `while name in aliases` loop, so a self-referential entry spins forever.
                if orig_name != "hidden_states":
                    aliases[orig_name] = "hidden_states"
                var_info = self.get_var_info(first_input_var)
                var_info["name"] = "hidden_states"
                topo_inputs.append(var_info)
            else:
                topo_inputs.append(self.get_var_info(first_input_var))
            
            for name, var in inputs.items():
                if var != first_input_var:
                    topo_inputs.append(self.get_var_info(var))
        else:
            for name, var in inputs.items():
                topo_inputs.append(self.get_var_info(var))

        for op in operations:
            op_type = op.op_type

            # The declarative rewrite table (topology_ops.py) owns every MIL op whose ggml lowering
            # is more than "one OP_MAP entry, inputs forwarded verbatim": lookup is by (op type,
            # guard predicate), so which condition selects which composition is stated in the rule
            # registration rather than buried in a branch. Everything it doesn't claim falls through
            # to the generic OP_MAP path below.
            rule = lookup_topology_rule(self, op)
            if rule is not None:
                rule(self, op, ctx)
                continue

            if op_type == "log":
                # The engine's LOG has no epsilon. MIL's default, 1e-45, is below anything f32 can add to;
                # anything bigger changes the answer, and forwarding only `x` would do so silently.
                epsilon = static_value(op.inputs.get("epsilon"))
                if epsilon is not None and float(epsilon) > 1e-30:
                    raise NotImplementedError(
                        f"log op '{op.name}' has epsilon={float(epsilon)}, which the engine's LOG cannot "
                        f"express. Add it to the operand in the program instead (torch_patches.py item 6).")

            mapped_op = self.OP_MAP.get(op_type)
            if mapped_op is None:
                raise NotImplementedError(f"MIL op '{op_type}' is missing a ggml mapping.")

            inputs = []
            if mapped_op == "GET_ROWS":
                # GET_ROWS in Loom C++ strictly expects 2 inputs: [weights, indices]
                # Any 3rd input (like axis) must be pruned.
                x_val_obj = op.inputs.get("x") or op.inputs.get("params")
                indices_val_obj = op.inputs.get("indices")
                if x_val_obj and indices_val_obj:
                    # `ggml_get_rows` is a lookup per ROW of the index: for a 2-D table every index
                    # axis but the innermost must be 1, or it asserts `a->ne[2] == b->ne[1]` and aborts
                    # the process at the first call (SpeechT5's `pe_k([n, n])`, Retro-066). The engine's
                    # GET_ROWS now flattens such an index itself, but engines up to 1.0.0-rc11 do not, so
                    # a file relying on it is a file those wheels cannot run. Warned, not refused: Dia's
                    # multi-channel embedding has this shape and runs on every engine at T = 1.
                    x_shape = getattr(x_val_obj, "shape", None)
                    idx_shape = getattr(indices_val_obj, "shape", None)
                    if (x_shape is not None and idx_shape is not None and len(x_shape) == 2
                            and any(d != 1 for d in idx_shape[:-1])):
                        import warnings
                        warnings.warn(
                            f"gather '{op.name}': a {len(idx_shape)}-D index {tuple(idx_shape)} into a "
                            f"2-D table. Engines up to loom 1.0.0-rc11 abort on it unless every index "
                            f"axis but the innermost is 1 when it runs; later ones flatten it. To run on "
                            f"the released wheels, flatten the index in the wrapper, gather, and reshape "
                            f"the rows back.", stacklevel=2)
                    indices_name = resolve(self.safe_name(indices_val_obj.name))
                    # An index Var traced through elementwise arithmetic (e.g. HF's `zeros_like(input_ids)`
                    # idiom, which coremltools decomposes to `input_ids - input_ids` rather than a plain
                    # fill) is NOT guaranteed to still be int-typed at the ggml level even though it's int
                    # at the MIL level: this project's generic elementwise primitives (op_add/op_sub/...)
                    # unconditionally `promote_i32_to_f32` BOTH operands before computing (see
                    # primitives_basic.cpp), so an all-int32 SUB still produces an F32 result -- fed
                    # straight into ggml_get_rows, which hard-asserts its index operand is GGML_TYPE_I32.
                    # First hit by Kokoro's CustomAlbert (`token_type_ids = zeros_like(input_ids)`,
                    # decomposed by coremltools to `input_ids - input_ids` rather than a plain fill) --
                    # not Albert-specific, so this checks the PRODUCER's op_type, not the (unreliable --
                    # MIL itself correctly types a `sub` of two int32 vars as int32; only THIS project's
                    # own runtime compute silently loses that) declared MIL dtype. A block INPUT or a
                    # `const`/weight producer is genuinely already int (GraphBuilder/GGUF both preserve
                    # declared int dtypes outside of arithmetic), so only the known-promoting elementwise
                    # op family needs the cast.
                    producer_op_type = indices_val_obj.op.op_type if getattr(indices_val_obj, "op", None) is not None else None
                    if producer_op_type in ("add", "sub", "mul", "div", "real_div", "floor_div", "pow"):
                        cast_name = f"{self.safe_name(op.outputs[0].name)}_indices_i32"
                        nodes.append({
                            "op": "CAST",
                            "inputs": [indices_name],
                            "outputs": [cast_name],
                            "attrs": {"dtype": "i32"},
                        })
                        indices_name = cast_name
                    inputs = [resolve(self.safe_name(x_val_obj.name)), indices_name]
            elif mapped_op == "MUL_MAT":
                # MUL_MAT strictly expects exactly 2 inputs: [x, y]
                # Any other trailing transpose variables must be pruned.
                x_val_obj = op.inputs.get("x")
                y_val_obj = op.inputs.get("y")
                if x_val_obj and y_val_obj:
                    inputs = [resolve(self.safe_name(x_val_obj.name)), resolve(self.safe_name(y_val_obj.name))]
            elif mapped_op in ("PERMUTE", "SOFTMAX", "CLAMP", "RSQRT", "RESHAPE", "VIEW", "LOG", "SQRT"):
                # Unary reduction/metadata operations in Loom C++ strictly expect exactly 1 input tensor.
                # ("MEAN" used to be handled here too, via the generic `reduce_mean` -> MEAN OP_MAP entry
                # -- EXPORT-ROADMAP.md R2's `lower_reduce_mean` pass now rewrites every `reduce_mean` into
                # a `loom_mean`/`loom_scale`-based composition before this generic path ever runs, so
                # "MEAN" can no longer appear as `mapped_op` here; its own CONT-before-MEAN fix moved to
                # `topology_ops.py`'s `loom_mean` rule.)
                x_val_obj = op.inputs.get("x") or op.inputs.get("data") or op.inputs.get("input")
                if x_val_obj:
                    inputs = [resolve(self.safe_name(x_val_obj.name))]
            elif mapped_op in ("CONV_1D", "CONV_2D"):
                # Convolutions strictly expect exactly 2 inputs: [x, weight]
                # Strides, padding, dilation, groups are passed as JSON attributes.
                x_val_obj = op.inputs.get("x") or op.inputs.get("data") or op.inputs.get("input")
                weight_val_obj = op.inputs.get("weight")
                if x_val_obj and weight_val_obj:
                    inputs = [resolve(self.safe_name(x_val_obj.name)), resolve(self.safe_name(weight_val_obj.name))]
            elif op_type in ("add", "mul"):
                # Swap commutative inputs to ensure the larger/dynamic tensor is first,
                # preventing GGML broadcast repetition failures.
                #
                # Mutual (different-axis) broadcast -- ggml_mul/ggml_add only ever let ONE operand
                # broadcast INTO the other's ALREADY-correct shape, so a genuine "outer product" case
                # (each operand size-1 on a DIFFERENT axis than the other) isn't representable that way
                # at all -- no longer needs handling here: `passes.py`'s `insert_explicit_broadcasts`
                # pass (EXPORT-ROADMAP.md R2a) rewrites any such `add`/`mul` before this walk ever runs,
                # splicing in two explicit `loom_broadcast_to` ops so both operands already match the
                # output shape by the time this branch sees them.
                x_var_obj = op.inputs.get("x")
                y_var_obj = op.inputs.get("y")
                inp1 = resolve(self.safe_name(x_var_obj.name)) if x_var_obj is not None and hasattr(x_var_obj, "name") else None
                inp2 = resolve(self.safe_name(y_var_obj.name)) if y_var_obj is not None and hasattr(y_var_obj, "name") else None

                if inp1 and inp2:
                    if inp1 in self.weights and inp2 not in self.weights:
                        inputs = [inp2, inp1]
                    else:
                        inputs = [inp1, inp2]
                elif inp1:
                    inputs = [inp1]
                elif inp2:
                    inputs = [inp2]
            else:
                for k, v in op.inputs.items():
                    if isinstance(v, Var):
                        inputs.append(resolve(self.safe_name(v.name)))
                    elif isinstance(v, (list, tuple)):
                        for item in v:
                            if isinstance(item, Var):
                                inputs.append(resolve(self.safe_name(item.name)))

            outputs = [self.safe_name(v.name) for v in op.outputs]

            attrs = {}
            for k, v in op.inputs.items():
                if not isinstance(v, Var) and not isinstance(v, (list, tuple)):
                    if hasattr(v, "val"):
                        attrs[k] = v.val
                    else:
                        attrs[k] = v

            node = {
                "op": mapped_op,
                "inputs": inputs,
                "outputs": outputs
            }
            if attrs:
                # Filter out complex objects
                serializable_attrs = {}
                for ak, av in attrs.items():
                    if isinstance(av, (int, float, str, bool, list, dict)):
                        serializable_attrs[ak] = av
                if serializable_attrs:
                    node["attrs"] = serializable_attrs
            nodes.append(node)

        func_outputs = func.outputs if func else (ops_list[-1].outputs if ops_list else [])
        # A topology can declare more than one co-equal output symbol now (EXPORT-ROADMAP.md P2 --
        # BACKLOG.md's implementation sequence): every one of `func`'s own declared outputs, not just
        # the first, is a real topology output. Single-output functions (every model on the roadmap as
        # of P2) get a one-element list, so nothing downstream that only ever looked at "the" output
        # changes behavior.
        output_symbols = [resolve(self.safe_name(v.name)) for v in func_outputs] if func_outputs else ["output"]

        pruned_nodes = self._prune_dead_nodes(nodes, output_symbols)
        self.topology_vars[func_name] = {
            self.safe_name(out.name): out for op in operations for out in op.outputs
        }

        # A declared input with no node (post-pruning) that actually reads it is unreachable from this
        # topology's own output(s) -- GraphBuilder's ggml_gallocr_alloc_graph only allocates a backend
        # buffer for tensors reachable from a declared output, so an orphan input tensor is created
        # but never given a buffer. If the driver ever supplied a value for it anyway (e.g. a
        # modular-export blueprint's per-layer function still nominally "declaring" a
        # cache_position/position_ids input that its own real call never ends up depending on once
        # past_key_values is forced to None -- see modular_export.py's _CACHE_KWARG_NAMES comment),
        # setting data into that unallocated tensor is a ggml hard-crash ("tensor buffer not set"), not
        # a graceful error. Dropping it from the declared list here means check_subgraph_calls treats
        # the driver still supplying it as an undeclared-input validation error instead -- catching the
        # mismatch at export time rather than as a runtime crash.
        referenced = {name for node in pruned_nodes for name in node["inputs"]}
        topo_inputs = [inp for inp in topo_inputs if inp["name"] in referenced]

        pruned_nodes, output_symbols = self._materialize_view_outputs(pruned_nodes, output_symbols)
        pruned_nodes = self._pack_gathered_views(pruned_nodes)

        self._retype_fused_mask_input(topo_inputs, pruned_nodes, func_name)
        # After the retyping, never before: that check asserts the fused mask's only consumers are
        # cached ATTENTION nodes, and it has to see the original wiring to mean anything.
        self.mask_windows.update(self._route_windowed_masks(topo_inputs, pruned_nodes, func_name))

        # "output" (singular string) is both the original schema and what every single-output topology
        # still serializes -- byte-identical to pre-P2 output. "outputs" (plural array) is new, used only
        # when a function genuinely declares more than one output; see graph_topology.h's own comment on
        # the C++ side of this same distinction.
        topo = {"version": 1, "inputs": topo_inputs}
        if len(output_symbols) == 1:
            topo["output"] = output_symbols[0]
        else:
            topo["outputs"] = output_symbols
        topo["nodes"] = pruned_nodes
        return topo

    def _retype_fused_mask_input(self, topo_inputs, nodes, func_name):
        """A cached `ATTENTION` node's mask spans the whole cache, so its declared shape is
        `[n_kv, n_tokens]` -- not the `[n_tokens, n_tokens]` the trace produced (KV-CACHE.md 3.2).

        The trace cannot say this. HF computes scores of shape `[1, h, s, s]` with no cache, and a
        second independent `ct.RangeDim` for the mask's key axis fails coremltools' type inference at
        conversion time (KV-CACHE.md §2), so `attention_mask` shares one symbol with `tokens` and
        `cache_position` by design. The axis therefore arrives here, on the emitted topology, and the
        one thing that makes that sound is a property of the fused graph rather than an assumption:
        **after fusion the mask input's only consumers are cached ATTENTION nodes**, so no other node's
        shape derives from it. `fuse_loom_attention._mask_kv_slice_source` is what makes it true, by
        bypassing the trace-width `mask[..., :kv_len]` slice; this checks it.

        At `n_past = 0` the retyping changes nothing numerically -- `n_kv == n_tokens`, and
        `loom.causal_mask(n_tokens, 0)` already returns exactly that many values -- so a prefill is the
        same computation before and after. What it buys is a decode step, where the driver passes
        `n_past > 0` and the engine sizes this input to the real cache extent.

        Silent no-ops are the failure mode here, so both are raises: a topology with cached ATTENTION
        nodes whose masks are NOT declared inputs means the fusion left something between them (which is
        exactly the state this step exists to remove), and a mask input with any other consumer means
        retyping it would move a shape something else derives from.
        """
        cached = [
            node for node in nodes
            if node["op"] == "ATTENTION" and node.get("attrs", {}).get("kv_cache", True)
        ]
        if not cached:
            return
        declared = {inp["name"]: inp for inp in topo_inputs}
        # The ATTENTION rule emits [q, k, v, mask] -- see topology_ops._op_loom_fused_attention.
        mask_names = [node["inputs"][3] for node in cached if len(node["inputs"]) > 3]
        retypable = sorted({name for name in mask_names if name in declared})
        if not retypable:
            raise ValueError(
                f"topology '{func_name}': {len(cached)} cached ATTENTION node(s), but none of their "
                f"masks ({sorted(set(mask_names))}) is a declared input of this topology, so the "
                f"'n_kv' axis has nowhere to be declared. The mask must reach the fused node directly "
                f"-- fuse_loom_attention bypasses the traced mask[..., :kv_len] slice for exactly this "
                f"reason (see _mask_kv_slice_source); something between them survived."
            )
        for name in retypable:
            others = sorted({
                node["op"] for node in nodes
                if name in node["inputs"] and not (
                    node["op"] == "ATTENTION" and len(node["inputs"]) > 3 and node["inputs"][3] == name
                )
            })
            if others:
                raise ValueError(
                    f"topology '{func_name}': cannot declare input '{name}' as "
                    f"['n_kv', '{self.root_axis}'] because it is also read by {others}. Retyping is "
                    f"only sound while a fused mask's ONLY consumers are cached ATTENTION nodes -- any "
                    f"other node's shape would be derived from an axis the trace never had."
                )
            # The two fastest axes are the key and the query, and only the KEY one moves. Everything
            # above them is CARRIED, which is not what this did before: it wrote the whole shape as
            # `[n_kv, root_axis]`, the same thing for the 2-D masks every family had and a silent
            # truncation of one that carries a HEAD axis. T5's does -- its relative attention bias and
            # its causal mask are one additive `[n_kv, n_tokens, n_head]` tensor, because that is how
            # HF sums them and `ggml_soft_max_ext` takes a mask whose `ne[2]` divides the scores' own
            # head count -- so the old spelling would have declared a 3-D input as 2-D and allocated it
            # one head deep.
            shape = list(declared[name]["shape"])
            if len(shape) < 2 or shape[0] != self.root_axis or shape[1] != self.root_axis:
                # Both leading axes carry the traced root symbol by construction: a mask's key and
                # query axes are the same `ct.RangeDim` INSTANCE, because two independent ones fail
                # coremltools' type inference over one attention block (KV-CACHE.md §2). Anything else
                # is a mask this retyping does not understand, and widening the key axis of a shape
                # whose key axis is somewhere else would be silent.
                raise ValueError(
                    f"topology '{func_name}': fused mask input '{name}' has shape {shape}, whose two "
                    f"fastest axes are not both the root axis {self.root_axis!r}. The 'n_kv' retyping "
                    f"widens the KEY axis of a [key, query, ...] mask; this is not one."
                )
            # Trailing unit axes are dropped rather than carried, which is what the whole-shape
            # spelling produced and what keeps every existing fused topology byte-identical: an
            # ne-order shape's trailing 1s are implicit (ggml tensors are 4-D whatever a spec lists),
            # so `[n_kv, n_tokens, 1, 1]` and `[n_kv, n_tokens]` declare the same tensor.
            tail = shape[2:]
            while tail and tail[-1] == "1":
                tail.pop()
            declared[name]["shape"] = [axes.N_KV.name, self.root_axis] + tail

    def _route_windowed_masks(self, topo_inputs, nodes, func_name) -> dict:
        """Give each sliding-window attention block its own mask input, and say which window it wants.

        Interleaved local/global models (Gemma 3) need two different masks over the same keys: the full
        blocks attend to `[0, p]`, the sliding ones to `(p - window, p]`. The trace cannot express that
        -- it hands every block the one `attention_mask` input this family passes in (see
        `LMCausalModelExportConfig._attention_windows`) -- so the second mask is SYNTHESIZED here, as a
        declared topology input with no MIL var behind it, and the driver fills both in with
        `loom.causal_mask(n_tokens, n_past, window)`.

        Putting the window in the MASK rather than on the `ATTENTION` node is what keeps the engine out
        of it: `ggml_soft_max_ext` already takes an arbitrary `[n_kv, n_tokens]` mask, so a banded one
        needs no new primitive, no new attr and no runtime branch. The cost is one extra host-built
        array per distinct window per step, which is the same order as the mask already being built.

        One input per DISTINCT window, not per block: Gemma 3's 15 sliding blocks all want 512, so they
        share one. Returns `{input_name: window}` for the driver.
        """
        windows = self.kwargs.get("attention_windows")
        if not windows:
            return {}
        cached = [
            node for node in nodes
            if node["op"] == "ATTENTION" and node.get("attrs", {}).get("kv_cache", True)
            and len(node["inputs"]) > 3
        ]
        if not cached:
            return {}
        if len(cached) != len(windows):
            # The list is indexed by the `layer` attr, which `fuse_loom_attention` assigns in
            # attention-block occurrence order. Those agree for a uniform decoder and would not for a
            # hybrid whose conv blocks also count in `layer_types` -- better to refuse than to band the
            # wrong blocks.
            raise ValueError(
                f"topology '{func_name}': the checkpoint declares {len(windows)} layer window(s) but "
                f"the fusion produced {len(cached)} cached ATTENTION block(s). `attention_windows` is "
                "indexed by the block's own `layer` attr (occurrence order), so the two must agree."
            )

        declared = {inp["name"]: inp for inp in topo_inputs}
        routed = {}
        for node in cached:
            window = int(windows[int(node["attrs"]["layer"])])
            if window <= 0:
                continue
            base = node["inputs"][3]
            if base not in declared:
                raise ValueError(
                    f"topology '{func_name}': block {node['attrs']['layer']} wants a {window}-token "
                    f"window but its mask '{base}' is not a declared input, so there is nothing to "
                    "give it a windowed sibling of. Fusion must leave the mask reaching the node "
                    "directly (see _retype_fused_mask_input)."
                )
            name = f"{base}_sw{window}"
            if name not in declared:
                declared[name] = {"name": name, "dtype": declared[base]["dtype"],
                                   "shape": [axes.N_KV.name, self.root_axis]}
                topo_inputs.append(declared[name])
                routed[name] = window
            node["inputs"][3] = name
        return routed

    # Ops whose ggml result is a live VIEW of their input rather than a fresh contiguous buffer.
    # `ggml_backend_tensor_get` -- how every declared output is read back, by the Lua bridge and by
    # every reference test -- does a raw contiguous byte copy, so reading one of these back returns the
    # data in PRE-op order and silently ignores what the op did.
    _VIEW_PRODUCING_OPS = ("PERMUTE", "TRANSPOSE")

    def _materialize_view_outputs(self, nodes: list, output_symbols):
        """Appends a `CONT` after any declared output produced by a view op, so a topology's output is
        always a real contiguous buffer.

        **This is a general correctness fix, not a convenience.** A traced module whose last operation
        is a transpose emits a bare `PERMUTE` as the topology's declared output; `torch`'s own
        `.contiguous()` cannot prevent it, because MIL has no notion of contiguity and drops the call
        entirely. The result builds, runs, and returns the *untransposed* data.

        The hazard was already known and, until now, only ever avoided: `matcha_export.py`'s module
        docstring and `vits_export.TextWrapper` both record deliberately NOT returning a transposed
        output for exactly this reason, and every hand-built converter that needs one writes
        `PERMUTE + CONT` by hand (`topology_ops.py` does the same internally in several places). What
        forced the fix rather than another workaround is a topology whose consumer *requires* the
        transposed layout: StyleTTS2's `bert_encoder`, whose driver reads `d_en_flat[c*T + t]`. Avoiding
        the transpose there is not an option, so the exporter has to emit the copy the bespoke converter
        always did.

        Caught by `test_e2e_kokoro_mil_topology_equivalence` as mean_abs_diff=0.717 against a reference
        whose values only reach 2.23 -- which is what a transpose looks like when nothing crashes.
        """
        by_output = {}
        for node in nodes:
            for name in node.get("outputs", []):
                by_output[name] = node
        out_nodes = list(nodes)
        new_symbols = []
        for symbol in output_symbols:
            producer = by_output.get(symbol)
            if producer is None or producer["op"] not in self._VIEW_PRODUCING_OPS:
                new_symbols.append(symbol)
                continue
            cont_name = f"{symbol}_cont"
            out_nodes.append({"op": "CONT", "inputs": [symbol], "outputs": [cont_name]})
            new_symbols.append(cont_name)
        return out_nodes, new_symbols

    def _pack_gathered_views(self, nodes: list) -> list:
        """Inserts a `CONT` between a view op and a `GET_ROWS` that gathers rows out of it.

        ggml's `get_rows` copies each row as `ne0` CONTIGUOUS elements from the row's start and never
        reads the table's element stride, so a gather out of a transposed view returns the right number
        of values from the wrong places -- silently. Every gather before sanoTTS read a weight table,
        which is always packed; sanoTTS's frame expansion gathers token states out of a conv stack's
        `[channels, tokens]` output, which the trace hands over as a PERMUTE of it, and its audio came
        out at correlation 0.002 with nothing raised. Same class of fix as
        `_materialize_view_outputs`, one consumer over -- and done here rather than only in the engine so
        a file is right on every engine that can load it.
        """
        by_output = {}
        for node in nodes:
            for name in node.get("outputs", []):
                by_output[name] = node
        out_nodes = []
        for node in nodes:
            if node["op"] == "GET_ROWS":
                table = node["inputs"][0]
                producer = by_output.get(table)
                if producer is not None and producer["op"] in self._VIEW_PRODUCING_OPS:
                    cont_name = f"{table}_rows"
                    out_nodes.append({"op": "CONT", "inputs": [table], "outputs": [cont_name]})
                    node = dict(node, inputs=[cont_name] + list(node["inputs"][1:]))
            out_nodes.append(node)
        return out_nodes

    def _prune_dead_nodes(self, nodes: list, output_symbols) -> list:
        """
        Removes topology nodes whose output is never consumed, directly or transitively, by any of the
        topology's own declared outputs (`output_symbols`: an iterable of symbol names -- a plain string
        is also accepted for older direct callers and treated as a single-element set). GraphBuilder
        builds and COMPUTES every node unconditionally regardless of whether anything uses its result --
        so an orphaned subgraph isn't just wasted compute, it can still crash (confirmed empirically on
        an orphaned chain that segfaulted during ggml_backend_graph_compute despite having zero real
        consumers, because nothing ever validates an unused node's own shapes/values are sane). Keeps
        only nodes reachable backward from any declared output.

        The GQA repeat_kv() fusion's own orphaned dependency chain (the original tile's now-unused
        "reps"-computation subgraph -- gather/concat/equal/select/div) no longer needs this: that fusion
        now runs as a real MIL->MIL pass (passes.py) with `common::dead_code_elimination` run right after
        it, so the orphan never survives into this walk at all (EXPORT-IMPROVEMENT-BACKLOG.md item 3).
        Kept as a general safety net for any topology-generation path that can still leave dead nodes
        behind (a pre-partitioned modular slice, an advanced/bespoke hand-built Program) rather than
        relying on every future caller to prove it never will.
        """
        needed = {output_symbols} if isinstance(output_symbols, str) else set(output_symbols)
        live = []
        for node in reversed(nodes):
            if any(o in needed for o in node["outputs"]):
                live.append(node)
                needed.update(node["inputs"])
        live.reverse()
        return live

    def _fused_ops(self, op_type: str):
        """Every op of `op_type` in this exporter's own traced program."""
        for func in getattr(self.program, "functions", {}).values():
            for op in func.operations:
                if op.op_type == op_type:
                    yield op

    def fused_geometry(self) -> dict:
        """`{kind: [(op name, geometry tuple), ...]}` for every fused node in this exporter's program --
        the handful of integers `_kv_cache_geometry` and `_conv_state_geometry` need, extracted so the
        program itself can be dropped.

        **This exists so a multi-phase export can let each phase go.** A phase's converted MIL program
        is its entire parameter set, shared with the torch module it was traced from, and the ONLY
        thing later phases still wanted from it was these tuples. `MultiPhase` therefore calls this as
        each phase converts and accumulates the result into the output exporter's `phase_geometry`,
        which the two geometry methods read exactly as they read a program's own. Without it, a
        multi-phase export with a KV-cached phase writes no cache geometry at all and the artifact is
        unloadable -- which is exactly what the first Whisper export did (BACKLOG.md P4.1).

        The op NAME travels with each tuple because the two consumers raise naming the block that
        disagreed, and a bare tuple could not say which one.
        """
        return {
            # MIL k/v are [batch, n_head_kv, seq, head_dim].
            # Cached blocks only: a windowed one (P4.41) or a dense one (ADR-131) is a single pass with
            # nothing to store.
            "attention": [
                (op.name, (int(list(op.inputs["k"].shape)[1]), int(list(op.inputs["k"].shape)[3]),
                           int(list(op.inputs["v"].shape)[3])))
                for op in self._fused_ops("loom_fused_attention")
                if (op.inputs.get("window") is None or not int(op.inputs["window"].val))
                and (op.inputs.get("kv_cache") is None or bool(op.inputs["kv_cache"].val))
            ],
            # MIL x is [batch, channels, seq]; weight is [channels, 1, kernel].
            "short_conv": [
                (op.name, (int(op.inputs["weight"].shape[-1]) - 1, int(op.inputs["x"].shape[1])))
                for op in self._fused_ops("loom_short_conv")
            ],
        }

    def _fused_blocks(self, kind: str):
        """This export's fused nodes of `kind`, whether it has its own program or was handed the
        geometry by the phases that did."""
        if self.program is not None:
            return self.fused_geometry()[kind]
        return self.phase_geometry.get(kind, [])

    def _kv_cache_geometry(self) -> dict:
        """The five facts `loom::make_kv_cache` needs, read off the fused ATTENTION nodes themselves --
        or `{}` when this export produced none (KV-CACHE.md 2.2b).

        Fusing changes a topology's RUNTIME REQUIREMENTS, not just its shape: an ATTENTION node with
        `kv_cache=true` makes `op_attention` throw unless the host registered a KvCache, and until this
        method existed the exporter wrote exactly one hparam (`loom.architecture`), so a fused model was
        unloadable. Stage 1 gave the bespoke converters this; the MIL exporter needs it too.

        Read from the graph rather than from the config, for the same reason `uses_kv_cache()` is
        derived: the number of cache slots must equal the number of ATTENTION blocks, and only the graph
        knows how many the fusion actually produced. That is NOT the model's layer count in general --
        LFM2 interleaves conv layers, so its attention-block count is smaller, and `fuse_loom_attention`
        assigns its `layer` indices densely to match (see that pass on why occurrence order is the
        correct addressing).
        """
        n_head_kv = head_dim_k = head_dim_v = None
        n_blocks = 0
        for op_name, geom in self._fused_blocks("attention"):
            n_blocks += 1
            if n_head_kv is None:
                n_head_kv, head_dim_k, head_dim_v = geom
            elif geom != (n_head_kv, head_dim_k, head_dim_v):
                # One cache is allocated for the whole model with one width per layer, so a model
                # whose blocks disagree cannot be served by it. Better to say so than to write the
                # first block's geometry and corrupt the rest.
                # The DISTRIBUTION, not just the first disagreement. A multi-phase export with two
                # cached phases splits cleanly by phase when one phase's `repeat_kv` fused and the
                # other's did not -- "28 blocks at (16,128,128), 5 at (8,128,128)" says that at a
                # glance, where naming one op and one earlier geometry reads like a stray layer.
                from collections import Counter
                census = Counter(g for _, g in self._fused_blocks("attention"))
                raise NotImplementedError(
                    f"loom_fused_attention op '{op_name}' has K/V geometry {geom}, but an earlier "
                    f"block declared {(n_head_kv, head_dim_k, head_dim_v)}. A KvCache is allocated "
                    "with ONE per-layer width, so per-block variation is unsupported. Across this "
                    f"export: {dict(census)} (geometry -> block count)."
                )
        if not n_blocks:
            return {}

        kv_cache_size = self.kwargs.get("kv_cache_size")
        if not kv_cache_size:
            raise ValueError(
                "this export fused attention into ATTENTION nodes, which need a KV cache at run time, "
                "but no `kv_cache_size` was passed to the backend -- so the GGUF would declare a cache "
                "it never sizes and make_kv_cache would reject it. Pass the capacity in tokens (the "
                "causal-LM family passes its own `max_seq_len`)."
            )
        geometry = {
            "n_layer": n_blocks,
            "n_head_kv": n_head_kv,
            "n_embd_head_k": head_dim_k,
            "n_embd_head_v": head_dim_v,
            "kv_cache_size": int(kv_cache_size),
        }
        # A RING cache (loom.cpp ADR-066): `kv_cache_size` cells reused modulo, which is a sliding
        # window of exactly that many keys when every layer attends to the last `kv_cache_size`
        # positions. Only written when set, so every other file is byte-identical.
        if self.kwargs.get("kv_cache_ring"):
            geometry["kv_cache_ring"] = True
        return geometry

    def _conv_state_geometry(self) -> dict:
        """The three facts `loom::make_conv_state_cache` needs, read off the fused SHORT_CONV nodes
        themselves -- or `{}` when this export produced none (BACKLOG.md P4.0.10).

        Exactly the arrangement `_kv_cache_geometry` uses, and for the same reason: a SHORT_CONV node
        with `conv_state=true` makes `op_short_conv` throw unless the host registered a store, so fusing
        changes the topology's runtime requirements and the file has to say so. Read from the graph
        rather than from the config because the slot count must equal the number of conv blocks the
        fusion actually produced -- for LFM2-350M that is 10, against a declared `num_hidden_layers` of
        16, and `fuse_loom_short_conv` numbers its slots densely to match.

        Unlike the KV cache there is no capacity to pass in: a conv slot holds `kernel - 1` columns and
        nothing else, so its size is a property of the weights and never of the context length.
        """
        n_state = n_embd_conv = None
        n_blocks = 0
        for op_name, geom in self._fused_blocks("short_conv"):
            n_blocks += 1
            if n_state is None:
                n_state, n_embd_conv = geom
            elif geom != (n_state, n_embd_conv):
                # One store is allocated for the whole model with one slot shape, so blocks that
                # disagree cannot be served by it -- say so rather than write the first block's
                # geometry and corrupt the rest.
                raise NotImplementedError(
                    f"loom_short_conv op '{op_name}' has geometry {geom} (kernel-1, channels), but "
                    f"an earlier block declared {(n_state, n_embd_conv)}. A ConvStateCache is "
                    "allocated with ONE slot shape, so per-block variation is unsupported."
                )
        if not n_blocks:
            return {}
        return {
            "n_conv_layer": n_blocks,
            "n_conv_state": n_state,
            "n_embd_conv": n_embd_conv,
        }

    #: Ops whose FIRST input is a weight the engine can read in a packed (quantized or F16) form.
    #:
    #: MUL_MAT is the direct case -- `a` is the weight by loom's convention (op_mul_mat is a bare
    #: ggml_mul_mat(a, b) wrap). The convolutions are the indirect one, and they were excluded until the
    #: engine could take them: each lowers to im2col + mul_mat, and the kernel used to sit in the second
    #: operand, which ggml asserts is F32. `primitives_conv.cpp` now places a non-F32 kernel in the
    #: first operand instead, so a conv kernel is eligible on exactly the same terms as a matmul weight.
    #:
    #: CONV_TRANSPOSE_1D/2D are deliberately absent. They are native ggml ops rather than a composition
    #: -- ggml_conv_transpose_1d dispatches on the kernel's own dtype and implements F16/F32 only, with
    #: no mul_mat to reorder -- so declaring them here would produce a file ggml cannot compute.
    #: Measured, that leaves 2.7-12.1 MB unquantized per TTS model, against the 59-245 MB the plain
    #: convolutions account for.
    PACKED_WEIGHT_FIRST_OPS = ("MUL_MAT", "CONV_1D", "CONV_2D", "CONV_1D_DW", "CONV_2D_DW", "SHORT_CONV")

    #: Convolutions whose kernel can be FOLDED to a 2-D `[IC*K, OC]` so its quantization blocks align.
    #: The dense forms only -- see `_fold_conv_kernels_for_quantization` for why the depthwise ones and
    #: SHORT_CONV are not here, which is a different reason from CONV_TRANSPOSE's above.
    FOLDABLE_CONV_OPS = ("CONV_1D", "CONV_2D")

    def _fold_conv_kernels_for_quantization(self, block_size: int) -> int:
        """Rewrite every eligible conv kernel to `[IC*K, OC]` (ggml order) and hand the geometry back to
        the node that lost it. Returns how many kernels were folded. Mutates `self.weights` and the
        topology nodes, so it must run BEFORE either is serialized.

        WHY IT EXISTS (P4.13). Two independent gates decide whether a weight is quantized, and clearing
        the first bought nothing. `PACKED_WEIGHT_FIRST_OPS` fixed the OP gate: a conv kernel now sits in
        mul_mat's first operand, which is the only one ggml can read packed. The SHAPE gate then
        declined every single one of them, because ggml lays quantization blocks along ne[0] and a conv
        kernel's ne[0] is the KERNEL WIDTH -- 1, 3, 5, 7 -- which no block size divides. Measured on
        vits-piper-en-gb-miro: 132 conv nodes, 117 distinct kernels, **0 of them** block-alignable as
        stored, and a Q8_0 export byte-identical to its F32 one.

        The fold is the other half. `[K, IC, OC]` becomes `[IC*K, OC]` (and `[KW, KH, IC, OC]` becomes
        `[IC*KH*KW, OC]`), which puts `IC*K` on ne[0] -- and IC is a channel count, so it is a multiple
        of 32 essentially always. On the same VITS: **114 of 117**, which is 99.99% of the conv bytes
        (the three stragglers are 1x1x192 pre-nets holding 768 bytes each). The file goes 81.5 MB ->
        37.8 MB at Q8_0 and -> 30.4 MB at Q4_0, from 0 % coverage to 73 %.

        WHY THE BYTES DO NOT MOVE. A C-order `(OC, IC, K)` array reshaped to `(OC, IC*K)` is the same
        buffer read differently, and `ggml_reshape_2d(kernel, ne0*ne1, ne2)` -- what `op_conv_1d` did to
        the kernel anyway, on every call, before handing it to the mul_mat -- is the identical
        reinterpretation on the engine's side. The fold moves that reshape from run time to export time;
        it does not permute anything, which is what makes it safe to do to a tensor and not just to a
        view of one.

        WHAT IT COSTS, AND WHAT PAYS IT BACK. The op loses the shape it recovered K and IC from, so the
        node carries them instead: `kernel_k`/`kernel_ic` for CONV_1D, `kernel_kw`/`kernel_kh`/
        `kernel_ic` for CONV_2D. OC survives as ne[1]. `folded_kernel_geometry` in
        `src/ops/primitives_conv.cpp` reads them, and their PRESENCE is the signal -- not the tensor's
        rank, which cannot distinguish a folded `[IC*K, OC]` from a declared `[K, IC]`.

        FOUR THINGS IT DELIBERATELY DOES NOT FOLD.

        * **Anything, unless the export is block-quantizing.** `block_size <= 1` (no `--quantize`, or
          F16/BF16, whose block size is 1) returns immediately. An F32 or F16 file therefore keeps the
          declared 3-D/4-D kernel and runs precisely the graph it ran before, bit for bit -- including
          `ggml_conv_2d_direct`, the direct-conv lowering, which needs the spatial shape and is worth
          4.7x on long-activation convolutions. A quantized kernel could never use that path anyway
          (it takes an F32/F16 kernel), so the fold gives up nothing that was reachable.
        * **A kernel that does not come out aligned.** Folding it would cost the geometry and gain
          nothing; it stays 3-D and stays F32, and the export's warning still counts it.
        * **The depthwise forms and SHORT_CONV.** Their mul_mat is BATCHED per channel over ne[2] rather
          than being a single matrix product, so flattening ne[0..1] would turn a per-channel pairing
          into a cross product -- a wrong answer, not a slower one. And it would not help: a depthwise
          kernel is `[K, 1, C]`, so the fold puts K alone on ne[0] and K is 3.
        * **A kernel any other node reads.** A weight that is also a MUL_MAT's operand, or any node's
          second input, must keep the shape that consumer expects. The fold is skipped rather than
          reconciled -- there is no shape that satisfies both.
        """
        if block_size <= 1:
            return 0

        # Every (op, input position) each weight name is read at, across every topology. The fold is
        # legal only for a name whose ENTIRE use is "first input of a foldable convolution", so the
        # question has to be asked of all topologies at once and not per node.
        usage = {}
        conv_nodes = []
        for topo in self.topologies.values():
            for node in topo.get("nodes", []):
                for position, input_name in enumerate(node.get("inputs") or []):
                    usage.setdefault(input_name, set()).add((node.get("op"), position))
                if node.get("op") in self.FOLDABLE_CONV_OPS and node.get("inputs"):
                    conv_nodes.append(node)

        folded = {}
        for node in conv_nodes:
            op = node["op"]
            name = node["inputs"][0]
            rank = 4 if op == "CONV_2D" else 3
            already = folded.get(name)
            if already is None:
                array = self.weights.get(name)
                if array is None or not np.issubdtype(array.dtype, np.floating):
                    continue
                if array.ndim != rank:
                    continue
                if usage[name] != {(op, 0)}:
                    continue
                if name in self.keep_float or name in self.float_weights:
                    continue
                spatial = tuple(int(d) for d in array.shape[1:])   # (IC, K) or (IC, KH, KW)
                fastest = int(np.prod(spatial))
                if fastest % block_size:
                    continue
                self.weights[name] = array.reshape(int(array.shape[0]), fastest)
                folded[name] = (op, spatial)
            elif already[0] != op:
                # Unreachable through the `usage` gate above, which already requires a single op --
                # kept because the failure it would produce (an im2col sized by the wrong geometry) is
                # silent, and this is the one place that fact is knowable.
                raise ValueError(
                    f"conv kernel {name!r} is folded for {already[0]} and also read by {op}"
                )
            spatial = folded[name][1]
            attrs = node.setdefault("attrs", {})
            attrs["kernel_ic"] = spatial[0]
            if op == "CONV_2D":
                attrs["kernel_kh"], attrs["kernel_kw"] = spatial[1], spatial[2]
            else:
                attrs["kernel_k"] = spatial[1]
        return len(folded)

    def _int8_readable_weight_names(self) -> set:
        """The weights an int8 kernel can read per channel (ADR-079 P4.33): every eligible node that takes
        the name as its first input is a MUL_MAT or a pointwise CONV_1D (a 1x1 kernel, no padding, one
        group; read after the fold, which records `kernel_k`). Those are the only ones `Q8_0_PC` writes per
        channel. A k > 1 kernel is computed by ggml's own convolution, which gains nothing from a row-uniform
        scale and loses accuracy to it: on Moonshine tiny, its two stem convolutions per channel cost 6 of
        the 9 extra word errors on the 73 LibriSpeech clips, and as block Q8_0 they cost none."""
        readers = {}
        for topo in self.topologies.values():
            for node in topo.get("nodes", []):
                if node.get("op") in self.PACKED_WEIGHT_FIRST_OPS and node.get("inputs"):
                    readers.setdefault(node["inputs"][0], []).append(node)

        def int8_reads(node) -> bool:
            if node["op"] == "MUL_MAT":
                return True
            a = node.get("attrs", {})
            return (node["op"] == "CONV_1D" and a.get("kernel_k") == 1 and a.get("p0", 0) == 0
                    and a.get("groups", 1) == 1)

        return {name for name, nodes in readers.items() if all(int8_reads(n) for n in nodes)}

    def _collect_mul_mat_weight_names(self) -> set:
        """Every eligible node's *first* input, across all topologies -- see `PACKED_WEIGHT_FIRST_OPS`
        for which ops those are and why convolution transposes are not among them.

        Mirrors tools/quantize/quantize_gguf_q8_0.py's topology-driven tensor selection (proven
        end-to-end against a real quantized model, see BACKLOG.md's "quantized weight support"
        milestone) rather than tensor-name pattern matching -- this exporter never emits "repeat_for"
        blocks (unlike that script's GGUF-KV-driven input), so no expansion pass is needed."""
        ops = self.PACKED_WEIGHT_FIRST_OPS + (("GET_ROWS",) if self.quantize_gathered else ())
        names = set()
        for topo in self.topologies.values():
            for node in topo.get("nodes", []):
                if node.get("op") in ops and node.get("inputs"):
                    names.add(node["inputs"][0])
        return names

    def _prune_dead_weights(self) -> None:
        """
        Drops any `self.weights` entry never referenced as an input by any surviving topology node.
        `generate_graph_topology`'s "const" handling unconditionally serializes EVERY MIL const op
        (below the >100-element inline threshold) as a GGUF weight tensor -- including incidental
        attribute-only constants (e.g. a "matmul" op's own `transpose_x`/`transpose_y` boolean flags,
        already consumed directly via `.val` in Python by the dedicated "matmul" composition and never
        emitted as a node input reference) that are not real model weights at all and have no consumer
        anywhere in the topology. Confirmed one such orphan (`_80_transpose_x_0`, GGUF-declared with an
        empty `shape=[]`, i.e. a genuine zero-rank scalar tensor) sitting immediately before a real,
        actually-used weight (`const_2_to_fp16`, LFM2's RoPE inverse-frequency table) in tensor-declaration
        order -- and a real, reproducible crash computing a MUL_MAT against that exact real weight,
        consistent with a degenerate zero-byte allocation for the dead scalar corrupting the next
        tensor's backing memory. Pruning these (same principle as `_prune_dead_nodes`) is correct
        regardless of whether it's this crash's full root cause: a weight nothing reads should never be
        written to the GGUF at all.
        """
        referenced = set()
        for topo in self.topologies.values():
            for node in topo.get("nodes", []):
                referenced.update(node.get("inputs", []))
        dead = [name for name in self.weights if name not in referenced]
        for name in dead:
            del self.weights[name]

    def _write_chat_template(self, w, tokenizer_dir: str):
        """The checkpoint's chat template as assembleable role tags (P4.23, ADR-018), or nothing.

        Nothing is a real outcome and not a failure: a base model has no template, and a template whose
        renders do not decompose is one the engine must not pretend to reproduce. Either way the model
        exports with no chat door rather than a wrong one, and the reason is printed.
        """
        from transformers import AutoTokenizer

        from .chat_template_export import (derive_chat_template, strip_duplicate_bos,
                                            verify_chat_template, write_chat_template)

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        parts = derive_chat_template(tokenizer)
        if not parts:
            print(f"  no chat template: {parts.unsupported or 'the checkpoint declares none'}")
            return
        # BEFORE verification, because the doubled BOS it removes is invisible in the rendered text and
        # only the id comparison catches it -- see strip_duplicate_bos.
        strip_duplicate_bos(parts, tokenizer_dir)
        problems = verify_chat_template(tokenizer, parts)
        if problems:
            raise ValueError(
                "the chat template decomposed but does not reproduce apply_chat_template:\n  "
                + "\n  ".join(problems)
                + "\nThis is a bug in chat_template_export.py's differencing, not in the checkpoint -- "
                  "a template that cannot be decomposed at all is rejected by derive_chat_template and "
                  "never reaches here."
            )
        for role, why in parts.unsupported.items():
            print(f"  chat template: no '{role}' role -- {why}")
        print(f"  chat template: roles {parts.roles}")
        write_chat_template(w, parts)

    def _write_tokenizer(self, w, tokenizer_dir: str):
        """Dispatches to the right vocab writer for `tokenizer_dir`'s real HF tokenizer family, auto-
        detecting both the family ("bpe"/"wordpiece"/"sentencepiece_proto") and, for "bpe", the
        pretokenizer regex shape (`tokenizer.ggml.pre`) unless explicitly overridden via
        `tokenizer_family`/`tokenizer_pre` kwargs -- see tokenizer_detect.py's own module docstring for
        the detection recipes.

        Two families are never auto-detected and both name themselves via `tokenizer_family`:
        "supertonic", which is not an HF tokenizer directory at all (no tokenizer.json, no protobuf --
        one static JSON codepoint table), and "ctc", whose directory holds a bare `vocab.json` that a
        GPT-2 BPE directory spells identically. For both, `detect_vocab_family` is never asked."""
        from .tokenizer_detect import detect_vocab_family, detect_loom_pre_type

        family = self.kwargs.get("tokenizer_family") or detect_vocab_family(tokenizer_dir)

        if family == "supertonic":
            from .supertonic_tokenizer_export import write_supertonic_vocab
            write_supertonic_vocab(w, tokenizer_dir)
        elif family == "bpe":
            from .bpe_tokenizer_export import write_bpe_vocab
            pre_type = self.kwargs.get("tokenizer_pre")
            if pre_type is None:
                from transformers import AutoTokenizer
                pre_type = detect_loom_pre_type(AutoTokenizer.from_pretrained(tokenizer_dir))
            write_bpe_vocab(w, tokenizer_dir, pre_type=pre_type,
                             eos_token_ids=self.kwargs.get("eos_token_ids"))
            # P4.23. Declared by the family rather than attempted for every BPE tokenizer: a chat
            # template is a property of a model that HOLDS a conversation, and Whisper's tokenizer
            # directory is a BPE one too. The causal-LM family is the only one that sets it today, and
            # the speech-LM families carry their prompt structure as `prompt_constants` instead.
            if self.kwargs.get("chat_template"):
                self._write_chat_template(w, tokenizer_dir)
        elif family == "ctc":
            # Never auto-detected, like "supertonic": a `Wav2Vec2CTCTokenizer` directory carries
            # `vocab.json` and nothing else, and that filename is also what a GPT-2 BPE directory calls
            # its own piece table -- so the marker is not on disk and the family that knows names it.
            from .ctc_tokenizer_export import write_ctc_vocab
            write_ctc_vocab(w, tokenizer_dir)
        elif family == "funasr":
            # Family 5's CharTokenizer: a flat table like "ctc"'s, and a different composition. Named
            # by the family rather than auto-detected, for the reason "ctc" and "supertonic" are --
            # `tokens.json` is a bare JSON array that several other schemes could also be written as.
            from .funasr_tokenizer_export import write_funasr_vocab
            write_funasr_vocab(w, tokenizer_dir)
        elif family == "zipformer":
            # A SentencePiece vocabulary with no protobuf and no `tokenizer.json`: `data/tokens.txt` and
            # a `.vocab` beside it. Named by the family, because neither is self-describing.
            from .zipformer_tokenizer_export import write_zipformer_vocab
            write_zipformer_vocab(w, tokenizer_dir)
        elif family == "f5":
            # Family 9's character table, named by the family for the reason "ctc" and "funasr" are:
            # `vocab.txt` is a bare newline-separated list, and so is half a dozen other schemes'.
            from .f5_tokenizer_export import write_f5_vocab
            write_f5_vocab(w, tokenizer_dir)
        elif family == "chatterbox":
            # Family 9's fourth leaf: a character-level BPE whose `tokenizer.json` would otherwise be
            # auto-detected as byte-level "gpt2" and mis-tokenize every non-ASCII character.
            from .chatterbox_tokenizer_export import write_chatterbox_vocab
            write_chatterbox_vocab(w, tokenizer_dir)
        elif family == "kale_tts":
            # kale-tts-1-tiny's JavaScript front end as data (loom.cpp ADR-142): Ettin's byte-level BPE under
            # this tag, plus the lexicons, dizione's tables and rule patterns and the GRU guesser the
            # engine's `KaleTtsVocab` runs. Named by the family: the `tokenizer.json` alone is a plain BPE.
            from .kale_tts_tokenizer_export import write_kale_tts_vocab
            write_kale_tts_vocab(w, tokenizer_dir, self.kwargs["kale_ettin_dir"])
        elif family == "pocket_tts":
            # Family 9's fifth leaf: a SentencePiece Unigram wrapped in the reference's text path
            # (prepare, split into sentence chunks). Named by the family: the `.model` alone would be
            # detected as plain "sentencepiece_proto", which tokenizes but does not prepare or chunk.
            from .pocket_tts_tokenizer_export import write_pocket_tts_vocab
            write_pocket_tts_vocab(w, tokenizer_dir)
        elif family == "soprano":
            # Family 9's eighth leaf: a character BPE wrapped in tortoise-tts's English normaliser and
            # sentence split, its rules shipped as the reference's own pattern strings. Named by the
            # family: the `tokenizer.json` alone would be detected as a plain HF BPE.
            from .soprano_tokenizer_export import write_soprano_vocab
            write_soprano_vocab(w, tokenizer_dir)
        elif family == "voxcpm2":
            # Family 9's sixth leaf: a rank-merged character BPE with byte fallback, under the
            # reference's split of multi-character Chinese pieces. Named by the family: the
            # `tokenizer.json` alone would be detected as a plain HF BPE, which is none of these.
            from .voxcpm2_tokenizer_export import write_voxcpm2_vocab
            write_voxcpm2_vocab(w, tokenizer_dir)
        elif family == "cosyvoice3":
            # Family 9's seventh leaf: Qwen2's byte-level BPE wrapped in the reference's text
            # normalisation and paragraph split. Named by the family: the `tokenizer.json` alone is
            # detected as a plain "gpt2" BPE, which tokenizes but neither spells numbers nor chunks.
            from .cosyvoice3_tokenizer_export import write_cosyvoice3_vocab
            write_cosyvoice3_vocab(w, tokenizer_dir)
        elif family == "tekken":
            # Mistral's tiktoken vocabulary (Voxtral-4B-TTS): byte-level BPE under the `tekken`
            # pretokenizer shape. Named by the family: `tekken.json` is no HF tokenizer directory.
            from .tekken_tokenizer_export import write_tekken_vocab
            write_tekken_vocab(w, tokenizer_dir)
        elif family == "plamo":
            # PFN's PLaMo (`Plamo3Tokenizer`, remote code): a scored unigram walked by Aho-Corasick,
            # `tokenizer.jsonl` rather than tokenizer.json. Detected by its config's class name.
            from .plamo_tokenizer_export import write_plamo_vocab
            write_plamo_vocab(w, tokenizer_dir, eos_token_ids=self.kwargs.get("eos_token_ids"))
        elif family == "wordpiece":
            from .wordpiece_tokenizer_export import write_wordpiece_vocab
            write_wordpiece_vocab(w, tokenizer_dir)
        elif family == "sentencepiece_proto":
            from pathlib import Path
            # Every entry point that imports loom_exporter (export_hf_causal_lm.py,
            # export_lfm2_*.py) inserts tools/ itself (not its parent) onto sys.path, so convert_nemo/ is
            # importable as a top-level package the same way loom_exporter is -- not "tools.convert_nemo".
            from .spm_tokenizer_export import read_hf_id_layout, write_sentencepiece_vocab
            from .tokenizer_detect import _SPM_PROTO_NAMES
            # A family whose protobuf has its own name (Kyutai's moshi releases name it in
            # `config.json`) says so; every other directory holds one of the standard names.
            named = self.kwargs.get("tokenizer_proto_name")
            proto_path = Path(tokenizer_dir) / named if named else next(
                Path(tokenizer_dir) / name for name in _SPM_PROTO_NAMES
                if (Path(tokenizer_dir) / name).exists())
            # The protobuf says what the pieces ARE; a `tokenizer.json` beside it, where one exists,
            # says what their IDS are, and for the fairseq-derived family those disagree -- see
            # spm_tokenizer_export's module docstring. A directory without one reads None here and
            # writes exactly the file it wrote before, which is every NeMo caller.
            # The framing kwargs are FORWARDED rather than left to `hf_ids` alone. A `tokenizer.json`
            # post-processor names the framing where there is one -- T5's does, which is why the flags
            # are a no-op for `flan-t5-small` -- and a checkpoint that ships only the protobuf records
            # its framing nowhere at all. `write_sentencepiece_vocab` has taken these arguments since
            # the ALBERT/XLNet gap was closed and no caller could reach them through here, which is
            # the "a hook honoured by one path out of two" failure this file warns about elsewhere.
            write_sentencepiece_vocab(w, proto_path.read_bytes(),
                                       hf_ids=read_hf_id_layout(tokenizer_dir),
                                       bos_token_id=self.kwargs.get("bos_token_id"),
                                       eos_token_id=self.kwargs.get("eos_token_id"),
                                       add_bos_token=bool(self.kwargs.get("add_bos_token")),
                                       add_eos_token=bool(self.kwargs.get("add_eos_token")))
        elif family == "sentencepiece_json":
            # The same Unigram vocabulary, from a checkpoint that ships no protobuf at all -- pieces
            # and scores out of `model.vocab`, types out of `added_tokens[].special`, and the charsmap
            # out of a `Precompiled` normalizer. Byte-identical to the branch above on a checkpoint
            # that has both; `tokenizer_detect` refuses the case where neither source records the
            # normalization.
            from .spm_tokenizer_export import read_hf_id_layout, write_sentencepiece_vocab
            write_sentencepiece_vocab(w, None, hf_ids=read_hf_id_layout(tokenizer_dir, allow_bpe=True))
        elif family == "byte":
            from .byt5_tokenizer_export import write_byte_vocab
            write_byte_vocab(w, tokenizer_dir)
        else:
            raise NotImplementedError(f"_write_tokenizer: no vocab writer for tokenizer family {family!r}")

    def pack_weights(self) -> WeightPacking:
        """Turn every not-yet-packed entry of `self.weights` into the exact array that will be written
        -- dtype-normalised, conv kernels folded, eligible tensors quantized -- and record what each one
        became in `self.packing`. Idempotent: a name already in `self.packing.raw_dtypes` is skipped.

        **Why this is separable from `write_gguf` at all** (BACKLOG.md P5.0's second change). Nothing
        here needs the file, the writer or the driver; it needs this exporter's weights and the
        topologies that decide their eligibility. Both of those exist for a multi-phase model the
        moment a phase has converted, which is roughly a `1 / n_phases` fraction of the way through the
        export -- and the F32 arrays this replaces were being carried, at full width, from then until
        the last phase had converted too. On Granite-Speech that is a 8.75 GB artifact's worth of
        weights, and at Q8_0 packing them as they arrive is the difference between carrying that and
        carrying a quarter of it.

        **What makes a per-phase answer equal to the merged one.** Both gates -- `name in quantizable`
        and the fold's `usage[name] == {(op, 0)}` -- are read off *every* topology in `self.topologies`,
        so a per-phase exporter answers them from one phase's topology and could in principle differ
        from the merged answer. It cannot, because a multi-phase export leaves `flat_namespace` False
        and every weight is therefore written as `{func_name}.{weight}`: two phases cannot name the same
        tensor, so no other phase's topology can have an opinion about this phase's weights. That is an
        invariant rather than a coincidence, so `MultiPhase.export` checks it against the merged
        topologies instead of trusting it -- see `_check_phase_weight_namespaces`.

        Pruning is deliberately NOT part of this. `_prune_dead_weights` drops names no node references,
        and `write_gguf` adds the driver's own `loom.get_weight` tensors immediately after it for
        exactly that reason; running it here would put the two in the wrong order for an export that
        packs early.
        """
        pending = [name for name in self.weights if name not in self.packing.raw_dtypes]
        if not pending:
            return self.packing
        if self.quantize and self.keep_float:
            missing = sorted(self.keep_float - set(self.weights))
            if missing:
                raise ValueError(f"keep_float names {missing}, which this export does not write; its "
                                 f"weights are named e.g. {sorted(self.weights)[:6]}.")

        packing = WeightPacking()
        # Resolved before the loop rather than beside it, because the FOLD rewrites topology nodes and
        # `self.weights` both, and the topologies are serialized into the file well before any of this
        # is written. `quantizable` is unaffected by the fold either way -- it is read off node INPUTS,
        # which the fold does not touch.
        qtype = None
        quantizable = set()
        int8_readable = set()
        block_size = 1
        if self.quantize:
            from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
            qtype = GGMLQuantizationType[ggml_type_name(self.quantize)]
            block_size, _ = GGML_QUANT_SIZES[qtype]
            quantizable = self._collect_mul_mat_weight_names()
        if self.pad_axes == "auto":
            # Before the fold, which then sees a conv kernel's padded IC x K. `quantizable` is read off
            # node first inputs, which the pad never changes.
            report = pad_weight_axes(
                self.topologies, self.weights, set(pending),
                {name: self._var_shape_lookup(vars_) for name, vars_ in self.topology_vars.items()},
                lambda name: name in quantizable and name not in self.keep_float and name not in self.float_weights,
                block_size,
            )
            packing.padded = report.padded
            if report.padded:
                print(f"  axis pad (ADR-081): {sum(1 for n, k in report.padded.values() if k)} weight(s) "
                      f"widened, {report.n_carried} carried, {report.n_views} VIEW(s), "
                      f"{report.n_pads} PAD_1D(s)")
        if self.quantize:
            # Already-packed kernels are skipped by the fold on their own terms: a quantized array is
            # uint8 blocks, which its `np.issubdtype(..., np.floating)` gate declines. So this counts
            # only what THIS packing folded, which is what `absorb` then sums.
            packing.n_folded = self._fold_conv_kernels_for_quantization(block_size)
            int8_readable = self._int8_readable_weight_names() if is_per_channel(self.quantize) else set()

        for name in pending:
            array = self.weights[name]
            if array.dtype == bool or array.dtype == np.bool_:
                array = array.astype(np.int32)
            elif np.issubdtype(array.dtype, np.floating):
                # `copy=False` so an array that is ALREADY F32 -- which is nearly all of them, since
                # `ct.convert` runs at `compute_precision=FLOAT32` -- is not duplicated to be left
                # unchanged. The cast used to be inside `write_gguf`'s own loop and copied every time;
                # for a multi-GB weight set that is a second copy of the largest tensor, transiently,
                # at the point of the export where the least headroom is left (BACKLOG.md P5.0).
                # Nothing downstream mutates a packed array in place -- the fold reshapes (a view),
                # quantization allocates, and `GGUFWriter` only reads -- so sharing is safe.
                array = array.astype(np.float32)
            elif array.dtype == np.int64:
                array = array.astype(np.int32)
            elif not np.issubdtype(array.dtype, np.number):
                # Not a tensor a GGUF can carry. Dropped rather than skipped-at-write-time, so that the
                # packed dict IS the set of tensors the file will hold and nothing downstream has to
                # re-apply this test.
                del self.weights[name]
                continue

            # Only MUL_MAT weight tensors are quantized (matching llama.cpp's own convention: norm/bias
            # 1D tensors have negligible size benefit and real accuracy cost). Tensors whose last
            # (fastest-varying) dimension isn't block-aligned are left F32 rather than erroring, same
            # graceful behavior as the standalone quantize_gguf_q8_0.py POC.
            eligible_by_op = (qtype is not None and name in quantizable and array.dtype == np.float32
                              and name not in self.keep_float and name not in self.float_weights)
            aligned = array.ndim >= 2 and array.shape[-1] % block_size == 0
            if eligible_by_op and not aligned:
                packing.n_declined_shape += 1
            if eligible_by_op and aligned:
                if name in int8_readable:
                    array_to_write = quantize_q8_0_per_channel(array)
                    packing.per_channel.add(name)
                else:
                    from gguf import quants
                    array_to_write = quants.quantize(np.ascontiguousarray(array), qtype)
                raw_dtype = qtype
                packing.quantized_bytes_before += array.nbytes
                packing.quantized_bytes_after += array_to_write.nbytes
            else:
                array_to_write = array
                raw_dtype = None
            if array.dtype == np.float32:
                packing.float_bytes_total += array.nbytes

            self.weights[name] = array_to_write
            packing.raw_dtypes[name] = raw_dtype

        return self.packing.absorb(packing)

    def _var_shape_lookup(self, vars_: dict):
        def shape(name):
            var = vars_.get(name)
            return None if var is None else self.get_var_info(var)["shape"]
        return shape

    def write_gguf(self, driver_script: str):
        from gguf import GGUFWriter
        import os

        self._prune_dead_weights()

        # Tensors the DRIVER reads (`loom.get_weight`) rather than any topology node -- added after
        # pruning, deliberately and not incidentally: `_prune_dead_weights` drops anything no node
        # names as an input, which is exactly what these are. Pruning runs first because its own job
        # is to catch MIL's incidental attribute constants, and exempting a name from it would be a
        # weaker rule than adding after it.
        #
        # The case this exists for is Supertonic's default voice style (BACKLOG.md P4.6b): 12928
        # floats that make the artifact usable with no style supplied. They cannot be `ExportConstants`
        # -- that would put 13k number literals into a driver script that is 6 KB and meant to be read
        # out of the GGUF by a person -- and they are not weights of any graph, so this is the third
        # thing a GGUF can carry and the first time anything needed it.
        for name, array in (self.kwargs.get("driver_weights") or {}).items():
            if name in self.weights:
                raise ValueError(
                    f"driver_weights[{name!r}] collides with a real graph weight of the same name. "
                    f"These are written into one namespace that `loom.get_weight` and every node "
                    f"input resolve through, so a collision would hand one of them the other's data."
                )
            self.weights[name] = array

        # The on-disk form of everything not already in it, which for a single-exporter path is
        # everything and for a multi-phase one is only the driver's own tensors above -- each phase
        # packed its own as it converted (BACKLOG.md P5.0). It runs BEFORE the topologies are
        # serialized a few lines down because the conv-kernel fold rewrites nodes as well as weights.
        packing = self.pack_weights()

        arch = self.kwargs.get("architecture") or os.environ.get("LOOM_ARCH", "mil_model")
        w = GGUFWriter(self.output_path, f"loom-{arch}")
        w.add_string("loom.architecture", arch)

        # What this file IS, as opposed to what it is called. `loom.architecture` above is a per-MODEL
        # name and is the only thing a host had to go on, which meant every end-to-end door was reached
        # through a table of architecture names -- the per-architecture host code all three repos
        # forbid. `LoomExportConfig.contract()` is where these come from and loom.cpp's
        # `include/loom/core/model_contract.h` is what reads them back; keep the two in step, since a key
        # spelled differently at either end is simply an absent key with no error anywhere.
        #
        # Types follow the value: strings for names, lists for tables, int/float for scalars. A GGUF
        # array must be homogeneous, which is why the language and task tables are written as PARALLEL
        # name/id arrays rather than as one map.
        for key, value in (self.kwargs.get("contract") or {}).items():
            full_key = f"loom.{key}"
            if isinstance(value, str):
                w.add_string(full_key, value)
            elif isinstance(value, bool):
                raise TypeError(
                    f"contract[{key!r}] is a bool. Nothing in the contract is a flag -- a capability is "
                    f"declared by the key being PRESENT (a model with no timestamps omits the timestamp "
                    f"ids), which is what lets a host tell 'this model cannot' from 'this export is old'."
                )
            elif isinstance(value, int):
                # Ids can be negative sentinels, so i32 rather than u32 -- and a count written as i32
                # reads back the same, where an id written as u32 would not.
                w.add_int32(full_key, value)
            elif isinstance(value, float):
                w.add_float32(full_key, value)
            elif isinstance(value, (list, tuple)):
                if not value:
                    continue  # an empty table says nothing; omit it rather than declare a present-but-empty one
                w.add_array(full_key, list(value))
            else:
                raise TypeError(
                    f"contract[{key!r}] is {value!r} ({type(value).__name__}), which has no GGUF "
                    f"rendering. The contract is names, numbers and flat homogeneous tables of them."
                )

        # The phoneme vocabulary, for a model whose input is phoneme ids. Written under the same
        # `tokenizer.ggml.*` schema every other vocabulary uses, because that is what it is: a symbol
        # table plus the ids it maps to. `loom::PhonemeVocab` reads it back, and `model.tokenizer` stops
        # being None for the four TTS families that had no text door at all.
        #
        # `tokens` is indexed BY id -- the engine's vocabularies are id-indexed arrays, and piper's map
        # is not dense in general, so the gaps are filled with a name no phonemizer can emit rather than
        # with empty strings that would all collide on lookup.
        table = self.kwargs.get("phoneme_table") or {}
        if table:
            write_phoneme_table(w, table)

        tokenizer_dir = self.kwargs.get("tokenizer_dir") or os.environ.get("LOOM_TOKENIZER_DIR")
        if tokenizer_dir:
            self._write_tokenizer(w, tokenizer_dir)
        # A number speller the vocabulary applies before it segments (loom.cpp ADR-059): its words and
        # character tables as data, `number_normalizer_export`'s keys. Only with a vocabulary to feed.
        if self.kwargs.get("number_normalizer"):
            if not tokenizer_dir:
                raise ValueError("number_normalizer without a tokenizer: there is no encode to run it in")
            from .number_normalizer_export import write_number_normalizer
            write_number_normalizer(w, self.kwargs["number_normalizer"])

        # Embed the Lua driver orchestration script
        w.add_string("model.driver_script", driver_script)

        # The KV-cache geometry, when this export produced ATTENTION nodes (KV-CACHE.md 2.2b). Same
        # five "loom.*" keys the bespoke converters write and `loom::make_kv_cache` reads, so a host
        # allocates from the file alone rather than from a per-model C++ struct. Absent entirely for
        # every unfused export, which is every model but the causal LMs.
        for key, value in self._kv_cache_geometry().items():
            if isinstance(value, bool):
                w.add_bool(f"loom.{key}", value)
            else:
                w.add_uint32(f"loom.{key}", int(value))

        # The conv-state geometry, on exactly the same terms, when this export produced SHORT_CONV
        # nodes (BACKLOG.md P4.0.10). Absent for every model without stateful convolutions, which today
        # is everything but a fused LFM2.
        for key, value in self._conv_state_geometry().items():
            w.add_uint32(f"loom.{key}", int(value))

        # The family's own declared host-facing numbers (`LoomExportConfig.hparams()`), in the same
        # "loom.*" namespace and for the same reason as the two geometries above: a host that has to
        # size an input before it can call `infer` reads the file instead of carrying a per-model C++
        # struct. Unlike those two this is DECLARED by the config rather than derived from the emitted
        # graph -- the two geometries answer "what did this export produce", these answer "what does a
        # caller have to know", and only the config knows the second.
        # A string is a scalar too (`hparam_str`): F5-TTS's `tts.reference` names how a host builds
        # its reference inputs, which is a word rather than a number.
        for key, value in (self.kwargs.get("hparams") or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise TypeError(
                    f"hparams[{key!r}] is {value!r} ({type(value).__name__}). `hparams()` writes GGUF "
                    f"scalars a host reads back with hparam_u32/hparam_f32/hparam_str, so only int, "
                    f"float and str are representable -- anything structured belongs in a topology or "
                    f"in the driver."
                )
            if isinstance(value, str):
                w.add_string(f"loom.{key}", value)
            elif isinstance(value, int):
                w.add_uint32(f"loom.{key}", value)
            else:
                w.add_float32(f"loom.{key}", float(value))

        # Embed each static submodule topology JSON string, its repeated pure subgraphs merged first
        # (`topology_cse`: Citrinet-256-ls rebuilds one time mask 239 times). LOOM_EXPORT_NO_CSE=1 writes
        # them as traced, for an A/B.
        cse = os.environ.get("LOOM_EXPORT_NO_CSE", "") in ("", "0")
        for submodule_name, topo in self.topologies.items():
            if cse:
                topo, n_merged = eliminate_common_subexpressions(topo)
                if n_merged:
                    print(f"  topology {submodule_name}: {n_merged} repeated nodes merged")
            w.add_string(f"model.graph_topology.{submodule_name}", json.dumps(topo, cls=NumpyEncoder))

        # Content-address weight payloads (BACKLOG.md P0.2): a split export can legitimately declare the
        # SAME weight under two different names (LFM2's tied embedding is both `prefix.module_weight` and
        # `suffix_1.module_weight` under the modular profile), and a single traced model routinely
        # mints many distinctly-named constants that happen to hold the same value (e.g. a bare `1.0`
        # scalar reused across unrelated ops). Write the bytes once and alias every later name to the
        # first, instead of paying for (and storing) a second copy. Hashed on the FINAL on-disk
        # shape/dtype/bytes (post dtype-cast, post quantization), not just the raw array's bytes: two
        # names sharing byte content but differing in shape (confirmed empirically -- a rank-1 `[1]`
        # scalar and a rank-3 `[1, 1, 1]` one holding the identical value) or in quantization eligibility
        # (`name in quantizable`, e.g. one is a tied embedding used as a MUL_MAT weight in one topology's
        # slice but only via GET_ROWS in another's) must NOT be merged, or the alias would silently hand
        # one consumer the other's shape or dtype. A name only ever becomes an alias if the tensor a
        # consumer would see -- shape, dtype, and data -- is indistinguishable from an earlier name's.
        payload_hash_to_name = {}
        alias_names = []
        alias_targets = []
        per_channel_names = []

        # Write weights / tensors. Everything here is already in its on-disk form -- see
        # `pack_weights`, which is where the dtype normalisation, the fold and the quantization moved
        # to so that a multi-phase export need not carry N phases of F32 arrays at once.
        for name, array_to_write in self.weights.items():
            raw_dtype = packing.raw_dtypes[name]

            # The dtype+shape tag guards against two same-bytes-different-meaning collisions a pure byte
            # hash would miss: an all-zero I32 array vs an all-zero F32 array of the same byte length,
            # and (found empirically, see BACKLOG.md) a rank-1 `[1]` scalar constant vs a rank-3
            # `[1, 1, 1]` one holding the identical single value -- MIL mints these at different ranks
            # for different consumers, and aliasing them would silently hand one consumer the other's
            # shape, not just its bytes. Two names only ever become aliases of each other when the
            # tensor a consumer would see -- shape, dtype, AND data -- is indistinguishable either way.
            digest = _payload_digest(array_to_write)
            canonical = payload_hash_to_name.get(digest)
            if canonical is not None:
                alias_names.append(name)
                alias_targets.append(canonical)
                continue
            payload_hash_to_name[digest] = name

            # No `raw_shape` -- add_tensor's raw_shape (when given) is a *byte*-shape fed straight
            # into quant_shape_from_byte_shape, not the pre-quantization logical shape; omitting it
            # lets it default to the quantized array's own (correct) byte-shape.
            if raw_dtype is not None:
                w.add_tensor(name, array_to_write, raw_dtype=raw_dtype)
                if name in packing.per_channel:
                    per_channel_names.append(name)
            else:
                w.add_tensor(name, array_to_write)

        # add_array() is a no-op when given an empty list, so this KV pair is simply absent for every
        # model with no duplicate payloads -- GgufModel::load treats that as zero aliases, not an error.
        w.add_array("loom.tensor_alias.names", alias_names)
        w.add_array("loom.tensor_alias.targets", alias_targets)
        if self.quantize and is_per_channel(self.quantize):
            w.add_array(PER_CHANNEL_KEY, per_channel_names)
        # Parallel arrays (a GGUF array is homogeneous), in the checkpoint's own axis terms so a conv
        # kernel reads the same folded or not; a bias has no in_features and records 0.
        padded = sorted(n for n in packing.padded if n in self.weights)
        w.add_array(PAD_WEIGHTS_KEY, padded)
        w.add_array(PAD_OUT_KEY, [packing.padded[n][0] for n in padded])
        w.add_array(PAD_IN_KEY, [packing.padded[n][1] for n in padded])

        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        suffix = ""
        if self.quantize:
            # Summed over every packing that contributed, which for a multi-phase export is one per
            # phase: each packed its own weights as it converted, so no single call here saw them all.
            from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
            block_size, _ = GGML_QUANT_SIZES[GGMLQuantizationType[ggml_type_name(self.quantize)]]
            n_quantized = packing.n_quantized
            n_declined_shape = packing.n_declined_shape
            float_bytes_total = packing.float_bytes_total
            covered = (100.0 * packing.quantized_bytes_before / float_bytes_total
                       if float_bytes_total else 0.0)
            saved = packing.quantized_bytes_before - packing.quantized_bytes_after
            suffix = (f", {n_quantized} tensor(s) quantized to {self.quantize} "
                      f"({covered:.0f}% of float weight bytes, {saved / 1e6:.1f} MB saved)")
            if packing.n_folded:
                suffix += (f", {packing.n_folded} conv kernel(s) folded to [IC*K, OC] to align their "
                           f"blocks")
            # From what was written, not from the request: Retro-088's export said "kept F32" over a
            # tensor its phases had already quantized.
            kept = sorted(n for n in self.keep_float if n in packing.raw_dtypes and packing.raw_dtypes[n] is None)
            if kept:
                suffix += f", kept F32 by the family: {', '.join(kept)}"
            # A quantization that covered nothing is the failure mode this reporting exists for: the
            # export succeeds, the file is byte-for-byte the size it was, and nothing said so. What
            # remains ineligible after `PACKED_WEIGHT_FIRST_OPS` gained the convolutions is a weight
            # that is nobody's first operand -- an activation-by-activation matmul, an embedding
            # reached only through GET_ROWS, a CONV_TRANSPOSE kernel (a native ggml op with no mul_mat
            # to reorder), or a row whose fastest axis is not block-aligned.
            shaped = ""
            if n_declined_shape:
                shaped = (f" {n_declined_shape} weight(s) WERE eligible by op and were declined for "
                          f"shape: {self.quantize} blocks run along the tensor's fastest axis and need "
                          f"a multiple of {block_size} there. A DENSE convolution kernel is folded to "
                          f"[IC*K, OC] first so that axis becomes IC*K, so what remains is a depthwise "
                          f"kernel (where the fold would break a batched mul_mat), a kernel some other "
                          f"node also reads, or one still unaligned after folding. Those can still be "
                          f"exported as F16, whose block size is 1.")
            if n_quantized == 0:
                print(f"WARNING: --quantize {self.quantize} matched NO weights in this model, so the "
                      f"file is unchanged.{shaped}")
            elif covered < 50.0:
                print(f"WARNING: --quantize {self.quantize} reached only {covered:.0f}% of this "
                      f"model's float weight bytes. The rest are weights ggml cannot read packed where "
                      f"they sit -- transposed-convolution kernels and second matmul operands.{shaped}")
        if alias_names:
            suffix += f", {len(alias_names)} duplicate weight name(s) aliased instead of re-stored"
        print(f"wrote GGUF with driver_script and {len(self.topologies)} topologies to {self.output_path}{suffix}")
