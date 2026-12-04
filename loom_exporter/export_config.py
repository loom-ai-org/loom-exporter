"""`LoomExportConfig` -- the root of every family's export-config hierarchy (EXPORT-ROADMAP.md R3,
BACKLOG.md P3.1/P4.0.3).

Mirrors `optimum-onnx`'s `OnnxConfig`, but deliberately shallow: it owns the three fields every family
needs regardless of its own mechanics (`architecture`/`output_path`/`decomposition`) and a single
`export()` contract. Everything else -- how a checkpoint is loaded, what its wrapper looks like, how
many phases it traces -- lives on the family-specific subclasses (`causal_lm_export.
LMCausalModelExportConfig`, `nemo_asr_export.ASRNemoEncoderExportConfig`,
`multi_phase_export.BaseMultiPhaseModelExportConfig`, ...). The `{Domain}{Function}ExportConfig` naming
convention every subclass follows is described in BACKLOG.md's P3.1 entry; `LoomExportConfig` itself is
the one name in that hierarchy with no domain prefix, since it sits above every domain.

`export()` is not overridden by any family any more: it delegates to `self.decomposition`, which owns
the trace-and-assemble mechanics, while the config owns the family knowledge the decomposition asks it
for. See `decomposition.py` for why that split, and for which families genuinely have a choice of
decomposition (only causal-LM) versus a structural one (everyone else).
"""
from dataclasses import dataclass
from pathlib import Path

from .decomposition import Decomposition
from .spec_protocol import NestedSpec, Unchecked


@dataclass(frozen=True)
class CompanionExport:
    """A SECOND model that lives inside the checkpoint this config was pointed at, and that this
    export does not cover.

    Almost every checkpoint here is one model, so almost every config returns none of these. The case
    that needs it is a family-10 talker whose codec ships in the same directory: `loom-export` on the
    checkpoint root produces a file that emits codec tokens and cannot make audio, and nothing tells
    the caller the other half was right there. Dia has the same SHAPE and not the same problem -- its
    codec is a separate HF repo, so two invocations are self-evident.

    It is a POINTER, not a merge. [ADR-022] decides that the two halves stay two files -- the codec is
    shared (byte-identical inside every Qwen3-TTS 12 Hz checkpoint) and the codes are the useful
    intermediate -- and this changes only whether a caller has to already know that.
    """

    # The output file's stem, and the codec's own catalogue slug, so the pair on disk is named the way
    # the pair on the Hub is.
    name: str
    checkpoint: "Path"
    why: str


@dataclass(kw_only=True)
class LoomExportConfig:
    """Base for every family template's top-level config object -- the thing a registry entry
    constructs and calls `.export()` on."""

    # GGUF `general.architecture` value.
    architecture: str
    # Output .gguf path.
    output_path: str
    # How this model's graph(s) get built: one flattened trace, a ModularExportSpec assembly, or N
    # merged phases. A family with only one possible answer defaults it; only the causal-LM family
    # currently accepts either (LFM2 exports both ways -- a caller decision, not a checkpoint property).
    decomposition: Decomposition

    # The three fields every family inherits, declared once here rather than restated by each of the
    # five (P4.0.5's standing rule; `spec_protocol.declared_raw` merges these along the MRO, which is
    # what makes declaring them once possible at all).
    __links__ = {
        "decomposition": NestedSpec(
            where="Decomposition.export(), which checks the decomposition's own specs -- Modular "
                  "carries a ModularExportSpec whose ModuleAttrPath links are checked against the "
                  "loaded model there, MultiPhase checks each ExportPhase's axes"
        ),
    }
    __unchecked__ = {
        "architecture": Unchecked(
            "the GGUF `general.architecture` string. Free-form by design -- it names the family to a "
            "GGUF reader, and the causal-LM family infers it from the checkpoint's own model_type, so "
            "there is no independent authority to check it against."
        ),
        "output_path": Unchecked(
            "where to write. Nothing real to check it against: the file does not exist yet, and "
            "whether its directory is writable is the filesystem's error to raise, not a spec claim."
        ),
        "task": Unchecked(
            "which task this export was produced under, written into the GGUF as `loom.task` so a host "
            "can dispatch on what the file says rather than on which architecture it recognises. Set by "
            "`main_export` from the recognizer that matched, never by a family -- and unchecked here "
            "because the check that matters is structural rather than a spec claim: "
            "`TaskRegistry.register()` stamps it from the entry, so a recognizer's task IS the task it "
            "was registered under and the two cannot disagree. Empty when a config is built directly "
            "rather than through `main_export`, which `contract()` reads as 'declare nothing'."
        ),
        "quantize": Unchecked(
            "output dtype selection, set by `main_export` from `--quantize`. A property of the "
            "REQUESTED export rather than a claim about the model, so there is no checkpoint fact to "
            "cross-check it against. The name IS validated, just not here and not as a spec claim: "
            "`main_export.validate_quantize` rejects anything `gguf.quants` cannot write, up front, "
            "because the alternative is a KeyError inside the writer minutes into a trace. What the "
            "value cannot promise is COVERAGE -- only a MUL_MAT's first operand is eligible, so a "
            "convolutional model may honour this fully and shrink by nothing (see "
            "tests/ci/test_quantize_export.py). The writer reports what it reached."
        ),
        "pad_axes": Unchecked(
            "ADR-081's weight-axis pad, set by `main_export` from `--pad-axes`. Like `quantize`, a "
            "property of the requested export with no checkpoint fact behind it; the exporter rejects "
            "anything but 'auto' or 'off' when it is constructed."
        ),
        "phonemizer": Unchecked(
            "the path of a phonemizer GGUF, set by `main_export` from `--phonemizer` (loom.cpp ADR-145). "
            "A property of the requested export with no checkpoint fact behind it. `write_phonemizer` "
            "refuses a file without `loom.phonemizer.kind`, and the exporter refuses the option for a "
            "model with no phoneme table."
        ),
    }

    def export(self) -> str:
        """Runs the whole export -- load, trace, compile, write GGUF -- and returns `output_path`."""
        return self.decomposition.export(self)

    def companions(self) -> "list[CompanionExport]":
        """Other models this checkpoint CONTAINS that `export()` does not produce.

        Empty for every family whose checkpoint is one model, which is all but one of them. Read by
        the `loom-export` CLI, deliberately NOT by `main_export()`: the programmatic entry point is
        what `tools/build_model_cards.py` calls once per Hub repo, and a second GGUF appearing beside
        the first would put a stray file in a repo whose README lists exactly one.
        """
        return []

    # -- hooks the decompositions read; see decomposition.py for which one needs which ------------------

    def prepare_environment(self) -> None:
        """Import-order workarounds a family needs before its real third-party package is importable at
        all (`patcher.ModelPatcher`). A no-op for families that need none, so every decomposition can
        call it unconditionally."""

    def export_architecture(self) -> str:
        """The GGUF `general.architecture` value, after any per-family resolution. Overridden by the
        causal-LM family, which infers it from the checkpoint's own `model.config.model_type` when the
        caller did not name one."""
        return self.architecture

    def backend_kwargs(self) -> dict:
        """Extra keyword arguments for `LoomGGUFBackend.__call__` beyond `output_path`/`architecture`
        (tokenizer paths, quantization, `root_axis`, `flat_namespace`). Empty by default.

        **An override must carry `hparams=self.hparams()` through.** Every override here builds its own
        dict rather than updating `super()`'s, which is fine for kwargs a family opts into and wrong
        for one every family has -- so the four that exist each pass it explicitly, and
        `test_export_hparams.py` walks the registry to check they still do. A hook honoured by one path
        out of four is worse than no hook: it reads as available and silently does nothing."""
        return {"hparams": self.hparams()}

    # Which task this export was produced under. Set on the INSTANCE by `main_export`, from the
    # recognizer that matched, because that is the last point where the task is known. A class attribute
    # rather than a dataclass field on purpose: every family's config subclasses this one and several
    # declare required fields, so adding a defaulted field here would constrain their field order for
    # nothing.
    task: str = ""

    # The quantization the CALLER asked for ("Q8_0", "F16", ...), or "" for none. Set on the instance by
    # `main_export` from `--quantize`, exactly like `task` above and for the same reason: it is a
    # property of the requested export rather than of the model, so no family declares it and no
    # recognizer can supply it. Named to match the `quantize` dataclass field the causal-LM config
    # already had, so setting it reaches that family's own plumbing unchanged.
    quantize: str = ""

    # ADR-081's axis pad, "auto" or "off", or "" to leave it to the exporter's default ("auto", or
    # $LOOM_PAD_AXES). Set by `main_export` from `--pad-axes`, like `quantize` and for the same reason.
    pad_axes: str = ""
    # A phonemizer GGUF whose `loom.phonemizer.*` keys go into this phoneme voice (ADR-145), or "".
    phonemizer: str = ""

    def resolved_backend_kwargs(self) -> dict:
        """`backend_kwargs()` plus what EVERY export must carry, merged here so a family cannot drop it.

        This is the structural version of the warning above. `hparams` is universal and is nonetheless
        passed by hand in four overrides, held in place only by a test that walks the registry checking
        they still do -- which catches a family that forgets one commit after it ships. The contract is
        universal in the same way and is deliberately NOT routed that way: it is merged over whatever
        the family returns, so forgetting it is not expressible.

        `setdefault` for `hparams` rather than assignment, so an override that does pass it still wins.
        """
        kwargs = dict(self.backend_kwargs())
        kwargs.setdefault("hparams", self.hparams())
        kwargs["contract"] = self.contract()
        kwargs["phoneme_table"] = self.phoneme_table()
        # Quantization routes the same universal way, and it is the case that shows why the routing
        # matters: the causal-LM config has carried a `quantize` field for a long time and passes it
        # from `backend_kwargs` only under `Flattened`, so asking the modular profile for Q8_0 was
        # accepted and silently ignored. Merged here it reaches every family, including the ones that
        # override `backend_kwargs` without knowing this exists.
        #
        # Only when set, because the exporter falls back to $LOOM_QUANTIZE for an unset value and
        # writing "" over that would break the environment door.
        if self.quantize:
            kwargs["quantize"] = self.quantize
        if self.pad_axes:
            kwargs["pad_axes"] = self.pad_axes
        if self.phonemizer:
            kwargs["phonemizer"] = self.phonemizer
        return kwargs

    def driver_input_aliases(self) -> dict:
        """`{the name this family's driver body reads: the canonical name a host passes}`.

        A host addresses an input by what it IS -- `tokens` for text or ids, `waveform` for audio,
        `n_steps` for a sampler's step count -- never by which model it is. `caller_input()` makes that
        true for a synthesized driver at every read site; for a driver adopted from hand-written Lua the
        builder normalises the inputs table once at the top of `infer`, and this is what it needs.

        Empty means the body already reads canonical names, which is every synthesized driver.
        """
        return {}

    def phoneme_table(self) -> dict:
        """The phoneme vocabulary this model consumes, or `{}` for a model that takes no phonemes.

        `{"symbols": [...], "ids": [...], "bos": int, "eos": int, "blank": int, "interleave_blank": bool}`,
        plus an optional `"blank_after_bos": True` for piper-phonemize's `[BOS, blank, p1, blank, ...]`.

        THE TABLE IS DATA THAT WAS ALREADY IN THE CHECKPOINT AND SIMPLY NOT EXPORTED. Piper's
        `phoneme_id_map` is 159 entries of symbol -> id; Kokoro, StyleTTS2 and Matcha each carry their
        own. Without it a GGUF takes raw integers no caller can produce, which is why `model.tokenizer`
        is None for four of the five TTS families and why `synthesize(text=...)` had nothing to encode
        with. With it they gain a real vocabulary, exactly as Supertonic already has for graphemes -- and
        no licence question arises anywhere, because a lookup table is not a phonemizer (BACKLOG.md
        Task #79, which this splits in two).

        **The assembly is part of it, and is not part of the table.** A lookup is not the whole
        conversion: Piper builds `[BOS, p1, blank, p2, blank, ..., pn, blank, EOS]` -- a blank between
        every phoneme, none right after BOS. That interleaving is a property of the CHECKPOINT, so it is
        declared here and applied by the engine's vocabulary rather than being reimplemented by every
        caller. Supertonic's `<lang>` wrap is the same shape of fact one modality over.

        What is NOT here is grapheme -> phoneme, which is a property of the LANGUAGE rather than of any
        checkpoint and lives outside the file entirely.
        """
        return {}

    def contract(self) -> dict:
        """What this export declares about ITSELF -- the task, and the modality pair it maps between.

        Written into the GGUF as `loom.task` / `loom.input.kind` / `loom.output.kind` and read back by
        `loom::ModelContract`. It exists because a host had no way to know what a model was for: the file
        said `loom.architecture`, a per-MODEL name, so any end-to-end door a host offered had to be
        reached through a table of architecture names -- the per-architecture host code all three repos
        forbid. See loom.cpp `docs/HIGH-LEVEL-API.md`.

        The defaults below are per-TASK and cover every family registered today. A family overrides this
        only where its own contract differs from its task's usual one -- Supertonic taking graphemes
        where the other four TTS families take phoneme ids -- or to add a task-specific table, which is
        what Whisper does with the ASR decode ids.

        Empty when `task` is unset, which is what happens when a config is constructed directly rather
        than through `main_export`. An export that cannot say which task it is declares NOTHING rather
        than guessing: a wrong `loom.task` is worse for a host than an absent one, because absence is
        something a host can detect and a wrong name is not.
        """
        if not self.task:
            return {}
        pair = {
            "text-generation": ("text", "text"),
            "automatic-speech-recognition": ("audio", "token_ids"),
            # Four of the five TTS families take phoneme ids a G2P step produces outside the engine;
            # Supertonic encodes graphemes itself and overrides this. The distinction is per-model and is
            # exactly what a host needs in order to know whether it can offer a text door at all.
            "text-to-speech": ("phoneme_ids", "audio"),
            # The first non-audio pair, and the first `class` output: one label per input token
            # (EXPORT-ROADMAP.md family 12). `text` rather than `token_ids` because these checkpoints
            # ship the WordPiece vocabulary that encodes it, so a host can offer a text door with no
            # step happening outside the engine.
            "token-classification": ("text", "class"),
            # Family 13. Its config writes its own contract (the granularity and frame rate are
            # per-leaf), so these two are what a config built outside it would declare.
            "audio-classification": ("audio", "class"),
            "audio-embedding": ("audio", "embeddings"),
            # `audio_codes` rather than `token_ids`, and ADR-020 is the argument: the latter folds
            # onto "text" in `ModelContract::interface_side`, so a codec would declare itself
            # `text2speech` and be offered a text door it has no vocabulary for.
            "audio-codec": ("audio_codes", "audio"),
            # The producing half of the pair `audio-codec` consumes, and the reason both spellings
            # exist: this file carries the byte vocabulary that encodes the sentence, so its input is
            # `text`, and what comes out is what a codec GGUF decodes rather than a waveform. A host
            # chaining the two matches this `output.kind` against that one's `input.kind`.
            "text-to-codes": ("text", "audio_codes"),
            # The same pair as `text-generation`, deliberately: a host asking for text and getting
            # text back should not have to know whether one stack or two produced it. What differs is
            # the export shape, which is the task's business and not the contract's.
            "text2text-generation": ("text", "text"),
        }.get(self.task)
        if pair is None:
            return {"task": self.task}
        return {"task": self.task, "input.kind": pair[0], "output.kind": pair[1]}

    def hparams(self) -> dict:
        """`{key: number}` a **host** needs in order to call this model's driver at all -- written into
        the GGUF as `loom.<key>` KVs, the same namespace `loom::make_kv_cache` already reads its five
        geometry facts from.

        This is one half of a split, and which half a number belongs in is decided by who reads it:

        * a number the **driver** needs is an `ExportConstants` value (`driver_components.py`), bound as
          an IR local, because Lua cannot read GGUF metadata at all;
        * a number the **host** needs -- to size an input it must build, or to interpret an output --
          belongs here, because the driver cannot hand it over before being called.

        Kokoro's `style_dim` is the clearest case of the second: a caller cannot construct `ref_s`
        without knowing how long each of its two halves is, and until this existed the answer lived in
        `tests/tts_driver_inputs.h` -- a C++ test header, which is exactly the "self-contained GGUF"
        claim being false (P4.0.8's first follow-up; KV-CACHE.md 1.1/1.3 made the same argument for
        cache geometry).

        A number both sides need is declared once *here in the config* and rendered twice, which is not
        the "two spellings that can disagree" `kv_cache.h` warns about: both readings come from one
        attribute set in `phases()`, so there is no second authority. Supertonic's fixed text length is
        that case -- the host needs it to build `txt_ids`, the driver needs it to reject a wrong-length
        one.

        Empty by default; `int` values are written as u32 and `float` as f32."""
        return {}
