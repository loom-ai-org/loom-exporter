"""The canonical task vocabulary (BACKLOG.md P4.0.4, `EXPORT-PREPARATION.md` §3/§6 stage A).

A *task* is the I/O contract a family exports against -- `optimum`'s own axis, and the reason
`ORTModelForCTC.forward` is ~40 lines and covers every CTC model: the task fixes the contract, not the
architecture. This module is the closed list of names that axis may take, and the base
`LoomExportConfig` subclass each one builds.

**Why a checked list rather than whatever string a family passes.** Before P4.0.4 the registered names
were `causal-lm`, `nemo-asr-encoder`, `tts-multi-phase` and `tts-flow-matching`: two named a
decomposition and one named a loader library. `TaskRegistry` accepted them because it accepted any
string, so nothing could tell a task from a typo, and the task's config class was defined by whichever
family happened to import first. Two consequences that a list fixes:

* `audio-codec` can be *reserved* -- declared here, with no family registered against it until family 11
  exists -- which is only a meaningful statement if the vocabulary is real and checked.
* The base config class is declared here, once, rather than being an accident of import order. Families
  legitimately register different subclasses under one task (Kokoro/VITS/StyleTTS2 register
  `BaseMultiPhaseModelExportConfig` while Matcha/Supertonic register its `TTSFlowMatchingModelExportConfig`
  subclass), so the check `TaskRegistry.register()` runs is `issubclass(entry.config_class, base)`.

**Base classes are resolved lazily, by import path.** Every family module imports `registry`, which
imports this module; naming the classes as strings and importing them on demand is what keeps that from
being a cycle. `base_config_class()` is only ever called from `register()`, by which point the family
module that owns the class is fully imported.
"""
import importlib
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class TaskSpec:
    """One canonical task: its name, what export shape it covers, and the base config class every
    family registered under it must build."""

    name: str
    # What the task covers, in the terms a family author needs to decide whether theirs fits.
    summary: str
    # `module:QualName` of the base `LoomExportConfig` subclass, relative to this package. `None` means
    # the only check possible is `LoomExportConfig` itself, for either of two reasons: the task is
    # *reserved*, so no family exists to have a base yet; or its registered families genuinely share no
    # narrower one, which is the case for `automatic-speech-recognition` and is argued at that entry.
    base_config: Optional[str]
    # True while the name is declared but unclaimed: registering against it is not an error (the family
    # that claims it will), but the base class is not pinned down yet.
    reserved: bool = False

    def base_config_class(self) -> type:
        """The class `register()` checks `config_class` against. Imported on demand; see the module
        docstring for why this is not a module-level import."""
        if self.base_config is None:
            from .export_config import LoomExportConfig
            return LoomExportConfig
        module_name, _, qual_name = self.base_config.partition(":")
        module = importlib.import_module(f".{module_name}", package=__package__)
        return getattr(module, qual_name)


TASKS: Dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        TaskSpec(
            name="text-generation",
            summary=(
                "Autoregressive text-in/text-out LMs. One traced graph (flattened) or a submodule chain "
                "(modular); the driver runs the token loop. Qwen3, LFM2."
            ),
            base_config="causal_lm_export:LMCausalModelExportConfig",
        ),
        TaskSpec(
            name="automatic-speech-recognition",
            summary=(
                "Audio-in/text-out, by any route: a traced encoder plus a CTC head (Conformer-CTC), an "
                "encoder plus a host-side transducer decode (Parakeet-TDT/-RNNT), or an encoder plus a "
                "KV-cached cross-attention decoder (Whisper). The task fixes the contract; the "
                "decomposition and the driver are the family's own."
            ),
            # `LoomExportConfig`, and that is the honest answer rather than a widening for convenience
            # (BACKLOG.md P4.1). This said `ASRNemoEncoderExportConfig` while planning to widen it in
            # P4.2 for a *loader* reason -- but the three families already registered here build three
            # different config classes, and two of them were never that one: `_build_parakeet_tdt` and
            # `_build_parakeet_rnnt` return `ASRParakeetExportConfig`, a `BaseMultiPhaseModelExportConfig`.
            # The declaration went unchallenged because `register()` checks the ENTRY's `config_class`
            # and nothing checks what a recognizer's `build_config` actually returns. Whisper is a third
            # shape again (two phases, one of them KV-cached), so the only true common base for this task
            # is the root -- which is what an I/O-contract task should have when its families genuinely
            # do not share an export shape. Making the check bite again means moving `config_class` onto
            # the recognizer, where the build actually happens; recorded in BACKLOG.md, not done here.
            base_config=None,
        ),
        TaskSpec(
            name="text-to-speech",
            summary=(
                "Text-in/waveform-out, N traced phases merged into one GGUF plus a driver that "
                "orchestrates them. Covers every sampler shape -- feed-forward, flow-matching/CFM, "
                "diffusion -- since P4.0.3 made that a decomposition/component choice rather than a "
                "task. Kokoro, VITS, Matcha, Supertonic, StyleTTS2."
            ),
            base_config="multi_phase_export:BaseMultiPhaseModelExportConfig",
        ),
        TaskSpec(
            name="text-to-codes",
            summary=(
                "An AR language model that emits NEURAL CODEC TOKENS rather than text -- "
                "EXPORT-ROADMAP.md's family 10 (parler, dia, csm, orpheus, qwen3-tts, ~20 models). Its "
                "output is what `audio-codec` decodes, so the two compose: `text2codes` then "
                "`codes2speech`. Claimed by Dia, which was reserved here before it existed -- a name "
                "declared before it is needed is what stops the family that arrives from inventing a "
                "competing one, and this is that name being collected."
            ),
            # The same base every multi-phase family registers under, and for the same reason: this is
            # N independently traced topologies assembled into one GGUF plus a driver that orchestrates
            # them. A family-10 leaf whose LM half is ONE traced graph -- no separate encoder to hoist
            # cross-attention out of -- would be the first thing to widen this, and it should widen it
            # by argument rather than by convenience.
            base_config="multi_phase_export:BaseMultiPhaseModelExportConfig",
        ),
        TaskSpec(
            name="token-classification",
            summary=(
                "Text-in/one-class-per-token-out. A bidirectional encoder plus a linear head, traced as "
                "one graph; the driver reduces every row rather than one of them. Punctuation "
                "restoration, truecasing, NER -- EXPORT-ROADMAP.md's family 12."
            ),
            base_config="token_classification_export:TokenClassificationExportConfig",
        ),
        TaskSpec(
            name="fill-mask",
            summary=(
                "Text-with-[MASK]s-in/likeliest-tokens-per-mask-out: a masked language model, which also "
                "answers with its encoder's rows as embeddings (loom.cpp ADR-151). ModernBERT (Ettin)."
            ),
            base_config="masked_lm_export:MaskedLMExportConfig",
        ),
        TaskSpec(
            name="audio-classification",
            summary=(
                "Audio-in/class-distribution-out, once per clip (language id) or once per encoder "
                "frame (voice activity, speaker segmentation) -- EXPORT-ROADMAP.md's family 13. One "
                "traced graph whose output is the answer; how many answers there are is the contract's "
                "`output.granularity` (loom.cpp ADR-062), not a second task."
            ),
            # `LoomExportConfig`, for the reason `automatic-speech-recognition` gives: TitaNet,
            # MarbleNet and ECAPA are one traced graph (`AudioClassificationExportConfig`), pyannote's
            # segmentation is three phases around a BiLSTM (`PyannoteSegmentationExportConfig`, a
            # `BaseMultiPhaseModelExportConfig`). One contract, two export shapes.
            base_config=None,
        ),
        TaskSpec(
            name="audio-embedding",
            summary=(
                "Audio-in/one-vector-out: a speaker (or audio) embedding per clip -- family 13's other "
                "contract. Distinct from `audio-classification` because the output is a point in a "
                "space with no labels, which a host compares rather than reads."
            ),
            base_config="audio_classification_export:AudioClassificationExportConfig",
        ),
        TaskSpec(
            name="text2text-generation",
            summary=(
                "Text-in/text-out through an ENCODER-DECODER: the source is read once by a "
                "bidirectional encoder and the answer is generated against its output -- "
                "EXPORT-ROADMAP.md's family 6 (T5/flan-T5, and the translation encoder-decoders "
                "behind it). Distinct from `text-generation`, which is one causal stack continuing "
                "its own prompt: the two share a modality pair and share no export shape, and "
                "`optimum` draws the same line under the same name."
            ),
            # The same base every multi-phase family registers under, and for the same reason: this is
            # N independently traced topologies (encoder / cross_kv / decoder) assembled into one GGUF
            # plus a driver that orchestrates them.
            base_config="multi_phase_export:BaseMultiPhaseModelExportConfig",
        ),
        TaskSpec(
            name="audio-codec",
            summary=(
                "Neural audio codec DECODE (DAC, and the EnCodec/SNAC/Mimi shapes behind it) -- "
                "codes-in/waveform-out, which is a different contract from text-to-speech and is what "
                "family 10's AR codec-token models decode through. Claimed by P5's family 11; the "
                "encode direction is a different pair and has no family."
            ),
            # `LoomExportConfig`, for the reason `automatic-speech-recognition` above gives and on
            # the same evidence: the families registered under this task do not share an export
            # shape. DAC and SNAC are `AudioCodecExportConfig` (one traced graph); EnCodec is an
            # `EnCodecExportConfig`, a `BaseMultiPhaseModelExportConfig`, because its decoder has an
            # LSTM over the time axis and a recurrence is not expressible as a topology at all. The
            # I/O contract is identical for all three -- `audio_codes -> audio`, one array in -- and
            # that is what the TASK is. The real fix is the one recorded there: move `config_class`
            # onto the recognizer, where the build actually happens.
            base_config=None,
        ),
    )
}


def known_tasks() -> List[str]:
    """The canonical names, for error messages and `--help`."""
    return sorted(TASKS)


def task_spec(name: str) -> TaskSpec:
    """The `TaskSpec` for `name`, or `ValueError` naming the whole vocabulary. Unknown-task errors are
    the main thing this module buys a caller, so they list what *is* known rather than only what is
    not.

    **No aliases for the pre-P4.0.4 spellings** (`causal-lm`, `nemo-asr-encoder`, `tts-multi-phase`,
    `tts-flow-matching`). A task name is a CLI argument, not something stored in an exported GGUF -- the
    task never reaches `build_config`, let alone a KV -- so nothing on disk needs the old spelling read
    back, and carrying two names for one thing is exactly the problem P4.0.3 spent a commit removing."""
    spec = TASKS.get(name)
    if spec is None:
        raise ValueError(f"unknown task {name!r}; known tasks: {known_tasks()}")
    return spec
