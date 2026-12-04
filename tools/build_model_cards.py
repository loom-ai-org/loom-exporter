#!/usr/bin/env python3
"""Exports models from `CATALOG` below and writes each one, GGUF + README.md, into its own directory
under `--output-dir` -- one directory per HuggingFace repo, ready to `huggingface-cli upload` straight
to https://huggingface.co/loom-ai-org.

    ~/.venvs/piper/bin/python3 tools/build_model_cards.py --list
    ~/.venvs/piper/bin/python3 tools/build_model_cards.py qwen3-0.6b-base whisper-small
    ~/.venvs/piper/bin/python3 tools/build_model_cards.py --all         # every model this venv can export
    ~/.venvs/ovos/bin/python3  tools/build_model_cards.py qwen3-asr-0.6b

Two venvs, same as the rest of the exporter (see BACKLOG.md / [[env-python-venvs-export]]): `piper` does
everything except `qwen3-asr-0.6b`, which needs `ovos`. `--all` only exports what the *running*
interpreter's venv covers, and says so for the rest, rather than crashing on the first mismatched import.

`--readme-only` regenerates just the README.md for models whose GGUF already exists in `--output-dir`
-- useful for fixing card wording without re-running a 7-minute export.

Each catalog entry records, by hand, the one thing this script cannot derive from the checkpoint on
disk: which upstream HF repo (or, for the couple of models with no HF repo, which upstream source) it
was exported from, and that repo's license and language tags, read directly off its model card. See
each entry's `base_repo`/`source_url`, `license_*` and `language` fields.
"""
import argparse
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# REPO_ROOT computed locally, not imported from loom_exporter.paths -- this script is invoked directly
# (`python tools/build_model_cards.py`), which puts `tools/` on sys.path[0], not the repo root, so
# `import loom_exporter` would fail before paths.py could even be reached.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODELS_ROOT = Path("/home/flavio/Dev/models")
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "hf-models"

# The oldest `loom-py-rt` every card installs (`pip install -U "loom-py-rt[...]>=RUNTIME_FLOOR"`). 1.0.0 is the
# first final release: below it are only the rcs, which a bare `pip install` skips once a final exists, but an
# existing install or an exact pin would keep. Every capability note for a release at or below the floor is
# implied by the install line and left out; one for a newer release is still written.
RUNTIME_FLOOR = "1.0.0"
LOOM_PY_URL = "https://github.com/loom-ai-org/loom-py"
LOOM_CPP_URL = "https://github.com/loom-ai-org/loom.cpp"
EXPORTER_URL = "https://github.com/loom-ai-org/loom-exporter"


@dataclass(frozen=True)
class ModelCard:
    # Directory name under --output-dir, and the suffix-free half of the suggested HF repo id
    # (`loom-ai-org/<slug>-loom`, matching loom-py's own README example).
    slug: str
    # Checkpoint path. Relative paths resolve against --models-root; a couple of models (vits, the
    # supertonic fork) live outside it and are given absolute paths directly -- see
    # [[loom-engine-model-sweep-recipe]] for why.
    checkpoint: Path
    # A canonical task name from `loom_exporter.tasks` -- it picks the usage snippet AND becomes the
    # card's `pipeline_tag`. Deliberately the SAME vocabulary the export declares rather than a
    # card-local list: a card whose pipeline tag disagreed with the file's own `loom.task` would be
    # documenting a different model from the one beside it. `snippet_key` is where a task with more
    # than one shape resolves that.
    task_type: str
    # The `pipeline_tag:` written into the card's frontmatter, when it is NOT the task name.
    #
    # **This exists because `task_type` was doing two jobs and they came apart.** It picks the usage
    # snippet and drives `render_readme`'s TTS checks, AND it used to be published verbatim as the
    # HuggingFace pipeline tag -- but the Hub only accepts tags from its own closed list, and two of
    # this project's canonical task names are not on it (`audio-codec`, `text-to-codes`). Editing
    # `task_type` to satisfy the Hub therefore silently re-pointed the snippet lookup: `dac-44khz`
    # went to a key that does not exist (KeyError at render) and `dia-1.6b` to the text-to-speech
    # snippet, which would have published `model.text2speech.infer(...)` for a model whose only door
    # is `text2codes`. Both are fixed by giving the Hub its own field.
    pipeline_tag: Optional[str] = None
    # Whether this model's GGUF carries a vocabulary, for the TTS models where that is not implied by
    # the task: the phoneme-input families (Kokoro, Matcha, VITS, StyleTTS2) take ids a phonemiser
    # produces outside the engine, while a grapheme model (Supertonic) encodes text itself. Only read
    # for task_type == "text-to-speech"; the LM and ASR families all carry one.
    takes_text: bool = False
    # Whether `speech2text.infer(..., language=...)` does anything on this model. Only read for
    # task_type == "automatic-speech-recognition", and a per-model fact for the same reason
    # `takes_text` is: it is not implied by the task, and it is not implied by how many languages the
    # checkpoint was TRAINED on either. Whisper is windowed, so each window gets a prompt and a
    # language token can go in it; every other ASR export here is dynamic-length and calls the driver
    # with the waveform and its length alone, so no language argument can reach the model however
    # multilingual it is. Putting `language=` in those cards taught a copy-paste that the engine now
    # (correctly) warns about.
    selects_language: bool = False
    # Whether this checkpoint is instruction-tuned AND its chat template survived export (P4.23), i.e.
    # whether the GGUF carries `tokenizer.chat_template.*` and `model.text2text.chat(...)` works.
    # Only read for task_type == "text-generation", and a per-model fact for the same reason
    # `takes_text` is: it is not implied by the task. A base model has no template at all, and an
    # instruction-tuned one whose template does not reduce to role tags exports without it.
    #
    # **This is why the card snippet changed.** Every text-generation card used to show
    # `text2text.infer("The capital of France is", max_new_tokens=14)`, which on an IT model returns
    # ' Paris.\n\nThe capital of France is Paris.\n\nThe capital of' -- the model continuing in the
    # prompt's own format because nothing put it inside a turn. The card demonstrated the defect to
    # anyone who pasted it.
    chat: bool = False
    # Whether this token classifier's classes are punctuation MARKS rather than entity TAGS. Only read
    # for task_type == "token-classification", and a per-model fact for the same reason `takes_text` is:
    # both models return one label per token through one door, and what a reader does with the labels is
    # not the same job. A NER card reconstructs SPANS (`B-PER I-PER` is one person); a punctuation card
    # reconstructs a SENTENCE, inserting each word's mark after its last piece. Showing the NER snippet
    # on a punctuation model would print `hello/, o/,` and explain nothing.
    restores_punctuation: bool = False
    # Whether this text-to-codes model takes a REFERENCE CLIP for the voice rather than picking one
    # itself. A per-model fact for the same reason `takes_text` is: both models emit codec tokens
    # through one door, and what a caller has to supply is not implied by the task. Dia picks a voice
    # from its seed; Qwen3-TTS has no speaker table at all and clones from audio.
    clones_voice: bool = False
    # An explicit `USAGE_SNIPPETS` key, for a model whose door differs from its task's usual card in a
    # way no flag above describes. MOSS-TTS is the case: a `text-to-codes` model like Dia, but with a
    # different codec, a `language=` argument and none of Dia's guidance -- so the shared snippet
    # would publish calls this file does not answer. Wins over everything `snippet_key` derives.
    snippet: Optional[str] = None
    # A frame classifier's frame length in milliseconds, written into its snippet's comment. Recorded
    # here because the snippet is shared: MarbleNet's 20 ms was once a literal in it, and the second VAD
    # (Silero, 32 ms) would have published the first one's number. The file declares the rate itself
    # (`output.frame_rate`), and `build_one` checks this against it.
    frame_ms: Optional[int] = None
    # `--task`/`--model` for loom-export; empty means auto-detection resolves both.
    export_task: Optional[str] = None
    export_model: Optional[str] = None
    # Which venv's interpreter can import this model's loader. "piper" covers everything except
    # qwen3-asr, which needs "ovos" (transformers >= 5.13). See [[env-python-venvs-export]].
    venv: str = "piper"
    # Why THIS process cannot export the card, or None when it can -- a check the venv split does not
    # cover. Pocket-TTS is the case: its export runs the kyutai-labs reference named by
    # `LOOM_POCKET_TTS_REPO`, the published english_2026-09 file was gated on v3.2.0 (v4 changes its
    # text path and adds a fade-in), and the small 2026-10 models need v4. One process imports one
    # reference, so a sweep runs the two groups in two invocations, as it does the two venvs.
    export_requires: Optional[Callable[[], Optional[str]]] = None
    # The upstream checkpoint this was exported from: an HF repo id (most models), or -- for the two
    # models with no HF repo for the checkpoint itself -- a source_url instead. Exactly one is set.
    base_repo: Optional[str] = None
    source_url: Optional[str] = None
    source_name: Optional[str] = None  # display name when base_repo is None
    # License, read off the upstream repo's own model card (or its LICENSE file when the repo publishes
    # no `license:` tag). `license_id` is what HF's `license:` YAML key accepts (an SPDX id, or "other");
    # `license_name`/`license_url` are only used when `license_id == "other"`.
    license_id: str = "other"
    license_name: Optional[str] = None
    license_url: Optional[str] = None
    # ISO-639 codes exactly as the upstream repo declares them (empty list if upstream declares none).
    language: List[str] = field(default_factory=list)
    # Free-text appended after the language tags, for cases the tag list alone misrepresents (e.g. a
    # repo whose `language:` key is a placeholder while its card claims many more).
    language_note: Optional[str] = None
    # The waveform rate this model's audio comes out at, written into the card's `infer(...)` call as
    # `sample_rate=`. TTS only.
    #
    # Hand-recorded here for the same reason as `base_repo` and `license_id`: THE CHECKPOINT DOES NOT
    # CARRY IT. Kokoro's `config.json` has `istftnet`'s whole upsampling ladder and never says what rate
    # it lands on; Piper's voice JSON does say (`audio.sample_rate`), and Matcha's is in the training
    # config rather than the `.ckpt`. So this is a value a user is expected to KNOW FROM THE MODEL'S
    # DOCUMENTATION and pass, and putting it in the snippet is what saves the next reader from
    # discovering it by ear -- a rate cannot be recovered from a list of floats afterwards, and getting
    # it wrong does not fail: 24 kHz played at 16 kHz is a slow voice, not an error.
    #
    # `loom-py` prefers what the GGUF itself declares and falls back to this argument, so passing it is
    # correct whether or not the export got round to declaring one. Each value below carries its source.
    sample_rate: Optional[int] = None
    # A short human title and one-line description for the card.
    title: str = ""
    summary: str = ""
    # Markdown rendered as a "Known limitations" section. For anything a user would otherwise discover
    # by getting a wrong answer -- a constraint the export carries that the upstream model does not.
    limitations: Optional[str] = None
    # The GGUFs in this repo that ABORT on a Raspberry Pi Zero / Pi 1-3 under the default
    # `device="auto"` with `loom-py-rt` 1.0.0rc20 or earlier: ggml-vc4 fused a cropped view of a padded
    # convolution (loom.cpp Retro-109, fixed for 1.0.0). Each one measured on the board, unfixed against
    # fixed. The list is not "the files ADR-081 padded": that guess named three unaffected models and
    # missed most of these. The card tells the reader the switch that avoids it on those releases.
    vc4_fuse_off: List[str] = field(default_factory=list)
    # Markdown appended after the usage code block, for a model whose API needs more than the shared
    # per-task snippet can say. Supertonic is the case it exists for: its GGUF embeds one voice and the
    # repo ships nine more as loose files, so "how do I use a different voice" is a real question that
    # only this model has. Bring your own fenced code block -- this lands as raw markdown, after the
    # snippet's fence has closed.
    usage_extra: Optional[str] = None
    # Extra bullets for the "Files" section, for a repo that ships more than the GGUF. Each string is
    # one bullet, markdown, without the leading "- ".
    extra_files: List[str] = field(default_factory=list)
    # Several precisions of one model in ONE repo, as `(quantize type, Files-list note)` pairs: each is
    # exported to `<slug>-<type>.gguf` (`--quantize <type>`; "F32" is the unquantized export) and the
    # first is the one the usage snippet loads. Empty for the usual one-GGUF repo, `<slug>.gguf`. A
    # repo with several files needs `from_pretrained(repo, filename)` -- loom-py refuses to choose --
    # so a snippet that serves such a card names `{gguf}`. The notes are MEASURED numbers and carry
    # their source in the catalogue entry's comment.
    variants: List[Tuple[str, str]] = field(default_factory=list)
    # Several MODELS in one repo, as `(checkpoint subdirectory, GGUF file name, Files-list note)`: each
    # is exported from `checkpoint / subdirectory` to its own file, and the first is the one the usage
    # snippet loads. For a family whose upstream ships one package per voice (sanoTTS: 28 voices, each
    # its own weights) -- not precisions of one model, which is `variants`. The two never combine.
    packages: List[Tuple[str, str, str]] = field(default_factory=list)
    # Files copied into the repo beside the GGUFs, as `(path in the repo, source)`; a relative source is
    # under `--models-root`. For data a card's usage needs from the same repo (a lexicon, its licence).
    copied_files: List[Tuple[str, str]] = field(default_factory=list)


# The 19 models the exporter can produce today (BACKLOG.md's implementation-sequence table, P4/P5).
# Per-model invocations are [[loom-engine-model-sweep-recipe]]; license/language were read off each
# checkpoint's own upstream README.md (see this repo's `/home/flavio/Dev/models/*/README.md` where one
# was downloaded alongside the weights) or, where the checkpoint itself carries no README, off the
# upstream HF repo directly.
# The lexicon every Vocetta2 repo ships for the text door: sanoTTS's misaki file (us_gold over us_silver,
# each word's default reading), the dictionaries Vocetta2's own front end bundles too.
_VOCETTA2_LEXICON = [("lexicons/en_US-misaki.tsv", "sanotts-lexicons/en_US-misaki.tsv"),
                     ("lexicons/LICENSE.misaki", "sanotts-lexicons/LICENSE.misaki")]
_VOCETTA2_EXTRA_FILES = [
    "`lexicons/en_US-misaki.tsv` -- [hexgrad/misaki](https://github.com/hexgrad/misaki)'s US English "
    "pronunciation dictionaries (`us_gold.json` over `us_silver.json`, each word's default reading, the "
    "same dictionaries upstream's front end uses), Apache-2.0 (`lexicons/LICENSE.misaki`), as "
    "`word<TAB>ipa` -- the shape `loom.phonemizers.set_lexicon` reads.",
]


# The lexicon the generic phoneme-input TTS cards ship for their text door (Kokoro, Matcha, StyleTTS2,
# Piper): open-dict-data/ipa-dict's en_UK.txt at commit 360a943 (MIT), its IPA unwrapped from the slashes
# and each entry cut to its first variant -- both of which the loader would otherwise reject -- by
#     sed 's:/::g; s/\t\([^,]*\),.*/\t\1/' en_UK.txt > en_UK.tsv
_IPA_DICT_LEXICON = [("lexicons/en_UK.tsv", "ipa-dict-lexicons/en_UK.tsv"),
                     ("lexicons/LICENSE.ipa-dict", "ipa-dict-lexicons/LICENSE.ipa-dict")]
_IPA_DICT_EXTRA_FILES = [
    "`lexicons/en_UK.tsv` -- [open-dict-data/ipa-dict](https://github.com/open-dict-data/ipa-dict)'s "
    "British English wordlist (`data/en_UK.txt`, commit `360a943`, 65,119 words with stress), its IPA "
    "taken out of the slashes and each word cut to its first reading, as `word<TAB>ipa` -- the shape "
    "`loom.phonemizers.set_lexicon` reads. MIT (`lexicons/LICENSE.ipa-dict`).",
]


def _vocetta2_limitations(upstream_wer: str, door_wer: str) -> str:
    return (
        "**The text door is not upstream's front end.** Through `text2speech.infer(text)` with the bundled "
        f"lexicon, this model scored {door_wer} word error rate on 30 LibriSpeech sentences (Whisper small) "
        f"against {upstream_wer} with upstream's own G2P (dictionaries plus a neural fallback for unknown "
        "words). Without the lexicon, English is far worse. For upstream's quality, phonemize with "
        "upstream's `microtts.g2p` and pass `phonemes=`.\n\n"
        "**At most 207 phoneme symbols per call** (upstream's own limit, BOS and EOS included); split "
        "longer text at its sentences. English only, one voice.\n\n"
        "**Upstream's 2400-frame cut is not reproduced.** Upstream truncates the spectrogram at 2400 frames "
        "(25.6 s); this export synthesises every frame the durations ask for. Below 2400 frames, which "
        "upstream's own durations essentially always are, the audio is upstream's.\n\n"
        "The decoder is fed zero noise by default, as upstream renders it. `noise_scale=` (with `seed=`) "
        "adds Gaussian noise, which upstream measured as worse on every metric; `length_scale=` slows or "
        "speeds the speech."
    )


def _vocetta2_q8(size: str, what: str, q8_wer: str, f32_wer: str) -> str:
    return (
        f"{size}: {what}. Whisper's word error rate on 60 syntheses is {q8_wer} against F32's {f32_wer}. "
        "On a Pi Zero it runs at F32's "
        "speed and on a Pi 4 slower, and its peak memory is 1-4 MB below F32's 57-58 MB, nearly all of which "
        "is the runtime: a smaller download rather than a faster or leaner model."
    )


def upstream_package(module: str, env: str, src: str = "") -> Callable[[], Optional[str]]:
    """`export_requires` for a card whose export imports upstream's own model code (`module`), found on
    sys.path or in the clone `env` names (its `src`, or its root). OmniVoice and tiny-voca: neither is a
    pip install the export venvs carry."""
    def check() -> Optional[str]:
        import importlib.util
        import os

        repo = os.environ.get(env)
        if repo and (Path(repo) / src / module).is_dir():
            return None
        if importlib.util.find_spec(module) is not None:
            return None
        return f"no `{module}` package: set {env} to a clone of its repository"
    return check


def paradee_scripts() -> Optional[str]:
    """`export_requires` for Paradee: upstream's training scripts (a clone `LOOM_PARADEE_REPO` names) and the
    `kokoro` package they build their modules from."""
    import importlib.util
    import os

    from loom_exporter.paradee_export import DEFAULT_REPO

    repo = Path(os.environ.get("LOOM_PARADEE_REPO", DEFAULT_REPO))
    if not (repo / "training" / "scripts" / "student.py").is_file():
        return f"no Paradee training scripts under {repo}: set LOOM_PARADEE_REPO to a clone of its repository"
    if importlib.util.find_spec("kokoro") is None:
        return "no `kokoro` package (pip install kokoro): Paradee's modules are Kokoro's"
    return None


def pocket_tts_reference(minimum: str, maximum: Optional[str] = None) -> Callable[[], Optional[str]]:
    """`export_requires` for a Pocket-TTS card: the reference checkout `LOOM_POCKET_TTS_REPO` names
    (default the v3.2.0 clone) must have a version in [minimum, maximum]."""
    def check() -> Optional[str]:
        from packaging.version import Version
        from loom_exporter.pocket_tts_export import POCKET_TTS_REPO

        pyproject = Path(POCKET_TTS_REPO) / "pyproject.toml"
        if not pyproject.is_file():
            return f"no pocket-tts reference at {POCKET_TTS_REPO} (LOOM_POCKET_TTS_REPO)"
        found = next((line.split("=", 1)[1].strip().strip('"') for line in pyproject.read_text().splitlines()
                      if line.startswith("version")), "0")
        if Version(found) < Version(minimum) or (maximum and Version(found) > Version(maximum)):
            want = f"{minimum}" if maximum == minimum else f">= {minimum}" + (f", <= {maximum}" if maximum else "")
            return (f"needs pocket-tts {want} as its reference, and LOOM_POCKET_TTS_REPO={POCKET_TTS_REPO} "
                    f"is {found}; run it in its own invocation with the right one")
        return None
    return check


# The 27 predefined voices of the 2026-10 voice packs, with each recording's licence as
# `loom_exporter.pocket_tts_voices` stamps it (by the source folder, per `kyutai/tts-voices`' README).
# `daan` (CML-TTS Dutch) is new with these packs and its clip has no licence of its own: shipped marked
# "not stated", as juergen and rafael already are (the user's call, 2026-10-23).
POCKET_TTS_2026_10_VOICES = [
    ("alba", "CC-BY-4.0"), ("anna", "CC-BY-4.0"), ("azelma", "CC-BY-4.0"), ("bill_boerst", "CC0-1.0"),
    ("caro_davy", "CC0-1.0"), ("charles", "CC-BY-4.0"), ("cosette", "**CC-BY-NC-4.0 (non-commercial)**"),
    ("daan", "not stated by Kyutai"), ("eponine", "CC-BY-4.0"), ("estelle", "CC0-1.0"), ("eve", "CC-BY-4.0"),
    ("fantine", "CC-BY-4.0"), ("george", "CC-BY-4.0"), ("giovanni", "CC0-1.0"), ("jane", "CC-BY-4.0"),
    ("javert", "CC0-1.0"), ("jean", "**CC-BY-NC-4.0 (non-commercial)**"), ("juergen", "not stated by Kyutai"),
    ("lola", "CC0-1.0"), ("marius", "CC0-1.0"), ("mary", "CC-BY-4.0"), ("michael", "CC-BY-4.0"),
    ("paul", "CC-BY-4.0"), ("peter_yearsley", "CC0-1.0"), ("rafael", "not stated by Kyutai"),
    ("stuart_bell", "CC0-1.0"), ("vera", "CC-BY-4.0"),
]

# Measured per model (2026-10-23). WER: whisper-small over 20 Harvard sentences x seeds 1-3 (x86,
# loom-py-rt 1.0.0rc18; the full model's bar: Q8_0_PC <= F32 + 1 pp). Pi Zero W: rc18 armv6 wheel, the
# full model's equal-work call (60 frames = 4.8 s of speech, EOS disarmed, alba), median of 3 first calls
# with the arms flipped per round -- loom.cpp README's Pi Zero table.
POCKET_TTS_SMALL = {
    "18m": dict(lm="15.6M", decoder="2.6M", f32_mb=77, q8_mb=31, wer_f32=0.0127, wer_q8=0.0105,
                zero_f32=67.0, zero_q8=58.9),
    "7m": dict(lm="4.2M", decoder="2.6M", f32_mb=29, q8_mb=11, wer_f32=0.0084, wer_q8=0.0105,
               zero_f32=46.6, zero_q8=45.2),
    "2m": dict(lm="0.9M", decoder="1.0M", f32_mb=8.5, q8_mb=4.2, wer_f32=0.0274, wer_q8=0.0232,
               zero_f32=19.1, zero_q8=19.6),
}


def _voice_table(voices) -> str:
    half = (len(voices) + 1) // 2
    rows = ["| voice | licence of the recording | voice | licence of the recording |", "|---|---|---|---|"]
    for i in range(half):
        left = voices[i]
        right = voices[half + i] if half + i < len(voices) else None
        name = f"`{left[0]}` (built in)" if left[0] == "alba" else f"`{left[0]}`"
        rows.append(f"| {name} | {left[1]} | " + (f"`{right[0]}` | {right[1]} |" if right else "| |"))
    return "\n".join(rows)


def pocket_tts_small_card(size: str) -> "ModelCard":
    """One of Kyutai's distilled English models (`english_<size>_refl_2026-10`, loom.cpp ADR-084): its
    own repo, F32 and Q8_0_PC, and its own 27 voice files -- a voice is these weights' state, so the
    packs of the other sizes and of the full model do not fit it."""
    m = POCKET_TTS_SMALL[size]
    label = size.upper()
    n_voices = len(POCKET_TTS_2026_10_VOICES)
    wer = (f"Word error rate under whisper-small {m['wer_q8']:.2%} against F32's {m['wer_f32']:.2%} "
           f"(60 syntheses: 20 Harvard sentences, 3 seeds). " if m["wer_q8"] is not None else "")
    return ModelCard(
        slug=f"pocket-tts-{size}", checkpoint=Path(f"pocket-tts/languages/english_{size}_refl_2026-10"),
        export_task="text-to-speech", export_model="pocket-tts", task_type="text-to-speech",
        takes_text=True, snippet="text-to-speech-with-vocab-variants",
        export_requires=pocket_tts_reference("4.0.1"),
        base_repo="kyutai/pocket-tts", license_id="cc-by-4.0",
        source_url="https://github.com/kyutai-labs/pocket-tts",
        source_name=f"Pocket TTS (English {label}, 2026-10, reward fine-tuned)",
        language=["en"],
        # Declared by the export (`pocket_tts_export.SAMPLE_RATE`), restated here like the full model's.
        sample_rate=24000,
        title=f"Pocket TTS {label} (English)",
        summary=f"Kyutai's distilled Pocket TTS (English, {label}, reward fine-tuned, 2026-10 release), "
                f"exported for loom.cpp: a {m['lm']}-parameter flow language model over Mimi codec "
                f"latents and a {m['decoder']}-parameter decoder, in two precisions. Encodes text itself "
                f"and has a built-in voice.",
        variants=[
            ("F32", f"full precision, {m['f32_mb']} MB: the parameters unmodified, the file verified "
                    f"against the reference (see Known limitations). A Raspberry Pi Zero takes "
                    f"{m['zero_f32']:.1f} s for 4.8 s of speech."),
            ("Q8_0_PC", f"{m['q8_mb']} MB. The projection weights in int8 with one scale per output "
                        f"channel (`--quantize Q8_0_PC`), which a Raspberry Pi Zero's int8 kernels read "
                        f"directly. {wer}A Pi Zero takes {m['zero_q8']:.1f} s for 4.8 s of speech. The "
                        f"voice files fit both files."),
        ],
        usage_extra=f"""### Choosing a voice

The file carries one voice, `alba`, and uses it when you name none. The other {n_voices - 1} of Kyutai's
voices ship in this repo as voice files under `voices/`, and a name is enough -- it is fetched from this
repo the first time:

```python
print(model.voices)                          # the built-in one first, then the voice files

audio = model.text2speech.infer("Hello there.", voice="marius")
audio.save("marius.wav")
```

A voice file is the model's own state after hearing the speaker, stamped with a fingerprint of these
weights, so it only fits this model: the voice files of the other Pocket TTS sizes and of the full
model are refused here, and these are refused there. `voice=` also takes a path to a voice file of your
own.

{_voice_table(POCKET_TTS_2026_10_VOICES)}

Licences are per [`kyutai/tts-voices`](https://huggingface.co/kyutai/tts-voices)' README, by the
dataset each recording comes from; every file also records its own (`loom.voice.license`,
`loom.voice.origin`). CC-BY voices need attribution to their source dataset or speaker. `daan` is a
Dutch speaker (CML-TTS) whose clip ships with no licence of its own.""",
        extra_files=[
            f"`voices/*.gguf` -- Kyutai's other predefined voices for this model as loom voice files, "
            f"converted unchanged from `kyutai/pocket-tts`'s `languages/english_{size}_refl_2026-10/"
            f"embeddings/` by `loom_exporter.pocket_tts_voices`. Only needed to pick a voice other than "
            f"`alba`.",
        ],
        limitations=
            "**Kyutai's use restrictions apply.** The upstream release prohibits, among other things, "
            "voice impersonation or cloning without explicit and lawful consent, and presenting "
            "generated audio as a genuine recording of a real person. They travel with the weights.\n\n"
            f"**A distilled model.** It is Kyutai's {label} distillation of Pocket TTS, reward "
            "fine-tuned, and trades quality for size against the full model "
            "([`pocket-tts-loom`](https://huggingface.co/loom-ai-org/pocket-tts-loom)).\n\n"
            f"**One voice is built in (`alba`); the other {n_voices - 1} are voice files** under "
            "`voices/`, selected with `voice=` (see above). Each voice's licence is its RECORDING's, not "
            "the model's -- two are non-commercial and three are not stated -- and the table above lists "
            "them. Cloning a voice from a recording needs the Mimi encoder, which this export does not "
            "carry.\n\n"
            "**Sampled by default**, at the checkpoint's own temperature (0.3), so two calls differ; "
            "pass `seed` to reproduce one. The F32 file is verified against the reference with its random "
            "draws pinned, step for step.\n\n"
            "**Long text is split, as the reference splits it**: into sentence chunks of at most 50 "
            "tokens, each generated separately from the same voice and joined, each chunk's first 5 ms "
            "faded in as the reference does.\n\n"
            "**English only.**",
    )


_ETTIN_KINDS = {
    "encoder": ("Encoder", "a ModernBERT encoder trained as a masked language model"),
    "enc-from-dec": ("Encoder from Decoder",
                     "the Ettin decoder of this size trained further as a masked language model"),
    "decoder": ("Decoder", "ModernBERT's architecture trained as a causal language model"),
}


def _ettin_card(kind: str, size: str) -> ModelCard:
    label, what = _ETTIN_KINDS[kind]
    decoder = kind == "decoder"
    params = size.upper()
    common = (
        "A base model, English only, trained on upstream's open 2-trillion-token mixture. It has not been tuned to "
        "follow instructions, and it will state wrong things with confidence, the small sizes most of all."
    )
    return ModelCard(
        slug=f"ettin-{kind}-{size}", checkpoint=Path(f"ettin/ettin-{kind}-{size}"),
        task_type="text-generation" if decoder else "fill-mask",
        base_repo=f"jhu-clsp/ettin-{kind}-{size}", license_id="mit", language=["en"],
        title=f"Ettin {label} {params}",
        summary=f"JHU CLSP's Ettin {label} {params}: {what}. Exported for loom.cpp."
                + ("" if decoder else " It fills `[MASK]`s and gives one embedding per token."),
        limitations=common + (
            " It continues a prompt; there is no chat template.\n\nThis export holds 4096 tokens of prompt and "
            "answer together. The checkpoint was trained to 7999."
            if decoder else
            (
                "\n\n**These checkpoints predict a masked word one position early.** They were decoders first and "
                "kept the one-token offset: the word for a `[MASK]` is predicted at the token before it, and the "
                "mask's own position predicts the word after. This file reads the right one. transformers' "
                "`fill-mask` pipeline reads at the mask, and answers \".\" for the sentence above."
                if kind == "enc-from-dec" else "")
            + "\n\nEach `[MASK]` is filled on its own: with two in one text, the best word for each may not fit "
            "together. The embeddings are a base encoder's features, meant as input to a head you train. They are "
            "not tuned for search or similarity.\n\nA text can be up to 7999 tokens, and the memory needed grows "
            "with the square of its length."
        ),
    )


CATALOG = [
    ModelCard(
        slug="qwen3-0.6b-base", checkpoint=Path("qwen3-0.6b-base"),
        task_type="text-generation",
        base_repo="Qwen/Qwen3-0.6B-Base", license_id="apache-2.0",
        language=[], language_note="pre-trained on 119 languages and dialects; upstream publishes no per-language tag list",
        title="Qwen3-0.6B-Base", summary="Qwen3 0.6B base causal LM, exported for loom.cpp.",
    ),
    ModelCard(
        slug="lfm2-350m-monolithic", checkpoint=Path("lfm2-350m"),
        export_task="text-generation", export_model="lfm2-monolithic", task_type="text-generation",
        chat=True,
        base_repo="LiquidAI/LFM2-350M", license_id="other",
        license_name="LFM Open License v1.0", license_url="https://huggingface.co/LiquidAI/LFM2-350M/blob/main/LICENSE",
        language=["en", "ar", "zh", "fr", "de", "ja", "ko", "es"],
        title="LFM2-350M (monolithic export)",
        summary="Liquid AI's LFM2-350M hybrid conv/attention LM, exported as a single fused graph.",
    ),
    ModelCard(
        slug="lfm2-350m-modular", checkpoint=Path("lfm2-350m"),
        export_task="text-generation", export_model="lfm2-modular", task_type="text-generation",
        chat=True,
        base_repo="LiquidAI/LFM2-350M", license_id="other",
        license_name="LFM Open License v1.0", license_url="https://huggingface.co/LiquidAI/LFM2-350M/blob/main/LICENSE",
        language=["en", "ar", "zh", "fr", "de", "ja", "ko", "es"],
        title="LFM2-350M (modular export)",
        summary="Liquid AI's LFM2-350M hybrid conv/attention LM, exported as per-layer topologies.",
    ),
    ModelCard(
        slug="smollm2-360m-instruct", checkpoint=Path("smollm2-360m-it"),
        task_type="text-generation",
        chat=True,
        base_repo="HuggingFaceTB/SmolLM2-360M-Instruct", license_id="apache-2.0", language=["en"],
        title="SmolLM2-360M-Instruct", summary="HuggingFaceTB's SmolLM2 360M instruct-tuned LM, exported for loom.cpp.",
    ),
    ModelCard(
        slug="gemma-3-270m-it", checkpoint=Path("gemma-3-270m-it"),
        task_type="text-generation",
        chat=True,
        base_repo="google/gemma-3-270m-it", license_id="other",
        license_name="Gemma license", license_url="https://ai.google.dev/gemma/terms",
        language=[], language_note="trained on 140+ languages per the upstream model card; no ISO tag list published",
        title="Gemma 3 270M IT", summary="Google's Gemma 3 270M instruction-tuned LM, exported for loom.cpp.",
    ),
    # The Ettin suite (jhu-clsp, MIT): ModernBERT trained as encoder and as decoder on the same data, six
    # sizes of each, plus the encoders made from the decoders. One tokenizer and one recipe, so the cards
    # differ in the size and in which of the three a file is.
    *(_ettin_card(kind, size) for kind in ("encoder", "enc-from-dec", "decoder")
      for size in ("17m", "32m", "68m", "150m", "400m", "1b")),
    ModelCard(
        slug="whisper-small", checkpoint=Path("whisper-small"),
        task_type="automatic-speech-recognition",
        # The only windowed ASR export here (`loom.n_samples` = 480000), so the only one whose decode
        # has a prompt for a language token to go in. Verified against the file, not assumed from the
        # 99 language tags below -- parakeet-tdt is multilingual too and takes no language argument.
        selects_language=True,
        base_repo="openai/whisper-small", license_id="apache-2.0",
        language=["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar",
                  "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu",
                  "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa",
                  "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn",
                  "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
                  "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
                  "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"],
        title="Whisper Small", summary="OpenAI's Whisper small encoder-decoder ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="conformer-ctc-small", checkpoint=Path("conformer-ctc-small/stt_en_conformer_ctc_small.nemo"),
        export_task="automatic-speech-recognition", export_model="conformer-ctc",
        task_type="automatic-speech-recognition",
        base_repo="nvidia/stt_en_conformer_ctc_small", license_id="cc-by-4.0", language=["en"],
        title="Conformer-CTC Small (en)", summary="NVIDIA NeMo's small Conformer-CTC English ASR model, exported for loom.cpp.",
    ),
    # The only Citrinet on the Hub (the 256/512 variants are NGC-only). Same template and driver as
    # Conformer-CTC; what differs is the encoder, 1-D Jasper blocks with squeeze-excite, which
    # `nemo_asr_export.prepare_conv_asr_encoder_for_trace` makes traceable.
    ModelCard(
        slug="citrinet-1024", checkpoint=Path("stt-en-citrinet-1024-gamma-0.25/stt_en_citrinet_1024_gamma_0_25.nemo"),
        export_task="automatic-speech-recognition", export_model="citrinet",
        task_type="automatic-speech-recognition",
        base_repo="nvidia/stt_en_citrinet_1024_gamma_0_25", license_id="cc-by-4.0", language=["en"],
        title="Citrinet-1024 (en)", summary="NVIDIA NeMo's Citrinet-1024 English CTC ASR model, exported for loom.cpp.",
    ),
    # The same leaf at a tenth of the size (10M parameters), for the boards Citrinet-1024 is too slow
    # on (the user, 2026-10-10: Moonshine tiny is ~7x slower than real time on a Pi Zero). Trained on
    # LibriSpeech only, with NeMo's oldest tokenizer: WordPiece (`tokenizer.type: wpe`).
    # Measured 2026-10-10 on hf-internal-testing/librispeech_asr_dummy (73 utterances): F32 CTC ids
    # identical to NeMo's own forward on 73/73 (log-probs max |d| 7.9e-5 on jfk), Q8_0 70/73; WER
    # (upper-cased, punctuation dropped) 9.39% for both, decoded by the checkpoint's vocab.txt. F16 is
    # not shipped: 4.5x slower than F32 on the Pi Zero. Pi Zero W (ARMv6, 1 core, rc16 wheel): jfk
    # 11.0 s took 64.0 s at F32 (peak RSS 96 MB) and 37.5 s at Q8_0 (71 MB); 29.4 s of LibriSpeech took
    # 172.8 s and 97.7 s.
    ModelCard(
        slug="citrinet-256-ls", checkpoint=Path("stt-en-citrinet-256-ls/stt_en_citrinet_256_ls.nemo"),
        export_task="automatic-speech-recognition", export_model="citrinet",
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-variants",
        base_repo="nvidia/stt_en_citrinet_256_ls", license_id="cc-by-4.0", language=["en"],
        title="Citrinet-256 LibriSpeech (en)",
        summary="NVIDIA NeMo's Citrinet-256 (10M) English CTC speech recognizer, trained on LibriSpeech, "
                "exported for loom.cpp in two precisions.",
        variants=[
            ("F32", "full precision, 40 MB. Token for token NeMo's own CTC output on all 73 test clips."),
            ("Q8_0", "13 MB. The same word error rate as F32 on the same clips (9.39%); 70 of 73 "
                     "transcripts are token-identical. About 1.7 times faster than F32 on a Raspberry "
                     "Pi Zero (jfk.wav's 11 s in 37 s rather than 64 s, 71 MB peak rather than 96 MB)."),
        ],
        limitations=(
            "**Needs loom 1.0.0-rc17 or later.** Its vocabulary is WordPiece (NeMo's `wpe` tokenizer), "
            "which `transcribe` decodes from rc17 on; an older engine refuses the file with an "
            "unsupported-tokenizer error. `model.infer(...)` returns the token ids on any version.\n\n"
            "Trained on LibriSpeech only: read English audiobooks. Expect more errors on conversational, "
            "accented or noisy speech than a model trained on more data, such as `citrinet-1024-loom`. "
            "The transcript is lowercase with no punctuation, and an apostrophe stands apart from its "
            "word (`frederick ' s`), as the model's tokenizer splits it."
        ),
    ),
    # Family 4 (P5): CNN + transformer + CTC. `export_model="hf-ctc-asr"` is the one generic
    # recognizer, so both leaves name it -- which is the family's whole claim about itself.
    #
    # omniASR-CTC-300M-v2 is deliberately NOT here. It is exported and verified against `transformers`
    # (max |d| 5.45e-04, 549/549 argmax) and it is not shippable: the checkpoint is scale-sensitive and
    # its own documented processor path, which normalizes, transcribes garbage for English speech. loom
    # reproduces that exactly, which is the right behaviour and not a model to publish. See Epic-03 §2.
    ModelCard(
        slug="hubert-large-ls960-ft", checkpoint=Path("hubert-large-ls960-ft"),
        export_task="automatic-speech-recognition", export_model="hf-ctc-asr",
        task_type="automatic-speech-recognition",
        base_repo="facebook/hubert-large-ls960-ft", license_id="apache-2.0", language=["en"],
        title="HuBERT Large (LS960 fine-tuned)",
        summary="Meta's HuBERT Large English CTC ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="data2vec-audio-base-960h", checkpoint=Path("data2vec-audio-base-960h"),
        export_task="automatic-speech-recognition", export_model="hf-ctc-asr",
        task_type="automatic-speech-recognition",
        base_repo="facebook/data2vec-audio-base-960h", license_id="apache-2.0", language=["en"],
        title="data2vec-audio Base (960h)",
        summary="Meta's data2vec-audio Base English CTC ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="sensevoice-small", checkpoint=Path("sensevoice-small"),
        export_task="automatic-speech-recognition", export_model="funasr-sensevoice",
        task_type="automatic-speech-recognition",
        base_repo="FunAudioLLM/SenseVoiceSmall",
        # `license: other` with a named link is exactly what the upstream card declares; FunASR's
        # MODEL_LICENSE is not an SPDX id, so it goes in the two "other" fields rather than being
        # approximated by a permissive tag that upstream did not choose.
        license_id="other", license_name="model-license",
        license_url="https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE",
        # Upstream also lists "multilingual", which is not an ISO-639 code and which HF rejects.
        language=["zh", "en", "ja", "ko", "yue"],
        # `speech2text.infer(language=...)` does NOT reach this model. It picks a language through a
        # four-row PROMPT prepended to its features (`prompt_ids`), not through a decoder token, so the
        # canonical argument has nothing to bind to and the engine warns rather than acting. The card
        # documents the prompt instead -- see loom.cpp ADR-035 on why the ids are published under
        # `sanm.` rather than Whisper's `asr.language_ids`.
        selects_language=False,
        title="SenseVoice Small",
        summary="Alibaba's SenseVoice Small multilingual ASR model (Chinese, English, Japanese, "
                "Korean, Cantonese), exported for loom.cpp.",
    ),
    ModelCard(
        slug="paraformer-zh", checkpoint=Path("paraformer-zh"),
        export_task="automatic-speech-recognition", export_model="funasr-paraformer",
        task_type="automatic-speech-recognition",
        base_repo="funasr/paraformer-zh", license_id="apache-2.0", language=["zh", "en"],
        selects_language=False,
        title="Paraformer-large (Chinese/English)",
        summary="Alibaba's Paraformer-large non-autoregressive ASR model, exported for loom.cpp.",
    ),
    # FastConformer + transformer decoder; transcribes AND translates. Its own snippet because the
    # multilingual one says "omit language= to detect it", and canary2 has no detection: the source
    # defaults to English, and the language WRITTEN is its own argument (ADR-061), defaulting to English.
    ModelCard(
        slug="canary-1b-v2", checkpoint=Path("canary-1b-v2/canary-1b-v2.nemo"),
        export_task="automatic-speech-recognition", export_model="canary",
        task_type="automatic-speech-recognition", selects_language=True,
        base_repo="nvidia/canary-1b-v2", license_id="cc-by-4.0",
        language=["bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv",
                  "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"],
        title="Canary 1B v2", summary="NVIDIA NeMo's Canary 1B v2 speech recognition and translation model (25 languages), exported for loom.cpp.",
        snippet="automatic-speech-recognition-canary",
        limitations=(
            "**Long audio needs loom 1.0.0-rc14 or later.** The model was trained on clips of up to "
            "40 s. Past that, this file tells loom to do what NeMo's own `transcribe()` does: cut the "
            "audio into overlapping 30-40 s windows, decode each, and stitch the transcripts where they "
            "overlap. On 1.0.0-rc13 and earlier a long clip is decoded in one pass, which degrades fast "
            "-- on 79 s of LibriSpeech it returned 116 of 181 words.\n\n"
            "No timestamps: NeMo gets them from a second (CTC) model inside the `.nemo`, which is not "
            "exported. `segments` is one span covering the whole clip."
        ),
    ),
    ModelCard(
        slug="kyutai-stt-1b-en-fr", checkpoint=Path("kyutai-stt-1b-en-fr"),
        export_task="automatic-speech-recognition", export_model="kyutai-stt",
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-24khz",
        base_repo="kyutai/stt-1b-en_fr", license_id="cc-by-4.0", language=["en", "fr"],
        title="Kyutai STT 1B (English, French)",
        summary="Kyutai's streaming speech-to-text model (1B, English and French), exported for loom.cpp: "
                "the Mimi codec's encoder and a 16-layer language model reading 12.5 codec frames a second.",
        limitations=(
            "**Takes 24 kHz audio**, the Mimi codec's rate, which the file declares "
            "(`model.contract[\"sample_rate\"]`). Resample to it before calling: loom does not.\n\n"
            "**Run as Kyutai's own `moshi` runs it, not as the transformers port does.** The "
            "`kyutai/stt-1b-en_fr-trfs` conversion re-encodes the first audio frame and windows the language "
            "model at 375 positions where this checkpoint was trained with 750, so its transcripts can differ "
            "from these. This file reproduces `moshi`'s `run_inference`: the same codes on every frame, and "
            "the same text ids, step for step.\n\n"
            "**Any length, in fixed memory.** The language model attends to the last 750 frames (60 s) "
            "through a ring cache, and the codec encodes in chunks, so a long recording costs time, not "
            "memory. Needs loom 1.0.0-rc14 or later (the ring cache).\n\n"
            "**The transcript arrives 0.5 s behind the audio** by design (the model's text delay), which is "
            "why 1.5 s of silence is appended before decoding; a word spoken in the final half second is "
            "still transcribed. No timestamps: `segments` is one span covering the whole clip."
        ),
    ),
    ModelCard(
        slug="lfm2.5-audio-1.5b-asr", checkpoint=Path("lfm2.5-audio-1.5b"),
        export_task="automatic-speech-recognition", export_model="lfm2.5-audio",
        task_type="automatic-speech-recognition",
        base_repo="LiquidAI/LFM2.5-Audio-1.5B", license_id="other",
        license_name="LFM Open License v1.0",
        license_url="https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE",
        language=["en"],
        title="LFM2.5-Audio-1.5B (speech to text)",
        summary="Liquid AI's LFM2.5-Audio-1.5B as a speech recognizer, exported for loom.cpp: a FastConformer "
                "audio encoder feeding the LFM2.5-1.2B hybrid conv/attention language model.",
        limitations=(
            "**The speech-to-text door only.** LFM2.5-Audio also speaks (text to speech, and speech-to-speech "
            "chat); those need its audio-generating half, which is not in this file. It transcribes with the "
            "fixed system prompt the model card names for ASR, `Perform ASR.`, greedily, as liquid-audio's "
            "`generate_sequential` does: the same text ids, step for step.\n\n"
            "**Up to 280 seconds per call**, which is what its 4096-position cache holds alongside the "
            "transcript; split longer recordings. No timestamps: `segments` is one span covering the "
            "whole clip.\n\n"
            "**English.** The audio is taken at 16 kHz."
        ),
    ),
    ModelCard(
        slug="parakeet-tdt-0.6b", checkpoint=Path("parakeet_tdt_model/parakeet-tdt-0.6b-v3.nemo"),
        export_task="automatic-speech-recognition", export_model="parakeet-tdt",
        task_type="automatic-speech-recognition",
        base_repo="nvidia/parakeet-tdt-0.6b-v3", license_id="cc-by-4.0",
        language=["bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv",
                  "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"],
        title="Parakeet-TDT 0.6B v3", summary="NVIDIA NeMo's multilingual Parakeet-TDT 0.6B ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="parakeet-rnnt-0.6b", checkpoint=Path("parakeet_rnnt_model/parakeet-rnnt-0.6b.nemo"),
        export_task="automatic-speech-recognition", export_model="parakeet-rnnt",
        task_type="automatic-speech-recognition",
        base_repo="nvidia/parakeet-rnnt-0.6b", license_id="cc-by-4.0", language=["en"],
        title="Parakeet-RNNT 0.6B", summary="NVIDIA NeMo's Parakeet-RNNT 0.6B English ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="gigaam-v3-rnnt", checkpoint=Path("gigaam-v3"),
        export_task="automatic-speech-recognition", export_model="gigaam-rnnt",
        task_type="automatic-speech-recognition",
        base_repo="ai-sage/GigaAM-v3", license_id="mit", language=["ru", "en"],
        title="GigaAM-v3 RNNT", summary="Sber's GigaAM-v3 Conformer RNNT Russian/English ASR model, exported for loom.cpp.",
    ),
    ModelCard(
        slug="qwen3-asr-0.6b", checkpoint=Path("qwen3-asr-0.6b-hf"), venv="ovos",
        task_type="automatic-speech-recognition",
        base_repo="Qwen/Qwen3-ASR-0.6B", license_id="apache-2.0",
        language=["zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi",
                  "ja", "tr", "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa", "el", "hu",
                  "mk", "ro"],
        language_note="exported from the `-hf` mirror of this repo (Transformers-native layout); see "
                       "[[reference-qwen3-asr-hf-checkpoint]]",
        title="Qwen3-ASR-0.6B", summary="Alibaba's Qwen3-ASR 0.6B multilingual ASR model, exported for loom.cpp.",
    ),
    # Qwen3-ASR-1.7B distilled into two LOOPED stacks (`oruk_loop_export`): one shared block per stack,
    # per-depth low-rank adapters, the vocabulary cut to 36,974 English tokens and REMAPPED to them.
    # Measured 2026-10-30 against the checkpoint's own modeling code (transformers 5.14.1, fp32, greedy,
    # 5.17's forced-English prompt): hf-internal-testing/librispeech_asr_dummy, 73 clips, F32 73/73
    # transcripts identical to it, WER (upper-cased, punctuation dropped) 5.13% for both; Q8_0 69/73,
    # 5.39%. 95 s of those clips concatenated (5 quiet-point pieces): F32 identical to the reference's
    # own chunked `transcribe`, WER 8.27%; Q8_0 one word apart, 7.87%. jfk.wav on the 4-core dev box
    # (loom.cpp main + the split, 4 threads): F32 22.8 s, peak RSS 1.35 GB; Q8_0 20.4 s, 669 MB. 95 s:
    # F32 259 s / 1.94 GB, Q8_0 223 s / 963 MB. rc19 refuses audio past the 1024-cell cache (~55 s)
    # with an error naming `loom.kv_cache_size`.
    ModelCard(
        slug="oruk-loop-153m", checkpoint=Path("oruk-loop-153M"), venv="ovos",
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-variants",
        base_repo="oruk/oruk-loop-153M", license_id="other",
        license_name="PolyForm Small Business 1.0.0 or PolyForm Noncommercial 1.0.0",
        license_url="https://huggingface.co/oruk/oruk-loop-153M/blob/main/LICENSE-WEIGHTS.md",
        language=["en"],
        title="oruk-loop-153M",
        summary="Oruk AI's oruk-loop-153M English speech recognizer -- Qwen3-ASR-1.7B distilled into one "
                "encoder block run 24 times and one decoder block run 28 times, each depth with its own "
                "low-rank adapter -- exported for loom.cpp with the loop kept, in two precisions.",
        variants=[
            ("F32", "full precision, 802 MB. On 73 LibriSpeech clips every transcript is the checkpoint's "
                    "own (its modeling code, greedy), word for word; WER 5.13%."),
            ("Q8_0", "243 MB. WER 5.39% on the same clips, 69 of 73 transcripts identical to F32; about "
                     "half the memory (669 MB peak on an 11 s clip, against 1.35 GB)."),
        ],
        copied_files=[("LICENSE-WEIGHTS.md", "oruk-loop-153M/LICENSE-WEIGHTS.md"),
                      ("NOTICE.md", "oruk-loop-153M/NOTICE.md")],
        extra_files=[
            "`LICENSE-WEIGHTS.md` -- the weights' license (PolyForm Small Business 1.0.0 or PolyForm "
            "Noncommercial 1.0.0, at your option), with Oruk AI's Required Notice. It travels with every "
            "copy of these files, converted or not.",
            "`NOTICE.md` -- the attribution to Qwen3-ASR-1.7B (Apache-2.0), which this model derives from.",
        ],
        limitations=(
            "**License: not for every commercial use.** The weights are free for personal, research, "
            "educational and other noncommercial use, and for any use by a small business (fewer than 100 "
            "people and under US$1M revenue); other commercial use needs a license from "
            "[Oruk AI](https://oruk.ai). These GGUFs are the same weights converted, under the same terms "
            "-- see `LICENSE-WEIGHTS.md`. Some of the training corpora carry non-commercial terms of their "
            "own; the upstream card lists them.\n\n"
            "**English only, with the language forced.** The prompt is the one the upstream card's numbers "
            "come from (`apply_transcription_request(language=\"English\")` in transformers 5.17): the "
            "answer is pre-filled with `language English`, so the model writes only the transcript. It "
            "takes no `language=` argument. The output keeps the teacher's casing and punctuation.\n\n"
            "**Long audio is cut the way the upstream `transcribe` cuts it** -- into pieces of at most 30 s, "
            "each ending in the quietest 100 ms of its last 5 s, decoded one at a time and joined with "
            "spaces; each piece may write `min(448, 10 per second + 24)` tokens. That needs loom "
            "1.0.0-rc20 or later (see Usage): the cache holds one piece, so an older engine, which "
            "decodes the clip in one pass, refuses one longer than about 55 s.\n\n"
            "**Small on disk, not in arithmetic.** Every frame still passes through 24 encoder and 28 "
            "decoder layers at the teacher's width, so it costs about what Qwen3-ASR-1.7B costs to run: "
            "on a 4-thread laptop-class CPU 11 s of speech took about 20 s. The files also hold 200M "
            "parameters rather than the upstream 153M: the token table, factorised in the checkpoint, is "
            "stored as the 36,974 rows it multiplies out to -- the rows the checkpoint itself computes "
            "when it loads -- and token ids are renumbered to those rows, so the file's vocabulary is "
            "the kept 36,974 tokens, not Qwen's 151,936. No timestamps: `segments` is one span covering "
            "the whole clip. Mono 16 kHz."
        ),
    ),
    ModelCard(
        slug="nemotron-3.5-asr-streaming-0.6b", checkpoint=Path("nemotron-3.5-asr-streaming-0.6b"),
        venv="ovos", task_type="automatic-speech-recognition", selects_language=True,
        snippet="automatic-speech-recognition-nemotron",
        base_repo="nvidia/nemotron-3.5-asr-streaming-0.6b", license_id="other",
        license_name="OpenMDW License 1.1", license_url="https://openmdw.ai/license/1-1/",
        language=["en", "es", "de", "fr", "it", "ar", "ja", "ko", "pt", "ru", "hi", "zh", "vi", "he",
                  "nl", "cs", "da", "pl", "no", "sv", "th", "tr", "bg", "el", "et", "fi", "hr", "hu",
                  "lt", "lv", "ro", "sk", "uk", "mt", "sl"],
        title="Nemotron 3.5 ASR Streaming 0.6B",
        summary="NVIDIA's Nemotron 3.5 ASR (0.6B): a cache-aware FastConformer encoder with an RNN-T "
                "decoder and language-ID prompting, 40 language-locale combinations in one checkpoint, "
                "exported for loom.cpp.",
        limitations=(
            "**`infer` is the whole clip in one pass; `stream()` is live.** The checkpoint is trained to "
            "stream in chunks with a cached encoder. `speech2text.infer` runs it the way `transformers`' "
            "offline `generate()` does: every frame at once, attending through the same chunked window "
            "(320 ms chunks, 4.5 s of left context), with `transformers`' own transcripts, token for "
            "token. `speech2text.stream()` runs the checkpoint's streaming mode (loom.cpp ADR-109): the "
            "encoder a few 320 ms chunks per call with its caches carried, the RNN-T decode's state "
            "carried; it ends on one call's ids, the last partial chunk included.\n\n"
            "**Cost grows with the clip.** Attention is computed over the whole clip, so on a 4-thread "
            "laptop-class CPU 11 s of speech took 4.8 s and 120 s took 82 s, peaking at 4.0 GB of "
            "memory, and memory grows faster than the clip does. There is no length cap (`transformers` "
            "stops at 400 s, its position table; this file computes positions instead), so split long "
            "audio at its pauses -- `silero-vad-loom` finds them.\n\n"
            "**Without `language`, the model identifies it** (`auto`, the checkpoint's own default). "
            "Naming it helps on short or ambiguous clips, but a WRONG name is worse than none: told "
            "that English speech is German, it returns an empty transcript. The model also writes a "
            "language tag such as `<en-US>` after each sentence; loom drops the tags from `text`, as "
            "`transformers`' `skip_special_tokens` does, which leaves a double space where each one was.\n\n"
            "No timestamps: `segments` is one span covering the whole clip. Mono 16 kHz."
        ),
    ),
    # Zipformer small (`zipformer_export`), non-streaming, transducer head. Measured 2026-11-05 on the rc20
    # wheel against the reference's own `AsrModel` + `greedy_search`, on librispeech_asr_dummy (73 clips, 481 s,
    # upper-cased with punctuation dropped): F32 token-identical on 73/73, WER 7.22% for both; Q8_0 63/73,
    # WER 7.39%. Upstream's 3.78% is LibriSpeech test-clean, a different set. 4 threads on the 4-core dev box:
    # 7.05x and 7.16x real time, peak RSS 0.97 and 0.90 GB. Repeated en.wav, F32: 30 s 4.5 s / 0.98 GB,
    # 60 s 9.8 s / 1.78 GB, 120 s 25.3 s / 3.37 GB (Q8_0 at 120 s: 25.7 s / 3.29 GB).
    # GPUs, rc20, same clips: F32 token-identical to the reference on 73/73 on all of them. Q8_0 identical on
    # 64/73 on Vulkan (WER 7.39%) and 65/73 on Metal and the M1 CPU (7.30%). Speed: Vega 3 (RADV) F32 3.81x,
    # Q8_0 6.44x, 60 s in 16.0 s. M1 Pro, 8 threads: Metal F32 13.3x, Q8_0 16.8x; CPU F32 27.1x, Q8_0 33.0x.
    # 120 s on the M1: Metal 7.3 s, CPU 4.7 s. CUDA not run: the workstation's GPU is on a training job.
    ModelCard(
        slug="zipformer-small", checkpoint=Path("zipformer-small"),
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-variants",
        base_repo="pkufool/zipformer-small", license_id="apache-2.0", language=["zh", "en"],
        title="Zipformer small",
        summary="Xiaomi's Next-gen Kaldi Zipformer (arXiv:2310.11230), small variant: a multi-rate transformer "
                "encoder with a stateless transducer, for Chinese and English, exported for loom.cpp in two "
                "precisions.",
        variants=[
            ("F32", "full precision, 140 MB. Token for token the reference's own greedy search on all 73 test "
                    "clips, on CPU, Vulkan and Metal alike, and its encoder output to about 3e-5."),
            ("Q8_0", "58 MB. WER 7.30% to 7.39% against 7.22% on the same clips, depending on the backend, with "
                     "63 to 65 of 73 transcripts identical to F32, the rest mostly a spelling apart. Barely "
                     "faster than F32 on an x86 CPU, about 1.2x on Apple silicon's CPU and Metal, and 1.7x on a "
                     "small Vulkan iGPU. At most 7% less CPU memory: attention's working memory is the same "
                     "size either way."),
        ],
        limitations=(
            "**The whole clip in one pass, not live streaming.** This is the non-streaming checkpoint. "
            "`zipformer-small-streaming-loom` is the streaming one, decoded in 640 ms chunks.\n\n"
            "**Cost grows faster than the clip.** The first stack attends over every 20 ms frame. On a "
            "4-thread laptop-class CPU, 16 s of speech took about 2.2 s; 60 s took 9.8 s and 1.8 GB; 120 s "
            "took 25 s and 3.4 GB. Split long audio at its pauses -- `silero-vad-loom` finds them.\n\n"
            "**On an M1 Pro, Metal is slower than the CPU** (13x real time against 27x at F32); it is here for "
            "when the CPU is busy. Vulkan on a small integrated GPU (Radeon Vega 3) runs 3.8x at F32 and 6.4x "
            "at Q8_0, against 7x on that machine's CPU. CUDA has not been run.\n\n"
            "**The transducer head only.** The checkpoint also has a CTC head, which upstream rates as "
            "less accurate (LibriSpeech test-clean 5.12% against 3.78%). It is not in these files.\n\n"
            "**Case and punctuation follow the training data.** One model covers both languages and several "
            "corpora, so English comes back mostly upper-case and unpunctuated, and sometimes in mixed case "
            "with punctuation. Normalise before comparing. The language is not selectable: `language=` "
            "does nothing here.\n\n"
            "No timestamps: `segments` is one span covering the whole clip. Mono 16 kHz."
        ),
    ),
    # Zipformer small STREAMING (`zipformer_streaming_export`), transducer head, chunk 32 / left 128 (640 ms), run
    # chunk by chunk behind the one-pass door (loom.cpp ADR-097). Measured 2026-11-08 on a loom.cpp main build
    # (1.0.0's ARGMAX) against upstream's released `jit_model-chunk-32-left-128.pt` run as `zipformer inference
    # --streaming 1` runs it, on librispeech_asr_dummy (73 clips, 481 s, upper-cased with punctuation dropped):
    # F32 token-identical on 73/73, WER 12.17% for both; Q8_0 46/73, WER 11.91%. Upstream's table rates this
    # checkpoint 8.15% on LibriSpeech test-clean (16 / 128), against 3.78% for the non-streaming small. 4 threads on
    # the 4-core dev box: F32 7.75x real time (RTF 0.129), Q8_0 7.80x (RTF 0.128); torch 2.8 running the jit file,
    # same clips, 3.91x (RTF 0.256), timed back to back with loom F32 at 7.66x (RTF 0.131): 1.96x. Repeated en.wav, F32: 60 s 7.3 s / 280 MB, 120 s 14.0 s / 373 MB, 400 s 46.5 s /
    # 785 MB, 8.2x to 8.6x (RTF 0.12) throughout (the memory growth is the whole-clip fbank and the waveform, not
    # the encoder). GPUs not run.
    ModelCard(
        slug="zipformer-small-streaming", checkpoint=Path("zipformer-small-streaming"),
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-variants",
        base_repo="pkufool/zipformer-small-streaming", license_id="apache-2.0", language=["zh", "en"],
        title="Zipformer small streaming",
        summary="Xiaomi's Next-gen Kaldi Zipformer (arXiv:2310.11230), small streaming variant: a chunk-causal "
                "multi-rate transformer encoder with a stateless transducer, for Chinese and English, exported "
                "for loom.cpp in two precisions and decoded in 640 ms chunks.",
        variants=[
            ("F32", "full precision, 143 MB. Token for token upstream's own streaming decode of its released "
                    "640 ms file on all 73 test clips, and its encoder output to about 1e-4."),
            ("Q8_0", "61 MB. WER 11.91% against 12.17% on the same clips, with 46 of 73 transcripts identical "
                     "to F32, the rest mostly a word apart. No faster than F32 on an x86 CPU, and 40% less "
                     "memory."),
        ],
        limitations=(
            "**Chunked, in one call or live.** loom runs upstream's streaming decode, 640 ms at a time "
            "with 2.56 s of attention to the left, so cost grows linearly with the clip and the encoder's "
            "memory does not grow at all. `speech2text.infer` takes the clip whole; `speech2text.stream()` "
            "takes it as it is recorded and gives the same transcript (loom.cpp ADR-098).\n\n"
            "**Less accurate than the non-streaming model.** Upstream rates it 8.15% on LibriSpeech "
            "test-clean against 3.78% for `zipformer-small`; on the 73 clips measured here, 12.17% against "
            "7.22%. Use `zipformer-small-loom` for finished recordings where latency does not matter.\n\n"
            "**One latency.** Upstream releases 320 ms, 640 ms and 1280 ms settings of the same weights; "
            "these files are the 640 ms one.\n\n"
            "**The front end still reads the whole clip.** About 1.5 MB of memory per second of audio at "
            "F32: 120 s took 14 s and 373 MB on a 4-thread laptop-class CPU, 400 s took 47 s and 785 MB "
            "(about 8.5x real time, RTF 0.12).\n\n"
            "**Case and punctuation follow the training data**, as in `zipformer-small`: English comes back "
            "mostly upper-case and unpunctuated. The language is not selectable: `language=` does nothing "
            "here. The GPUs have not been measured with this model.\n\n"
            "No timestamps: `segments` is one span covering the whole clip. Mono 16 kHz."
        ),
    ),
    # The unified offline/streaming FastConformer RNN-T (`nemotron_unified_export`), exported in OFFLINE mode
    # from its `.nemo` through NeMo 3.0 (the nemo3 venv). Measured 2026-10-30 against NeMo's own
    # `forward(..., prompt_indices=...)` + greedy decode (its `transcribe(target_lang=)` is broken in 3.0):
    # FLEURS test de/es/fr/pl, 15 clips each, and librispeech_asr_dummy (73), with the named language and
    # with `auto`: F32 transcripts identical on 73/73 LibriSpeech and 59/60 FLEURS (the one is NeMo's own
    # text spacing, "dix- sept", where SentencePiece and loom write "dix - sept" from the same ids); WER
    # equal to NeMo's in every row. F32 peak RSS 3.15 GB on FLEURS. Q8_0 (same runs): 71/73 and 53/60
    # identical, WER within 0.41 points of NeMo's per set, peak RSS 1.41 GB; on this x86 box Q8_0 was
    # slower than F32 (LibriSpeech, two passes: 450 s against 369 s).
    ModelCard(
        slug="nemotron-labs-unified-asr-0.6b", checkpoint=Path("nemotron-labs-unified-asr-0.6b/nemotron-labs-unified-asr-0.6b.nemo"),
        venv="nemo3", task_type="automatic-speech-recognition", selects_language=True,
        snippet="automatic-speech-recognition-language-variants",
        base_repo="nvidia/nemotron-labs-unified-asr-0.6b", license_id="other",
        license_name="OpenMDW License 1.1", license_url="https://openmdw.ai/license/1-1/",
        language=["bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt",
                  "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"],
        title="Nemotron-Labs-Unified-ASR 0.6B",
        summary="NVIDIA's Nemotron-Labs-Unified-ASR (0.6B): a FastConformer encoder with an RNN-T decoder and "
                "language-ID prompting for 25 European languages, with punctuation and capitalization, "
                "exported for loom.cpp in two precisions.",
        variants=[
            ("F32", "full precision, 2.5 GB. Token for token NeMo's own decode on 73 LibriSpeech and 60 "
                    "FLEURS clips (German, Spanish, French, Polish), with the language named and with `auto`."),
            ("Q8_0", "719 MB. Word error rates within 0.4 points of F32's on every set (LibriSpeech 3.91%, as F32; "
                     "FLEURS German 2.91%, Spanish 3.37%, French 10.00%, Polish 9.02%, language named), "
                     "and under half the memory: 1.4 GB peak against 3.2 GB. 71 of 73 LibriSpeech and "
                     "53 of 60 FLEURS transcripts are token-identical to NeMo's."),
        ],
        limitations=(
            "**Offline in `infer`, NeMo's buffered streaming in `stream()`.** The checkpoint is one model "
            "for offline and streaming recognition. `speech2text.infer` runs it offline -- the whole clip "
            "through the encoder at full context, as NeMo's offline inference does. `speech2text.stream()` "
            "runs NeMo's buffered streaming (loom.cpp ADR-110): the encoder over each buffer under the "
            "chunked mask, with 5.6 s of left context recomputed per chunk. It ends on NeMo's streamed "
            "ids, which need not be the offline transcript.\n\n"
            "**Name the language when you know it.** `language=` takes the checkpoint's own prompt names "
            "-- two-letter codes such as `\"de\"` or `\"pl\"`, and locales such as `\"de-DE\"` (all 118, "
            "`\"auto\"` included, are in `model.contract[\"asr_languages\"]`). Without it the model identifies the language "
            "itself (`auto`). The table also names languages outside the 25 it was trained on; asking "
            "for one of those is not a supported use.\n\n"
            "**Cost grows with the clip.** Attention is over the whole clip, so split long recordings at "
            "their pauses -- `silero-vad-loom` finds them. No timestamps: `segments` is one span covering "
            "the whole clip. Mono 16 kHz."
        ),
    ),
    *[ModelCard(
        slug=f"moonshine-streaming-{size}", checkpoint=Path(f"moonshine-streaming-{size}"), venv="ovos",
        task_type="automatic-speech-recognition",
        base_repo=f"moonshine-ai/moonshine-streaming-{size}", license_id="mit", language=["en"],
        title=f"Moonshine Streaming {size.capitalize()}",
        summary=f"Useful Sensors' Moonshine Streaming {size} ({params}) English speech recognizer -- a "
                f"sliding-window encoder over the raw waveform and an autoregressive decoder -- exported "
                f"for loom.cpp.",
        limitations=(
            "**At most 81.9 s per call.** The decoder's position table has 4096 encoder rows (50 per "
            "second); a longer clip is refused with an error rather than truncated. Split long audio "
            "at its pauses -- a VAD such as `silero-vad-loom` finds them -- and transcribe each part.\n\n"
            "Decoding is the model card's own: greedy, and capped at 6.5 tokens per second of audio "
            "\"to avoid hallucination loops\". A clip shorter than about 0.3 s therefore returns no "
            "text. Like other encoder-decoder recognizers it can still repeat or invent words on noisy "
            "or very short audio.\n\n"
            "The whole clip is one pass, every encoder layer attending through the sliding window the "
            "model was trained with -- what the model card's usage computes. This export does not run "
            "the encoder incrementally (live streaming); English only, mono 16 kHz."
        ),
    ) for size, params in (("tiny", "34M"), ("small", "123M"))],
    ModelCard(
        # Measured 2026-10-10 on hf-internal-testing/librispeech_asr_dummy (73 utterances) plus jfk.wav:
        # F32 ids identical to transformers' greedy `generate` at the card's budget on 74/74; F16 73/74,
        # Q8_0 67/74; WER (upper-cased, punctuation dropped) 9.83% for F32/F16/Q8_0 alike and 15.74%
        # for Q4_1, which is therefore not shipped. Pi Zero W (ARMv6, 1 core): jfk 11.0 s took 75.7 s
        # at Q8_0 (peak RSS 103 MB) and 74.7 s at F32 (174 MB).
        slug="moonshine-tiny", checkpoint=Path("moonshine-tiny"),
        task_type="automatic-speech-recognition", snippet="automatic-speech-recognition-variants",
        base_repo="moonshine-ai/moonshine-tiny", license_id="mit", language=["en"],
        title="Moonshine Tiny",
        summary="Useful Sensors' original Moonshine tiny (27M) English speech recognizer -- a convolution "
                "stem and encoder over the raw waveform and an autoregressive decoder -- exported for "
                "loom.cpp in two precisions.",
        variants=[
            ("F32", "full precision, 110 MB. Token for token `transformers`' own transcript on all 74 "
                    "test clips."),
            ("Q8_0", "31 MB. The same word error rate as F32 on the same clips (9.83%); 67 of 74 "
                     "transcripts are token-identical, the others differ in a word or its punctuation. "
                     "The smaller file and the smaller memory footprint (103 MB peak on a Pi Zero "
                     "versus 174 MB)."),
        ],
        limitations=(
            "**At most 29.8 s per call.** The decoder holds 194 tokens, and the model card's budget of "
            "6.5 tokens per second of audio reaches that at 29.8 s; a longer clip is refused with an "
            "error rather than transcribed short. Split long audio at its pauses -- a VAD such as "
            "`silero-vad-loom` finds them -- and transcribe each part.\n\n"
            "Decoding is the model card's own: greedy, and capped at 6.5 tokens per second of audio "
            "\"to avoid hallucination loops\". A clip shorter than about 0.3 s therefore returns no "
            "text. Like other encoder-decoder recognizers it can still repeat or invent words on noisy "
            "or very short audio.\n\n"
            "**Small, not fast, on the smallest boards.** On a Raspberry Pi Zero W (one ARMv6 core, "
            "no SIMD) 11 s of speech takes about 75 s at either precision. English only, mono 16 kHz."
        ),
    ),
    ModelCard(
        # ampixa/sanoTTS at HF c532a5d, exported through a pinned clone of upstream's GPL-3.0 training
        # scripts (loom.cpp ADR-070). Measured 2026-10-10: every voice against upstream's own path
        # (`~/.claude/tmp/sano/work/sweep_all.py`); amy 7.2e-6, heart-nano 3.5e-6, heart 1.1e-5;
        # Whisper word-perfect on amy/heart/heart-nano; Pi Zero W timings on the P4.31 engine.
        slug="sanotts", checkpoint=Path("sanotts"),
        vc4_fuse_off=["sanotts-heartnano.gguf"],
        export_task="text-to-speech", task_type="text-to-speech", snippet="text-to-speech-voices",
        base_repo="ampixa/sanoTTS", license_id="gpl-3.0",
        language=["en", "ar", "cs", "de", "es", "fr", "id", "it", "pt", "ro", "ru", "tr", "vi", "zh"],
        sample_rate=24000,
        title="sanoTTS (28 tiny voices)",
        summary="Ampixa's sanoTTS: tiny distilled TTS voices, 0.29M to 2.27M parameters, in 14 languages, "
                "exported for loom.cpp. Two lines: piperlite (distilled from Piper voices, 22.05 kHz) and "
                "nano (distilled from Kokoro's af_heart through a Vocos-style decoder, 24 kHz).",
        packages=[
            ("heartnano", "sanotts-heartnano.gguf", "heart-nano: the nano line's smallest voice (Kokoro af_heart's student, int8 upstream, dequantised here). The default above: on a Raspberry Pi Zero W it synthesises at 1.1x real time in 34 MB."),
            ("heart", "sanotts-heart.gguf", "heart: the nano line at 2.27M (Kokoro af_heart's student). 2.5x real time on a Pi Zero W, 42 MB."),
            ("amy-en-1p46m", "sanotts-amy-en-1p46m.gguf", "amy (Piper en_US-amy-medium's student), 1.46M: upstream's best-scored English voice (SCOREQ 4.13). 8.4x real time on a Pi Zero W."),
            ("amy-en-1p1m", "sanotts-amy-en-1p1m.gguf", "amy, 1.08M."),
            ("amy-en-1p8m", "sanotts-amy-en-1p8m.gguf", "amy, 1.83M."),
            ("hfc-en-1p8m", "sanotts-hfc-en-1p8m.gguf", "hfc (Piper en_US-hfc_female-medium), 1.83M."),
            ("kristin-en-1p4m", "sanotts-kristin-en-1p4m.gguf", "kristin (Piper en_US-kristin-medium), 1.40M, with upstream's waveform post-filter."),
            ("ar-kareem-1p57m", "sanotts-ar-kareem-1p57m.gguf", "Arabic, kareem (Piper ar_JO-kareem-medium), 1.57M."),
            ("cs-jirka-0p51m", "sanotts-cs-jirka-0p51m.gguf", "Czech, jirka, 0.51M."),
            ("cs-jirka-1p57m", "sanotts-cs-jirka-1p57m.gguf", "Czech, jirka, 1.57M."),
            ("de-thorsten-0p51m", "sanotts-de-thorsten-0p51m.gguf", "German, thorsten, 0.51M: 2.3x real time on a Pi Zero W, 54 MB."),
            ("de-thorsten-1p57m", "sanotts-de-thorsten-1p57m.gguf", "German, thorsten, 1.57M."),
            ("es-davefx-0p51m", "sanotts-es-davefx-0p51m.gguf", "Spanish, davefx, 0.51M."),
            ("es-davefx-1p56m", "sanotts-es-davefx-1p56m.gguf", "Spanish, davefx, 1.56M."),
            ("fr-siwis-1p57m", "sanotts-fr-siwis-1p57m.gguf", "French, siwis, 1.57M."),
            ("id-newstts-1p46m", "sanotts-id-newstts-1p46m.gguf", "Indonesian, news_tts, 1.56M."),
            ("it-serena-0p51m", "sanotts-it-serena-0p51m.gguf", "Italian, serena, 0.51M."),
            ("it-serena-1p57m", "sanotts-it-serena-1p57m.gguf", "Italian, serena, 1.57M."),
            ("pt-cadu-0p51m", "sanotts-pt-cadu-0p51m.gguf", "Portuguese (Brazil), cadu, 0.51M."),
            ("pt-cadu-1p57m", "sanotts-pt-cadu-1p57m.gguf", "Portuguese (Brazil), cadu, 1.57M."),
            ("ro-mihai-0p51m", "sanotts-ro-mihai-0p51m.gguf", "Romanian, mihai, 0.51M."),
            ("ro-mihai-1p57m", "sanotts-ro-mihai-1p57m.gguf", "Romanian, mihai, 1.57M."),
            ("ru-irina-0p51m", "sanotts-ru-irina-0p51m.gguf", "Russian, irina, 0.51M."),
            ("ru-irina-1p57m", "sanotts-ru-irina-1p57m.gguf", "Russian, irina, 1.57M."),
            ("tr-dfki-0p51m", "sanotts-tr-dfki-0p51m.gguf", "Turkish, dfki, 0.51M."),
            ("tr-dfki-1p56m", "sanotts-tr-dfki-1p56m.gguf", "Turkish, dfki, 1.56M."),
            ("vi-vais1000-1p46m", "sanotts-vi-vais1000-1p46m.gguf", "Vietnamese, vais1000, 1.57M."),
            ("zh-xiaoya-1p55m", "sanotts-zh-xiaoya-1p55m.gguf", "Chinese, xiao_ya, 1.55M."),
        ],
        # misaki's us_gold.json over us_silver.json (revision e820629, as upstream's pypkg vendors them),
        # each entry's DEFAULT pronunciation, as `word<TAB>ipa`: 183,561 entries. Chosen over ipa-dict by
        # measurement (30 LibriSpeech sentences, Whisper, through the door): heart-nano 11.9% folded vs
        # 15.7% for ipa-dict folded; amy 12.3% vs 11.1% -- one lexicon serves both lines.
        copied_files=[("lexicons/en_US-misaki.tsv", "sanotts-lexicons/en_US-misaki.tsv"),
                      ("lexicons/LICENSE.misaki", "sanotts-lexicons/LICENSE.misaki")],
        extra_files=[
            "`lexicons/en_US-misaki.tsv` -- [hexgrad/misaki](https://github.com/hexgrad/misaki)'s US English "
            "pronunciation dictionaries (`us_gold.json` over `us_silver.json`, each word's default "
            "reading), Apache-2.0 (`lexicons/LICENSE.misaki`), as `word<TAB>ipa` -- the shape "
            "`loom.phonemizers.set_lexicon` reads.",
        ],
        limitations=(
            "**GPL-3.0**, like upstream's weights and code: these files carry upstream's parameters. "
            "loom.cpp, loom-exporter and loom-py contain no GPL code; the export imports upstream's "
            "training scripts from a pinned clone rather than vendoring them.\n\n"
            "**Small, but not real time on the smallest boards.** On a Raspberry Pi Zero W (one ARMv6 "
            "core at 1 GHz, no SIMD), synthesis takes 1.1 times the audio's duration with heart-nano "
            "(34 MB of memory), 2.3 times with the 0.51M piperlite voices, 2.5 times with heart and 8.4 "
            "times with amy-1.46M. On a 2-core x86 laptop CPU, amy-1.46M takes a fourteenth of it.\n\n"
            "**The text door is measured in English only.** Through `text2speech.infer(text)` with the "
            "bundled lexicon, heart-nano scored 11.9% word error rate on 30 LibriSpeech sentences "
            "(Whisper) against 8.1% with upstream's own front end, and amy-1.46M 12.3% against 8.5%. "
            "Without the lexicon, English is far worse. The other languages "
            "use orthography2ipa's rules with only the language-independent convention fixes; for full "
            "quality there, pass `phonemes=` from an espeak-style G2P. **Chinese has no text door**: "
            "orthography2ipa's output for it lands almost entirely outside the zh voice's phoneme table "
            "(a 13-character sentence encoded to 3 ids), so pass that voice espeak-style pinyin "
            "phonemes yourself.\n\n"
            "**heart and heart-nano take at most 207 phoneme symbols per call** (upstream's own limit); "
            "split longer text at its sentences. Their decoder is noise-fed: `seed` changes the voice "
            "slightly, and the default reproduces upstream's default rendering. Upstream's optional "
            "\"sibilant injection\" (applied by its dashboard and Arduino runtime, not by its pip "
            "package) is not reproduced."
        ),
    ),
    # VantoraLabs/Vocetta2-{276k,500k,1m}: sanoTTS's nano line re-trained, MIT, torch state_dicts
    # (loom_exporter/vocetta2_export.py). Measured 2026-10-22 on the released rc18 wheel, exported with the
    # weight-axis pad (ADR-081), six sentences through upstream's own ids: every waveform upstream's length,
    # max |diff| 3.9e-5 / 3.0e-5 / 1.8e-4 (the 276k's is 2.2e-5 from upstream at f64 against upstream's own
    # f32 at 1.6e-5; the 1m's worst is upstream's own f32-vs-f64 spread). Door WER: 30 LibriSpeech
    # references, Whisper small, upstream's G2P vs `text2speech.infer(text)` with the bundled lexicon.
    #
    # Q8_0_PC: without the pad, no weight of the 276k or the 1m had a row a multiple of 32 and their
    # Q8_0_PC export was byte-identical to F32. Bar (user, 2026-10-21): Whisper-small WER <= F32 + 1 pp
    # on 60 syntheses (30 LibriSpeech references through upstream's ids, 30 through the door). Speed,
    # 5 paired rounds, one 11.2 s utterance: on the Pi Zero Q8_0_PC runs at the padded F32's speed
    # (276k 3803 vs 3767 ms, 500k 4109 vs 4113, 1m 5235 vs 5316); on a Pi 4 at one thread it is slower
    # (399 vs 355, 415 vs 405, 673 vs 553). Peak RSS on the Pi Zero, one load + one synthesis: F32
    # 57 / 57 / 58 MB, Q8_0_PC 56 / 56 / 54 -- the weights are 1-4 MB of it.
    ModelCard(
        slug="vocetta2-276k", checkpoint=Path("vocetta2-276k"),
        vc4_fuse_off=["vocetta2-276k-f32.gguf", "vocetta2-276k-q8_0_pc.gguf"],
        export_task="text-to-speech", export_model="vocetta2", task_type="text-to-speech",
        snippet="text-to-speech-lexicon",
        base_repo="VantoraLabs/Vocetta2-276k", license_id="mit", language=["en"],
        sample_rate=24000,  # config.json's `sample_rate`
        title="Vocetta2 276K",
        variants=[
            ("F32", "full precision, 1.2 MB; upstream's waveform to 3.9e-5."),
            ("Q8_0_PC", _vocetta2_q8("0.6 MB", "the decoder's pointwise layers and head in per-channel "
                                     "int8, half the acoustic net's convolutions in Q8_0", "9.6%", "9.8%")),
        ],
        summary="VantoraLabs' Vocetta2 276K: a complete English text-to-speech model in 276,765 parameters "
                "-- a duration net, an acoustic net to a mel spectrogram and a ConvNeXt/iSTFT decoder at "
                "24 kHz -- exported for loom.cpp.",
        copied_files=_VOCETTA2_LEXICON,
        extra_files=_VOCETTA2_EXTRA_FILES,
        limitations=_vocetta2_limitations(upstream_wer="7.7%", door_wer="11.9%"),
    ),
    ModelCard(
        slug="vocetta2-500k", checkpoint=Path("vocetta2-500k"),
        vc4_fuse_off=["vocetta2-500k-f32.gguf", "vocetta2-500k-q8_0_pc.gguf"],
        export_task="text-to-speech", export_model="vocetta2", task_type="text-to-speech",
        snippet="text-to-speech-lexicon",
        base_repo="VantoraLabs/Vocetta2-500k", license_id="mit", language=["en"],
        sample_rate=24000,  # config.json's `sample_rate`
        title="Vocetta2 500K",
        variants=[
            ("F32", "full precision, 2.1 MB; upstream's waveform to 3.0e-5."),
            ("Q8_0_PC", _vocetta2_q8("1.2 MB", "the acoustic net's convolutions in Q8_0 and the decoder's "
                                     "second pointwise layers in per-channel int8; its first pointwise "
                                     "layers and head stay F32, since width 67 would need 43% more zeros "
                                     "to quantize", "11.5%", "11.7%")),
        ],
        summary="VantoraLabs' Vocetta2 500K: a complete English text-to-speech model in 499,528 parameters "
                "-- a duration net, an acoustic net to a mel spectrogram and a ConvNeXt/iSTFT decoder at "
                "24 kHz -- exported for loom.cpp.",
        copied_files=_VOCETTA2_LEXICON,
        extra_files=_VOCETTA2_EXTRA_FILES,
        limitations=_vocetta2_limitations(upstream_wer="7.7%", door_wer="15.7%"),
    ),
    ModelCard(
        slug="vocetta2-1m", checkpoint=Path("vocetta2-1m"),
        vc4_fuse_off=["vocetta2-1m-f32.gguf", "vocetta2-1m-q8_0_pc.gguf"],
        export_task="text-to-speech", export_model="vocetta2", task_type="text-to-speech",
        snippet="text-to-speech-lexicon",
        base_repo="VantoraLabs/Vocetta2-1m", license_id="mit", language=["en"],
        sample_rate=24000,  # config.json's `sample_rate`
        title="Vocetta2 1M",
        variants=[
            ("F32", "full precision, 4.2 MB; upstream's waveform to 1.8e-4, upstream's own f32-vs-f64 "
                    "spread."),
            ("Q8_0_PC", _vocetta2_q8("2.9 MB", "the decoder's pointwise layers and head in per-channel "
                                     "int8; the acoustic net stays F32, since its width-72 convolutions "
                                     "would need a third more zeros to quantize", "8.5%", "8.5%")),
        ],
        summary="VantoraLabs' Vocetta2 1M: a complete English text-to-speech model in 1,031,754 parameters "
                "-- a duration net, an acoustic net to a mel spectrogram and a ConvNeXt/iSTFT decoder at "
                "24 kHz -- exported for loom.cpp.",
        copied_files=_VOCETTA2_LEXICON,
        extra_files=_VOCETTA2_EXTRA_FILES,
        limitations=_vocetta2_limitations(upstream_wer="7.2%", door_wer="9.8%"),
    ),
    # Abiray/Vaniq-Edge: upstream VITS (jaywalnut310's `models.py`, byte for byte) at 8.9M parameters,
    # 24 kHz, MIT (loom_exporter/vits_export.py, `TTSUpstreamVitsExportConfig`). Measured 2026-10-25 on the
    # released rc19 wheel, four sentences through upstream's own ids with every draw pinned: every
    # waveform upstream's length, 3.9e-6..1.0e-5 from upstream at f64, where upstream's own f32 run sits
    # 3.9e-6..1.5e-5. WER: 30 LibriSpeech references, Whisper small, upstream's espeak ids vs the door.
    ModelCard(
        slug="tiny-voca", checkpoint=Path("tiny-voca"),
        export_requires=upstream_package("tiny_voca", "LOOM_TINY_VOCA_REPO", "src"),
        export_task="text-to-speech", export_model="tiny-voca", task_type="text-to-speech",
        snippet="text-to-speech-dizione",
        base_repo="n4ze3m/tiny-voca", license_id="apache-2.0", language=["en"],
        sample_rate=24000,
        title="tiny-voca",
        variants=[
            ("F32", "full precision, 21.2 MB; every duration upstream's, the waveform within 2.6e-3 of it."),
            ("Q8_0_PC", "6.9 MB: the projections and convolutions (93% of the weights) in per-channel int8. "
                        "Whisper small's word error rate on 30 LibriSpeech sentences is 3.8% against F32's 4.4%."),
        ],
        summary="n4ze3m's tiny-voca: a 4.5M-parameter English TTS with two voices (F2, M2) and no neural vocoder "
                "(a source-filter head shapes a pulse train and noise), at 24 kHz, exported for loom.cpp.",
        copied_files=[
                      ("phonemizer/LICENSE.cmudict", "tiny-voca/phonemizer/LICENSE.cmudict"),
                      ("phonemizer/LICENSE.homograph-data", "tiny-voca/phonemizer/LICENSE.homograph-data"),
                      ("phonemizer/align.json", "tiny-voca/phonemizer/align.json"),
                      ("phonemizer/g2p.json", "tiny-voca/phonemizer/g2p.json"),
                      ("phonemizer/g2p.npz", "tiny-voca/phonemizer/g2p.npz"),
                      ("phonemizer/homographs.json", "tiny-voca/phonemizer/homographs.json"),
                      ("phonemizer/lexicon.json", "tiny-voca/phonemizer/lexicon.json"),
                      ("phonemizer/lexicon.tsv", "tiny-voca/phonemizer/lexicon.tsv"),
                      ("phonemizer/sources.json", "tiny-voca/phonemizer/sources.json"),
        ],
        extra_files=[
            "`phonemizer/` -- dizione's data (CMUdict-derived lexicon, homograph rules, the unknown-word model), "
            "copied from the upstream repo with its licence files: what `DIZIONE_DATA` points at.",
        ],
        limitations=(
            "**The text door wants dizione.** With it installed, the door is the model's own front end, cut "
            "into sentences as upstream cuts them. Without it, orthography2ipa's IPA is folded into dizione's "
            "inventory, which reads worse: Whisper small's word error rate on 30 LibriSpeech sentences is "
            "4.4% through dizione and 20.0% through the fold.\n\n"
            "**A sentence at a time.** Like upstream, a text is spoken one sentence per utterance (at most 512 "
            "phonemes each). The stream yields one piece per sentence, each peak-limited on its own.\n\n"
            "**Precision.** The engine's waveform is within 2.6e-3 of upstream's (f32); its STFTs are "
            "convolutions summed in float32 where upstream runs FFTs."
        ),
    ),
    # sahilmahendrakar/Paradee-8M-v1.3: Kokoro-82M distilled to 7.88M parameters, eight of its voices in four
    # languages, Apache-2.0 (loom_exporter/paradee_export.py, loom.cpp ADR-135). Measured 2026-11-18 against
    # upstream's own training code (`TextStudent` + `VDecoder`, torch.stft head) on all eight voices: every
    # duration upstream's, 55.9-67.2 dB SNR -- upstream's own f32 noise (the synth graph at f64 agrees to
    # 111 dB). WER: whisper-small through the door -- the native front ends (misaki; Paradee's G2P), the fold,
    # and the fold with misaki's lexicon -- 20 held-out English sentences (10 for bf_isabella), 15 each in
    # French, Spanish and Hindi (ADR-135's table).
    ModelCard(
        slug="paradee-8m", checkpoint=Path("paradee-8m-v1.3"),
        export_requires=paradee_scripts,
        export_task="text-to-speech", export_model="paradee", task_type="text-to-speech",
        snippet="text-to-speech-kokoro",
        copied_files=_VOCETTA2_LEXICON + [("lexicons/en_GB-misaki.tsv", "sanotts-lexicons/en_GB-misaki.tsv")],
        extra_files=[
            "`lexicons/en_US-misaki.tsv`, `lexicons/en_GB-misaki.tsv` -- [hexgrad/misaki](https://github.com/hexgrad/misaki)'s "
            "US and British pronunciation dictionaries (`<region>_gold.json` over `<region>_silver.json`, each word's "
            "default reading; loom-exporter `tools/misaki_lexicon.py`), Apache-2.0 (`lexicons/LICENSE.misaki`), as "
            "`word<TAB>ipa`: what the door's English falls back on when misaki is not installed.",
        ],
        base_repo="sahilmahendrakar/Paradee-8M-v1.3", license_id="apache-2.0", language=["en", "hi", "fr", "es"],
        sample_rate=24000,
        title="Paradee-8M v1.3",
        variants=[
            ("F32", "full precision, 34.6 MB; every duration upstream's, the waveform 56-67 dB from it."),
            ("Q8_0_PC", "19.5 MB: the projections and convolutions after ALBERT (60% of the weight bytes) in "
                        "per-channel int8; ALBERT stays F32, without which English reads at 35% word error rate. "
                        "Whisper small hears it as it hears F32 (the table under Limitations)."),
        ],
        summary="sahilmahendrakar's Paradee 1.3: Kokoro-82M distilled into a 7.88M-parameter TTS with eight of "
                "its voices in English, Hindi, French and Spanish, and a frame-rate source-filter head in place "
                "of Kokoro's vocoder, at 24 kHz, exported for loom.cpp.",
        limitations=(
            "**The text door wants the model's own front ends.** Upstream phonemizes English with misaki and "
            "Hindi, French and Spanish with Paradee's own G2P; with them installed the door is them. Without "
            "them, orthography2ipa's IPA is folded to the same conventions, punctuation kept, and English needs "
            "the misaki lexicon this repo ships (`lexicons/`, set with `loom.phonemizers.set_lexicon`). Whisper "
            "small's word error rate:\n\n"
            "| voice | own front end | fold + lexicon | fold alone |\n|---|---|---|---|\n"
            "| af_heart (en-US) | 3.7% | 8.9% | 28.2% |\n| bf_isabella (en-GB) | 4.5% | 17.1% | 37.2% |\n"
            "| ff_siwis (fr) | 2.8% | -- | 6.4% |\n| em_alex (es) | 1.1% | -- | 1.1% |\n"
            "| hf_alpha (hi) | 13.0% | -- | 20.6% |\n\n"
            "(20 held-out English sentences, 15 per other language; F32. Q8_0_PC reads the same, Hindi 15.3%.)\n\n"
            "**The voice picks the language** (`voice=\"ff_siwis\"` reads French) unless `language=` names "
            "another.\n\n"
            "**A sentence at a time.** Like upstream, a text is spoken one sentence per pass (at most 510 "
            "phonemes each), and the stream yields one piece per sentence.\n\n"
            "**Precision.** The engine's waveform is 56-67 dB from upstream's (f32): its STFTs are convolutions "
            "summed in float32 where upstream runs FFTs. Upstream draws its noise unseeded; `seed=` makes a "
            "synthesis repeatable."
        ),
    ),
    # KaleComputer/kale-tts-1-tiny: 45.7M parameters, ten voices designed with Maya-1, Apache-2.0
    # (loom_exporter/kale_tts_export.py, loom.cpp ADR-142). Exported from the PyTorch release with
    # KaleComputer/kale-tts-1-base as the teacher (the tiny repo's own teacher .pth is not the one its release graph
    # was built from) and jhu-clsp/ettin-encoder-17m (MIT) as the word encoder. Measured 2026-11-22: the front end
    # identical to upstream's JavaScript on 8678 texts; every duration upstream's, 56-74 dB from it.
    ModelCard(
        slug="kale-tts-1-tiny", checkpoint=Path("kale-tts-1-tiny"),
        export_task="text-to-speech", export_model="kale-tts", task_type="text-to-speech",
        takes_text=True, snippet="text-to-speech-kale",
        base_repo="KaleComputer/kale-tts-1-tiny", license_id="apache-2.0", language=["en"],
        sample_rate=24000,
        title="kale-tts-1-tiny",
        variants=[
            ("F32", "full precision, 201.6 MB (Ettin's 67 MB and the front end's word lists and rules included); every "
                    "duration upstream's, the waveform 56-74 dB from it."),
            ("Q8_0_PC", "112.8 MB: the projections and convolutions in per-channel int8. Whisper small hears it as it "
                        "hears F32: 3.7% / 4.3% / 3.5% for Kenzie, Amy and Magnus against F32's 3.7% / 5.8% / 3.2%."),
        ],
        summary="KaleComputer's kale-tts-1-tiny: a 45.7M-parameter English TTS with ten designed voices, an Ettin "
                "word encoder in front of a Kokoro-distilled predictor and a source-filter decoder, at 24 kHz, "
                "exported for loom.cpp with its own text front end.",
        limitations=(
            "**The front end is upstream's, in the engine.** Upstream's JavaScript front end (Kale's terms, "
            "dizione's number, date, money and unit rules, a CMUdict word list with Kale's hand-checked "
            "overrides, homographs, a GRU guesser for unknown words, British files for Amy and Jack) is the "
            "file's tokenizer: identical to upstream's on 8678 test texts. Whisper small's word error rate through `text2speech.infer(text)` on 20 held-out English sentences (numbers, names and dates included; Paradee's set) is 3.5% over the ten voices (2.0-5.8% per voice; Amy 5.8%, Jack 4.3%).\n\n"
            "**Ten voices, by name** (`voice=\"magnus\"`); the default is Kenzie. The voice picks the accent, "
            "as upstream's does. `phonemes=` is not a door for this model; `tokens=` takes the front end's "
            "packed records.\n\n"
            "**A sentence at a time.** Like upstream, a text is spoken one sentence per pass and `infer` "
            "follows each with 0.12 s of silence; the stream yields one piece per sentence.\n\n"
            "**Precision.** The waveform is 56-74 dB from upstream's modules (f32). Upstream draws its noise "
            "unseeded; `seed=` makes a synthesis repeatable."
        ),
    ),
    ModelCard(
        slug="vaniq-edge", checkpoint=Path("vaniq-edge"),
        vc4_fuse_off=["vaniq-edge-f32.gguf"],      # Q8_0_PC: byte-identical output fixed and unfixed
        export_task="text-to-speech", export_model="vaniq-edge", task_type="text-to-speech",
        snippet="text-to-speech-lexicon-espeak",
        base_repo="Abiray/Vaniq-Edge", license_id="mit", language=["en"],
        sample_rate=24000,  # config.json's `data.sampling_rate`
        title="Vaniq-Edge",
        variants=[
            ("F32", "full precision, 34.4 MB; upstream's waveform to 1.0e-5, upstream's own f32-vs-f64 spread."),
            ("Q8_0_PC", "11.5 MB: the convolutions and projections (91% of the weights) in per-channel int8. "
                        "Whisper's word error rate on 60 syntheses is 14.3% against F32's 14.0%."),
        ],
        summary="Abiray's Vaniq-Edge: an 8.9M-parameter English VITS (text encoder, stochastic duration "
                "predictor, flow and HiFi-GAN vocoder) at 24 kHz, exported for loom.cpp.",
        copied_files=_VOCETTA2_LEXICON,
        extra_files=[
            "`lexicons/en_US-misaki.tsv` -- [hexgrad/misaki](https://github.com/hexgrad/misaki)'s US English "
            "pronunciation dictionaries (`us_gold.json` over `us_silver.json`, each word's default reading), "
            "Apache-2.0 (`lexicons/LICENSE.misaki`), as `word<TAB>ipa` -- the shape "
            "`loom.phonemizers.set_lexicon` reads. Of the lexicons measured through the door it scored best "
            "on this model (CMUdict's 24.7%, ipa-dict's 21.7%).",
        ],
        limitations=(
            "**The text door is not upstream's front end.** Upstream phonemizes with espeak-ng "
            "(`english_cleaners2`), which is GPL-3 and not part of loom. Through `text2speech.infer(text)` "
            "with the bundled lexicon, this model scored 18.3% word error rate on 30 LibriSpeech "
            "sentences (Whisper small) against 9.8% with espeak-ng's phonemes. Without the "
            "lexicon, English is unintelligible. For upstream's quality, phonemize with espeak-ng yourself "
            "and pass `phonemes=` (see Usage).\n\n"
            "**Upstream's text normalisation is not reproduced:** `VaniqTTS` spells numbers and currency "
            "with `num2words` before phonemizing; spell them out yourself.\n\n"
            "Synthesis uses upstream's own defaults, `noise_scale=0.333` and `noise_scale_w=0.8` (both "
            "overridable, with `seed=`); `length_scale=` slows or speeds the speech. English only, one voice."
        ),
    ),
    # AuroraAI-Research/AuroraTTS-100K: 95,638 parameters, no neural vocoder -- a harmonic + noise DSP
    # synthesizer -- Apache-2.0, LJSpeech (loom_exporter/auroratts_export.py). Measured 2026-10-25 through
    # the engine with GRU cells (loom.cpp feat/p5-aurora-gru-cell), four sentences through upstream's own
    # ids, the noise drawn as `torch.randn` from the same seed: every waveform upstream's length,
    # 1.4e-4..4.8e-4 from upstream at f64, where upstream's own f32 run sits 2.1e-4..1.4e-3 (its phase
    # integrates f0, so a 1e-6 relative f0 difference grows over the utterance).
    ModelCard(
        slug="auroratts-100k", checkpoint=Path("auroratts-100k"),
        export_task="text-to-speech", export_model="auroratts", task_type="text-to-speech",
        snippet="text-to-speech-arpabet",
        base_repo="AuroraAI-Research/AuroraTTS-100K", license_id="apache-2.0", language=["en"],
        sample_rate=22050,  # config.json's `sr`
        title="AuroraTTS-100K",
        variants=[
            ("F32", "full precision, 0.5 MB; upstream's waveform to 4.8e-4, inside upstream's own "
                    "f32-vs-f64 spread."),
            ("Q8_0_PC", "0.5 MB: only the duration and pitch predictors' last two layers (32 wide) are "
                        "quantized -- every other weight is a depthwise kernel or 56 wide, which per-channel "
                        "int8 does not take -- so it is 6 KB smaller and no faster. Whisper's word error "
                        "rate on 60 syntheses is 10.6% against F32's 10.4%."),
        ],
        summary="AuroraAI-Research's AuroraTTS-100K: a complete English text-to-speech model in 95,638 "
                "parameters -- a convolutional encoder with a BiGRU, duration and pitch predictors, and a "
                "harmonic-plus-noise DSP synthesizer instead of a neural vocoder -- at 22.05 kHz, exported "
                "for loom.cpp.",
        copied_files=[("lexicons/en_US-cmudict.tsv", "auroratts-lexicons/en_US-cmudict.tsv"),
                      ("lexicons/LICENSE.cmudict", "auroratts-lexicons/LICENSE.cmudict")],
        extra_files=[
            "`lexicons/en_US-cmudict.tsv` -- [CMUdict](https://github.com/cmusphinx/cmudict) (commit "
            "`7479086`), each word's first pronunciation, rewritten from ARPAbet to IPA as `word<TAB>ipa` "
            "-- the shape `loom.phonemizers.set_lexicon` reads -- with a `.` wherever two phones would "
            "otherwise spell a third, so the door's `arpabet` fold returns every entry's ARPAbet exactly. "
            "BSD-2-Clause (`lexicons/LICENSE.cmudict`).",
        ],
        limitations=(
            "**The text door is not upstream's front end.** Upstream reads text with g2p_en (CMUdict plus "
            "a neural guesser for unknown words). Through `text2speech.infer(text)` with the bundled "
            "lexicon, this model scored 12.3% word error rate on 30 LibriSpeech sentences "
            "(Whisper small) against 8.5% with g2p_en's tokens. The door drops punctuation, "
            "which g2p_en keeps as tokens; for upstream's quality, pass g2p_en's tokens as `phonemes=` "
            "(see Usage).\n\n"
            "**Seeds render as upstream renders them:** the noise half of the synthesizer is drawn from "
            "ATen's own stream, so `seed=s` gives what `torch.manual_seed(s)` followed by upstream's "
            "`synthesize` gives. The harmonic phase is accumulated in double precision for every "
            "utterance; upstream does so only above 32,768 samples (1.5 s) and uses float32 below.\n\n"
            "`speed=` divides the durations and `pitch_shift=` is added to log-F0, as upstream's. English "
            "only, one voice (LJSpeech)."
        ),
    ),
    ModelCard(
        slug="granite-speech-4.0-1b", checkpoint=Path("granite-speech-4.0.1b"),
        task_type="automatic-speech-recognition",
        base_repo="ibm-granite/granite-4.0-1b-speech", license_id="apache-2.0",
        language=["en", "fr", "de", "es", "pt", "ja"], language_note="upstream also tags the model \"multilingual\"",
        title="Granite-4.0-1b-speech", summary="IBM's Granite 4.0 1B speech-language model (ASR + AST), exported for loom.cpp.",
    ),
    ModelCard(
        slug="kokoro-82m", checkpoint=Path("kokoro_model"),
        export_task="text-to-speech", export_model="kokoro", task_type="text-to-speech",
        base_repo="hexgrad/Kokoro-82M", license_id="apache-2.0", language=["en"],
        language_note="upstream's own `language:` tag is `en`; the model card additionally documents 8 languages / 54 voices",
        # Documentation only: `config.json` declares `istftnet`'s upsample_rates/gen_istft_hop_size and
        # never the rate they land on. 24 kHz is what upstream `KPipeline` yields and what the model
        # card states, and is the exact value that fixed this model's audio (BACKLOG.md P4.12).
        sample_rate=24000,
        title="Kokoro-82M", summary="hexgrad's Kokoro-82M TTS model, exported for loom.cpp. Takes phoneme ids, not text.",
        usage_extra="""### Choosing a voice

This file embeds one voice (`af_heart`) and uses it whenever no style is passed. All 54 upstream voice
packs ship in this repo under `voices/`, copied unmodified:

```python
import torch
from huggingface_hub import hf_hub_download

path = hf_hub_download("loom-ai-org/kokoro-82m-loom", filename="voices/af_bella.pt")
pack = torch.load(path, weights_only=True)          # (510, 1, 256) float32

# A Kokoro voice is a PACK, not a vector: one 256-float style per phoneme count, and upstream picks the
# row by the length of the phoneme string (`pack[len(ps)-1]`). That is why the phonemes are produced
# here rather than inside `infer` -- the row and the ids come from the same string.
phonemes = loom.phonemizers.phonemize("hello world")
ref_s = pack[len(phonemes) - 1].flatten().tolist()  # 256 floats

# A specific voice is a knob the high-level door does not name, so it rides through as a driver input.
audio = model.text2speech.infer(tokens=model.tokenize(phonemes), ref_s=ref_s)
audio.save("out.wav")
```

`ref_s` is the two 128-float halves back to back -- decoder style first, predictor style second, which is
the order `KModel.forward` splits it in -- so a row of an upstream pack is already in the right layout
and needs no rearranging. A different voice predicts different durations, so the waveform generally
changes length as well as timbre.

`torch` appears here only to read upstream's `.pt` format; loom-py itself has no runtime dependencies
and takes any sequence of 256 floats, so a voice you have stored some other way works the same way.

Which voice is which is upstream's own `VOICES.md`, copied into this repo: 8 languages, with a quality
and training-duration grade per voice. Note that the phonemes have to match the voice's language, and
the G2P above is the one you installed -- a Japanese voice needs Japanese phonemes to sound like
anything.""",
        extra_files=[
            "`voices/*.pt` -- all 54 upstream voice packs, copied unmodified from\n"
            "  [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M). `af_heart` is also\n"
            "  embedded in the GGUF as the default, so these are only needed to select a different\n"
            "  voice. See the usage example above.",
            "`VOICES.md` -- upstream's own voice table (language, traits, quality grades), copied\n"
            "  unmodified.",
        ] + _IPA_DICT_EXTRA_FILES,
        copied_files=_IPA_DICT_LEXICON,
    ),
    ModelCard(
        slug="matcha-tts-ljspeech", checkpoint=Path("matcha_model/ckpt"),
        export_task="text-to-speech", export_model="matcha", task_type="text-to-speech",
        source_url="https://github.com/shivammehta25/Matcha-TTS", source_name="Matcha-TTS (LJSpeech checkpoint)",
        license_id="mit", language=["en"],
        # Not in `matcha_ljspeech.ckpt` -- its `hyper_parameters` hold the model geometry and the mel
        # statistics, no rate. From the training config the checkpoint was produced by,
        # `Matcha-TTS/configs/data/ljspeech.yaml`: `sample_rate: 22050`.
        sample_rate=22050,
        title="Matcha-TTS (LJSpeech)", summary="Matcha-TTS's LJSpeech flow-matching TTS checkpoint, exported for loom.cpp. Takes phoneme ids, not text.",
        copied_files=_IPA_DICT_LEXICON, extra_files=_IPA_DICT_EXTRA_FILES,
    ),
    ModelCard(
        slug="f5-tts-v1-base", checkpoint=Path("f5-tts/F5TTS_v1_Base"),
        export_task="text-to-speech", export_model="f5-tts", task_type="text-to-speech",
        takes_text=True, snippet="text-to-speech-voice-clone",
        base_repo="SWivid/F5-TTS", license_id="cc-by-nc-4.0",
        source_url="https://github.com/SWivid/F5-TTS", source_name="F5-TTS (F5TTS_v1_Base)",
        language=["en", "zh"],
        # Declared by the export itself (`f5_tts_export.SAMPLE_RATE`), so this restates one fact rather
        # than supplying a missing one -- the same relationship Supertonic's entry has to its own.
        sample_rate=24000,
        title="F5-TTS v1 Base",
        summary="F5-TTS's flow-matching voice-cloning TTS model, exported for loom.cpp. Takes a "
                "reference clip, its transcript and the text to speak; encodes characters itself.",
        limitations=
            "**It clones a voice, so it needs one.** Every call takes a reference clip at 24 kHz, the "
            "transcript of that clip, and the text to speak -- the model in-fills one spectrogram "
            "whose first frames are the reference, so there is no way to synthesise without a prompt.\n\n"
            "**The door is `text2speech.infer(text, reference=, reference_text=)`.** It joins the "
            "transcript to the text and passes the "
            "file's own inputs: `waveform` (the clip, mono, 24 kHz), `text_ids` (the transcript's ids, a "
            "space, then the text's) and `n_ref_text` (how many of those ids are the transcript -- the "
            "duration estimate is a ratio of the two lengths, and nothing in the ids marks the join). "
            "Text alone is refused: this model has no voice of its own. "
            "`loom_cli --wav ref.wav --ref-text \"...\" --prompt \"...\" --out out.wav` does the same "
            "from the shell. Optional knobs: `n_steps`, `cfg_scale`, `sway_coef`, `speed`, `duration` "
            "(total frames), `seed`.\n\n"
            "**Chinese needs pinyin conversion this file cannot do.** F5-TTS's own front end runs "
            "`rjieba` word segmentation and `pypinyin` before a single id is looked up. What ships "
            "here is the character table, which reproduces that function exactly for ordinary "
            "space-separated English prose (2000/2000 generated sentences) and differs by one "
            "inserted space for text carrying multi-character punctuation runs (`--`, `...`) or "
            "hyphen-joined digit groups (`2026-09-18`). Text containing CJK is refused by name; pass "
            "ids from the reference's own `convert_char_to_pinyin` instead.\n\n"
            "**The default duration is an estimate, not a prediction.** There is no duration model: "
            "the frame count is the reference clip's own characters-per-frame rate applied to the "
            "text to speak, and `duration` overrides it when the result is clipped or padded.",
    ),
    ModelCard(
        slug="chatterbox", checkpoint=Path("chatterbox"),
        export_task="text-to-speech", export_model="chatterbox", task_type="text-to-speech",
        takes_text=True,
        base_repo="ResembleAI/chatterbox", license_id="mit",
        source_url="https://github.com/resemble-ai/chatterbox", source_name="Chatterbox (English)",
        language=["en"],
        # Declared by the export (`chatterbox_export.SAMPLE_RATE`), restated here like F5-TTS's.
        sample_rate=24000,
        title="Chatterbox (English)",
        summary="Resemble AI's Chatterbox TTS (English), exported for loom.cpp: a Llama token model "
                "and a flow-matching decoder in one file. Encodes text itself and has a built-in voice.",
        limitations=
            "**No watermark.** Resemble AI's own package runs every output through Perth, an "
            "imperceptible neural watermark that lets synthetic speech be detected later. This export "
            "does NOT include it, deliberately: Perth is a separate neural model applied after "
            "synthesis, and this build targets local inference and small devices, where a smaller, "
            "faster model is the point. Audio from this file therefore carries no watermark and "
            "cannot be identified as synthetic by Perth's detector. If you distribute generated "
            "speech, disclose that it is synthetic yourself.\n\n"
            "**One voice, built in.** Synthesis uses the checkpoint's own default voice (`conds.pt`). "
            "Cloning a new voice needs the voice encoder, the S3 speech tokenizer and CAMPPlus, which "
            "this export does not carry.\n\n"
            "**Sampled by default.** Like the reference, the speech-token model samples (temperature "
            "0.8, min_p 0.05, repetition penalty 1.2, classifier-free guidance 0.5), so two calls "
            "differ; pass `seed` to reproduce one, or `temperature=0` for the deterministic guided "
            "decode the export is verified with (waveform within 2.5e-05 of the reference).\n\n"
            "**English only.** The multilingual and Turbo checkpoints are different models and are "
            "not this file. Event tags such as `[laughter]` and `[sigh]` in the text are passed to "
            "the model as the reference passes them.",
    ),
    ModelCard(
        slug="plamo-3-translate-0.8b", checkpoint=Path("plamo-3-translate-0.8b"),
        export_task="text-generation", export_model="plamo3", task_type="text-generation",
        pipeline_tag="translation", snippet="text-generation-translate",
        base_repo="pfnet/plamo-3-translate-0.8b", license_id="other",
        source_url="https://huggingface.co/pfnet/plamo-3-translate-0.8b",
        source_name="PLaMo 3 Translate 0.8B",
        language=["ja", "en", "zh", "ko", "fr", "de", "es", "ru", "ar", "hi", "vi", "th", "id"],
        title="PLaMo 3 Translate 0.8B",
        summary="Preferred Networks' PLaMo 3 Translate 0.8B, exported for loom.cpp: a 0.8B translation model "
                "for 60 languages with its own tokenizer, sliding-window attention and the PFML3 prompt "
                "(source/target language, context, glossary, polite/plain Japanese, history) built in the file.",
        limitations=
            "**Licence.** PLaMo Community License: personal and non-commercial use is free; commercial use "
            "needs registration with PFN (revenue up to 1 billion yen) or a separate agreement above it. "
            "Read the licence before deploying this file.\n\n"
            "**Prompting.** Use `text2text.translate(text, target_lang=...)`, which builds PFML3 from your "
            "arguments the way the checkpoint's chat template does; `infer` continues raw ids. Greedy by "
            "default, as the model card recommends.\n\n"
            "**Context length.** The export allocates a 4096-token cache; keep source, history, context and "
            "glossary within it (the checkpoint itself takes up to 32k).",
    ),
    ModelCard(
        slug="omnivoice", checkpoint=Path("omnivoice"), venv="ovos",
        export_requires=upstream_package("omnivoice", "LOOM_OMNIVOICE_REPO"),
        export_task="text-to-speech", export_model="omnivoice", task_type="text-to-speech",
        takes_text=True,
        base_repo="k2-fsa/OmniVoice", license_id="cc-by-nc-4.0",
        source_url="https://github.com/k2-fsa/OmniVoice", source_name="OmniVoice",
        language=["multilingual"],
        # Declared by the export (the codec's own `sample_rate`), restated here like Chatterbox's.
        sample_rate=24000,
        title="OmniVoice",
        summary="k2-fsa's OmniVoice, exported for loom.cpp: a masked-diffusion TTS for 600+ languages, "
                "a bidirectional Qwen3-0.6B that fills in HiggsAudio-v2 codec tokens in 32 steps, with the "
                "codec's decoder and encoder in the same file. Voice design from a description, voice "
                "cloning from a clip and its transcript, or the model's own voice.",
        limitations=
            "**Non-commercial weights.** The checkpoint is CC-BY-NC 4.0 because of its training data "
            "(e.g. Emilia); the upstream code is Apache-2.0. Do not use this file commercially, and "
            "never to impersonate a real person without their consent.\n\n"
            "**A female English voice unless you say otherwise.** A call that names no voice -- no "
            "`instruct`, no `reference` -- is described as `\"female\"` (the file's `tts.default_instruct`), "
            "and one that names no language speaks English (`tts.default_language`); pass `instruct=`, "
            "`reference=` or `language=` (a code from `model.contract[\"languages\"]`) for anything else. "
            "Upstream's own default is no description at all, and that voice is not speech on a short "
            "prompt: \"hello world\" came out as music or static on 13 of 13 seeds, where `\"female\"` "
            "said it on 14 of 14.\n\n"
            "**Slow on a CPU.** Every one of the 32 steps runs the whole 28-layer stack over the prompt "
            "and the target twice (classifier-free guidance), so a sentence takes tens of seconds on a "
            "laptop CPU; use a GPU for interactive work. Fewer steps (`n_steps`) trade quality for "
            "speed.\n\n"
            "**Streams a text chunk at a time.** Nothing exists before a run's last step, so the stream "
            "yields one piece per text chunk (upstream cuts texts longer than ~30 s into ~15 s chunks; "
            "`chunk_threshold` and `chunk_duration` cut earlier). Each streamed piece is levelled and "
            "silence-trimmed on its own, where the one pass does both over the whole.\n\n"
            "**Not ported:** upstream's opt-in text normalization (numbers, dates), automatic "
            "transcription of a reference clip (pass `reference_text`), and sampling the ids "
            "(`class_temperature`, off by default upstream). The reference clip must be mono 24 kHz.",
    ),
    ModelCard(
        slug="pocket-tts", checkpoint=Path("pocket-tts/languages/english_2026-09"),
        export_task="text-to-speech", export_model="pocket-tts", task_type="text-to-speech",
        export_requires=pocket_tts_reference("3.2.0", "3.2.0"),
        takes_text=True, snippet="text-to-speech-with-vocab-variants",
        base_repo="kyutai/pocket-tts", license_id="cc-by-4.0",
        source_url="https://github.com/kyutai-labs/pocket-tts", source_name="Pocket TTS (English, 2026-09)",
        language=["en"],
        # Declared by the export (`pocket_tts_export.SAMPLE_RATE`), restated here like Chatterbox's.
        sample_rate=24000,
        title="Pocket TTS (English)",
        summary="Kyutai's Pocket TTS (English, 2026-09 release), exported for loom.cpp: a 100M-parameter "
                "flow language model over Mimi codec latents, in two precisions. Encodes text itself and has "
                "a built-in voice.",
        variants=[
            ("F32", "full precision, 405 MB: the parameters unmodified, the file verified against the "
                    "reference (see Known limitations)."),
            # WER: whisper-small (the card gate's oracle) over 20 Harvard sentences x seeds 1-3, x86,
            # loom-py-rt 1.0.0rc18, 2026-10-21: F32 0.21% (1 word in 60 syntheses), Q8_0_PC 1.05% (5);
            # the user's bar was F32 + 1 pp. Speeds: equal work (60 frames, EOS disarmed, 28 text ids,
            # the alba voice) -- Pi 4: loom.cpp scripts/bench_driver.cpp vs bench_pocket_onnx.py
            # (onnxruntime 1.28.0 PyPI, KevinAHM/pocket-tts-onnx @58a6d00), 4 threads, 5 paired
            # rounds cooled to 60 C: loom F32 9.50 s / Q8_0_PC 5.32 s, onnxruntime fp32 18.97 s / int8 14.17 s
            # (medians); Pi Zero W: one process per run, rc18 armv6 wheel, Q8_0_PC 115.0 s (median of 3
            # first calls; 79 weights in CPU_ARMV6_I8); its F32 file (405 MB) exceeds the board's 427 MB.
            ("Q8_0_PC", "130 MB. The projection weights in int8 with one scale per output channel "
                        "(`--quantize Q8_0_PC`), which a Raspberry Pi Zero's int8 kernels read directly; "
                        "the codec's few wider convolutions are block Q8_0. Word error rate under "
                        "whisper-small 1.05% against F32's 0.21% (60 syntheses: 20 Harvard sentences, "
                        "3 seeds). For 4.8 s of speech a Raspberry Pi 4 (4 threads) takes 5.3 s, against 9.5 s "
                        "at F32 and 14.2 s for onnxruntime 1.28 on a community int8 ONNX export; a Pi Zero "
                        "takes 115 s, and cannot hold the F32 file at all. The voice files fit both files."),
        ],
        usage_extra="""### Choosing a voice

The file carries one voice, `alba`, and uses it when you name none. The other 25 of Kyutai's voices
ship in this repo as voice files under `voices/`, and a name is enough -- it is fetched from this repo
the first time:

```python
print(model.voices)                          # the built-in one first, then the voice files

audio = model.text2speech.infer("Hello there.", voice="marius")
audio.save("marius.wav")
```

A voice file is the model's own state after hearing the speaker, stamped with a fingerprint of these
weights, so it only fits this model: loom refuses one made for a different release rather than
producing speech that never stops. `voice=` also takes a path to a voice file of your own.

| voice | licence of the recording | voice | licence of the recording |
|---|---|---|---|
| `alba` (built in) | CC-BY-4.0 | `javert` | CC0-1.0 |
| `anna` | CC-BY-4.0 | `jean` | **CC-BY-NC-4.0 (non-commercial)** |
| `azelma` | CC-BY-4.0 | `juergen` | not stated by Kyutai |
| `bill_boerst` | CC0-1.0 | `lola` | CC0-1.0 |
| `caro_davy` | CC0-1.0 | `marius` | CC0-1.0 |
| `charles` | CC-BY-4.0 | `mary` | CC-BY-4.0 |
| `cosette` | **CC-BY-NC-4.0 (non-commercial)** | `michael` | CC-BY-4.0 |
| `eponine` | CC-BY-4.0 | `paul` | CC-BY-4.0 |
| `estelle` | CC0-1.0 | `peter_yearsley` | CC0-1.0 |
| `eve` | CC-BY-4.0 | `rafael` | not stated by Kyutai |
| `fantine` | CC-BY-4.0 | `stuart_bell` | CC0-1.0 |
| `george` | CC-BY-4.0 | `vera` | CC-BY-4.0 |
| `giovanni` | CC0-1.0 | | |
| `jane` | CC-BY-4.0 | | |

Licences are per [`kyutai/tts-voices`](https://huggingface.co/kyutai/tts-voices)' README, by the
dataset each recording comes from; every file also records its own (`loom.voice.license`,
`loom.voice.origin`). CC-BY voices need attribution to their source dataset or speaker.""",
        extra_files=[
            "`voices/*.gguf` -- Kyutai's other predefined voices as loom voice files, converted "
            "unchanged from `kyutai/pocket-tts`'s `languages/english_2026-09/embeddings/` by "
            "`loom_exporter.pocket_tts_voices`. Only needed to pick a voice other than `alba`.",
        ],
        limitations=
            "**Kyutai's use restrictions apply.** The upstream release prohibits, among other things, "
            "voice impersonation or cloning without explicit and lawful consent, and presenting "
            "generated audio as a genuine recording of a real person. They travel with the weights.\n\n"
            "**One voice is built in (`alba`); the other 25 are voice files** under `voices/`, "
            "selected with `voice=` (see above). A voice is the model's own attention state after "
            "hearing the speaker, so a voice file only fits these weights, and loom refuses one made "
            "for another release. Each voice's licence is its RECORDING's, not the model's -- two are "
            "non-commercial -- and the table above lists them. Cloning a voice from a recording needs "
            "the Mimi encoder, which this export does not carry; a state you saved yourself with "
            "`pocket-tts export-voice` converts with `python -m loom_exporter.pocket_tts_voices "
            "--from`.\n\n"
            "**Sampled by default**, at the checkpoint's own temperature (0.3), so two calls differ; "
            "pass `seed` to reproduce one. The F32 file is verified against the reference with its random "
            "draws pinned: within 1.8e-06 rms of the reference waveform step for step.\n\n"
            "**Long text is split, as the reference splits it**: into sentence chunks of at most 50 "
            "tokens, each generated separately from the same voice and joined. A single sentence "
            "longer than that is cut at its commas.\n\n"
            "**English only.** Kyutai's other languages are separate checkpoints and are not this file.",
    ),
    *[pocket_tts_small_card(size) for size in ("18m", "7m", "2m")],
    ModelCard(
        slug="soprano-1.1-80m", checkpoint=Path("soprano-1.1-80m"),
        export_task="text-to-speech", export_model="soprano", task_type="text-to-speech",
        takes_text=True,
        base_repo="ekwek/Soprano-1.1-80M", license_id="apache-2.0",
        source_url="https://github.com/ekwek1/soprano", source_name="Soprano 1.1 (80M)",
        language=["en"],
        # Declared by the export (`soprano_export.SAMPLE_RATE`), restated here like Pocket-TTS's.
        sample_rate=32000,
        title="Soprano 1.1 (80M)",
        summary="Soprano-1.1-80M, exported for loom.cpp: an 80M-parameter Qwen3 language model whose "
                "hidden states drive a Vocos decoder, 32 kHz. Encodes text itself; one voice.",
        limitations=
            "**One voice.** Soprano has no speaker conditioning; every call speaks in the voice it was "
            "trained on.\n\n"
            "**Practically deterministic, as the reference is.** The reference samples at temperature "
            "0.001 (its `temperature=0` is replaced by 0.001), top-k 50, top-p 0.95 and repetition "
            "penalty 1.2, which picks the most likely token unless two are within a hair of each other -- "
            "and then either may come out, so two calls can differ in a word's delivery now and then. "
            "These are the file's defaults too; pass `seed` to reproduce a call, or `temperature=0` for "
            "the deterministic decode the export is verified with: the reference's tokens exactly, and "
            "its waveform within 4.7e-05 over a 13.6-second, two-sentence text.\n\n"
            "**The text is normalised the reference's way, and long text is split into sentences.** "
            "Numbers, dates, times, money, abbreviations and symbols are spelled out by Soprano's own "
            "English normaliser (shipped in the file and identical to the reference on 20,000 test "
            "texts), and its quirks come with it: `2026` is read as a year (\"twenty twenty-six\"), and "
            "a pound sign becomes \"P S\". Each sentence (short ones are merged into a neighbour) is "
            "generated separately and the audio joined; one generation stops at 512 tokens, about 32 "
            "seconds.\n\n"
            "**English only.**",
    ),
    ModelCard(
        slug="lfm2.5-audio-1.5b-tts", checkpoint=Path("lfm2.5-audio-1.5b"),
        export_task="text-to-speech", export_model="lfm2.5-audio-tts", task_type="text-to-speech",
        takes_text=True,
        base_repo="LiquidAI/LFM2.5-Audio-1.5B", license_id="other",
        license_name="LFM Open License v1.0",
        license_url="https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE",
        language=["en"],
        # Declared by the export (`lfm25_audio_export.TTS_SAMPLE_RATE`): the detokenizer's 24 kHz.
        sample_rate=24000,
        title="LFM2.5-Audio-1.5B (text to speech)",
        summary="Liquid AI's LFM2.5-Audio-1.5B as a speech synthesizer, exported for loom.cpp: the LFM2.5 "
                "hybrid LM drawing Mimi-codebook frames through its depthformer, and its LFM2-based "
                "detokenizer. Encodes text itself; four voices.",
        usage_extra="""### Choosing a voice

The model's voices are the four system prompts its README names. The file speaks as `us_male` when you
name none; the other three ship in this repo as voice files under `voices/`, and a name is enough:

```python
print(model.voices)                          # the built-in one first, then the voice files

audio = model.text2speech.infer("Hello there.", voice="uk_female")
audio.save("uk_female.wav")
```

| voice | the system prompt it stands for |
|---|---|
| `us_male` (built in) | "Perform TTS. Use the US male voice." |
| `us_female` | "Perform TTS. Use the US female voice." |
| `uk_male` | "Perform TTS. Use the UK male voice." |
| `uk_female` | "Perform TTS. Use the UK female voice." |""",
        extra_files=[
            "`voices/*.gguf` -- the README's other three voices as loom voice files (each is its system "
            "prompt's ids), written by `loom_exporter.lfm25_audio_voices`. Only needed to pick a voice "
            "other than `us_male`.",
        ],
        limitations=(
            "**The text-to-speech door only.** LFM2.5-Audio also transcribes (a separate file, "
            "`lfm2.5-audio-1.5b-asr`) and chats speech-to-speech (interleaved generation, not exported).\n\n"
            "**Sampled by default**, as the README's TTS call samples: each frame's codes at temperature "
            "0.8, top-k 64; the text before and after the speech is greedy. Two calls differ; pass `seed` "
            "to reproduce one, or `temperature=0` for the greedy decode the export is verified with -- every "
            "frame's codes as liquid-audio draws them, and the waveform within 4.1e-06.\n\n"
            "**One generation per call, up to about 80 s of speech** (1024 steps); split long text into "
            "sentences.\n\n"
            "**English only.**"
        ),
    ),
    ModelCard(
        slug="voxcpm2", checkpoint=Path("voxcpm2"),
        export_task="text-to-speech", export_model="voxcpm2", task_type="text-to-speech",
        takes_text=True,
        base_repo="openbmb/VoxCPM2", license_id="apache-2.0",
        source_url="https://github.com/OpenBMB/VoxCPM", source_name="VoxCPM2",
        language=["en", "zh", "ar", "my", "da", "nl", "fi", "fr", "de", "el", "he", "hi", "id", "it", "ja", "km",
                  "ko", "lo", "ms", "no", "pl", "pt", "ru", "es", "sw", "sv", "tl", "th", "tr", "vi"],
        # Declared by the export (`voxcpm2_export.SAMPLE_RATE`): the AudioVAE decodes at 48 kHz.
        sample_rate=48000,
        title="VoxCPM2",
        summary="OpenBMB's VoxCPM2, exported for loom.cpp: a 2B diffusion-autoregressive TTS over "
                "continuous AudioVAE latents, 30 languages, 48 kHz. Encodes text itself.",
        usage_extra="""### Designing a voice

VoxCPM2 has no built-in speaker: every call invents a voice to fit the text. To steer it, describe the
voice in parentheses at the start of the text -- the description is not spoken:

```python
designed = "(A calm older man, speaking slowly)Welcome back. The results are in."
model.text2speech.infer(designed, seed=7).save("designed.wav")
```

Pass `seed` to get the same voice again.""",
        limitations=
            "**No voice cloning in this file.** The reference clones a voice from a recording through its "
            "AudioVAE's encoder, which this export does not carry. Voices are zero-shot or designed in the "
            "text (see above).\n\n"
            "**Sampled, so two calls differ.** Each 160 ms patch of audio starts from a random draw, "
            "integrated over 10 guided steps (CFG-Zero\\*, guidance 2.0). Pass `seed` to reproduce a call. "
            "Verified against the reference with its draws pinned: within 1.2e-06 rms of its latents step "
            "for step.\n\n"
            "**Large, and slow on a small CPU.** 2.3B parameters: 9.3 GB at F32. On a 2-core x86 laptop a "
            "second of 48 kHz audio takes about 20 seconds.\n\n"
            "**A run that never stops is retried**, as the reference retries it: a generation that uses its "
            "whole length budget (six patches per text token) is drawn again, up to three times.",
    ),
    ModelCard(
        slug="fun-cosyvoice3-0.5b", checkpoint=Path("fun-cosyvoice3-0.5b-2512"),
        export_task="text-to-speech", export_model="cosyvoice3", task_type="text-to-speech",
        takes_text=True,
        base_repo="FunAudioLLM/Fun-CosyVoice3-0.5B-2512", license_id="apache-2.0",
        source_url="https://github.com/FunAudioLLM/CosyVoice", source_name="CosyVoice",
        language=["zh", "en", "ja", "ko", "de", "es", "fr", "it", "ru"],
        # Declared by the export (`cosyvoice3_export.SAMPLE_RATE`): CausalHiFT decodes at 24 kHz.
        sample_rate=24000,
        title="Fun-CosyVoice3 0.5B",
        summary="FunAudioLLM's Fun-CosyVoice3-0.5B-2512, exported for loom.cpp: a Qwen2-0.5B speech-token "
                "LM, a flow-matching DiT and a HiFT vocoder, 9 languages, 24 kHz. Encodes text itself.",
        # The cloning example loads the reader's own voice file, so the model-card gate stops at it as a
        # file the reader supplies -- after grading the default voice's audio above, which is the point
        # of putting it second. It binds no `audio`, so what the gate grades stays "hello world".
        usage_extra="""### Cloning a voice

A voice is a few seconds of a speaker plus what they say, turned ONCE into a small voice file by the
reference's own front end -- that step needs two ONNX models this GGUF does not carry, so it runs in
Python with the upstream checkpoint:

```sh
python -m loom_exporter.cosyvoice3_voices Fun-CosyVoice3-0.5B-2512 -o voices \\
    --wav me.wav --text "What the clip says, word for word." --name me --license "CC0-1.0"
```

Then pass it by path (or by name, for a file under `voices/` beside the model):

```python
model.text2speech.infer("hello world", voice="voices/me.gguf", seed=7).save("me.wav")
```

A voice file is stamped with a fingerprint of the weights it was made for, and a file made for other
weights is refused by name. The clip must be 16 kHz or more and at most 30 s; the licence is the
recording's, which is why `--license` is required.""",
        limitations=
            "**One voice is built in, computed when the file was exported.** The release ships no speaker "
            "table; the file carries the voice every example in the release's README uses "
            "(`asset/zero_shot_prompt.wav` from the Apache-2.0 CosyVoice repository, a Mandarin speaker, "
            "with its transcript), encoded ONCE by the release's own ONNX speech tokenizer and speaker "
            "encoder. English and the other languages are spoken in that voice cross-lingually. Other "
            "voices are voice files (see \"Cloning a voice\"): making one needs those ONNX models and "
            "Python once, using one needs neither.\n\n"
            "**Text is normalised by the reference's rules, not its FST normaliser.** Digits are spelled "
            "out, Chinese punctuation is mapped, and a paragraph is split into sentence-sized pieces that "
            "are generated one after another and joined -- matching the reference's own `text_normalize` "
            "id for id when `wetext` is not installed. With `wetext` installed the reference reads dates, "
            "money and units as words; this file spells their digits one number at a time.\n\n"
            "**Sampled, so two calls differ.** The LM samples every speech token (top-k 25, top-p 0.8, "
            "with the reference's repetition-aware redraw). Pass `seed` to reproduce a call. Verified "
            "against the reference with its draws pinned: the same 76 tokens, and a waveform within the "
            "reference's own float32-vs-float64 spread.\n\n"
            "**Needs loom 1.0.0-rc11 or later.** An older engine ignores three sampler options this file "
            "uses and samples differently without saying so.\n\n"
            "**Slow on a small CPU.** 3.4 GB at F32; on a 2-core x86 laptop a second of audio takes 16-20 "
            "seconds.",
    ),
    ModelCard(
        slug="voxtral-4b-tts-2603", checkpoint=Path("voxtral-4b-tts-2603"),
        export_task="text-to-speech", export_model="voxtral-tts", task_type="text-to-speech",
        takes_text=True,
        base_repo="mistralai/Voxtral-4B-TTS-2603", license_id="cc-by-nc-4.0",
        source_url="https://github.com/vllm-project/vllm-omni", source_name="Voxtral TTS (vLLM-Omni)",
        language=["en", "fr", "es", "pt", "it", "nl", "de", "ar", "hi"],
        # Declared by the export (`voxtral_tts_export.SAMPLE_RATE`): the codec decodes at 24 kHz.
        sample_rate=24000,
        title="Voxtral 4B TTS",
        summary="Mistral's Voxtral-4B-TTS-2603, exported for loom.cpp: a 3.4B Ministral backbone over frames "
                "of audio codes, a flow-matching acoustic head and a causal codec, 9 languages, 24 kHz. "
                "Encodes text itself and has a built-in voice.",
        usage_extra="""### Choosing a voice

The file carries one voice, `casual_male`, and uses it when you name none. Mistral's other 19 preset
voices ship in this repo as voice files under `voices/`, and a name is enough -- it is fetched from this
repo the first time:

```python
print(model.voices)                          # the built-in one first, then the voice files

audio = model.text2speech.infer("Hello world.", voice="neutral_female")
audio.save("neutral_female.wav")
```

Pick a voice in the language you are speaking (`voice="fr_female"` for French, and so on): each preset
was recorded in one. A voice is the rows the
model reads in place of a reference recording, stamped with a fingerprint of these weights, so it only
fits this model and loom refuses one made for another.

| voices | language |
|---|---|
| `casual_male` (built in), `casual_female`, `cheerful_female`, `neutral_male`, `neutral_female` | English |
| `fr_male`, `fr_female` | French |
| `es_male`, `es_female` | Spanish |
| `de_male`, `de_female` | German |
| `it_male`, `it_female` | Italian |
| `pt_male`, `pt_female` | Portuguese |
| `nl_male`, `nl_female` | Dutch |
| `ar_male` | Arabic |
| `hi_male`, `hi_female` | Hindi |

Every voice is **CC BY-NC 4.0**, like the model: Mistral's card says the references come from the EARS,
CML-TTS, IndicVoices-R and Arabic Natural Audio datasets.""",
        extra_files=[
            "`voices/*.gguf` -- Mistral's other preset voices as loom voice files, converted unchanged from "
            "`mistralai/Voxtral-4B-TTS-2603`'s `voice_embedding/*.pt` by `loom_exporter.voxtral_tts_voices`. "
            "Only needed to pick a voice other than `casual_male`.",
        ],
        limitations=
            "**Non-commercial (CC BY-NC 4.0).** The weights and every voice carry the licence of the "
            "voice recordings they were built from, per Mistral's own card.\n\n"
            "**Preset voices only; no voice cloning.** Mistral's open checkpoint ships no codec encoder, "
            "which is what turns a recording into a voice, so this file has none either (upstream says "
            "the same of its own release). The 20 presets are the built-in `casual_male` and 19 voice "
            "files under `voices/`.\n\n"
            "**Sampled, so two calls differ.** Each 80 ms frame's acoustic half starts from a random "
            "draw, integrated over 7 guided steps (classifier-free guidance 1.2, the reference's "
            "default); its semantic half is the most likely code. Pass `seed` to reproduce a call. "
            "Verified against the reference (vLLM-Omni's own flow head and codec) with its draws pinned: "
            "the same codes for all 142 frames of an 11 s sentence, and a waveform within 2e-08 rms. "
            "Like the reference, it occasionally keeps talking after the sentence; another `seed` "
            "fixes it.\n\n"
            "**Large, and slow on a CPU.** 4B parameters: 16 GB at F32, about 17 GB of RAM to run. On a "
            "24-core x86 desktop a second of audio takes about 5.5 seconds; a 4-bit build is not "
            "published yet. One call speaks up to 2048 frames (164 s), and long text is not split.\n\n"
            "**Needs loom 1.0.0-rc11 or later.** The text front end is Mistral's Tekken tokenizer, which "
            "older engines refuse by name rather than tokenize differently.",
    ),
    ModelCard(
        slug="speecht5-tts", checkpoint=Path("speecht5-tts"),
        export_task="text-to-speech", export_model="speecht5", task_type="text-to-speech",
        takes_text=True,
        base_repo="microsoft/speecht5_tts", license_id="mit",
        source_url="https://github.com/microsoft/SpeechT5", source_name="SpeechT5 (TTS)",
        language=["en"],
        # Declared by the export (`speecht5_export.SAMPLE_RATE`): HiFi-GAN decodes at 16 kHz.
        sample_rate=16000,
        title="SpeechT5 TTS",
        summary="Microsoft's SpeechT5 text-to-speech model with its HiFi-GAN vocoder, exported for loom.cpp: "
                "a text encoder and an autoregressive decoder that predicts mel-spectrogram frames, 16 kHz. "
                "Encodes text itself and has a built-in voice.",
        usage_extra="""### Choosing a voice

The file carries one voice, `slt` (CMU ARCTIC, US female), and uses it when you name none. All seven
CMU ARCTIC speakers ship in this repo as voice files under `voices/` (`slt.gguf` is the same x-vector
the file carries), and a name is enough -- it is fetched from this repo the first time:

```python
print(model.voices)                          # the built-in one first, then the voice files

audio = model.text2speech.infer("Hello world.", voice="bdl")
audio.save("bdl.wav")
```

| voice | speaker |
|---|---|
| `slt` (built in) | US female |
| `clb` | US female |
| `bdl` | US male |
| `rms` | US male |
| `awb` | Scottish male |
| `jmk` | Canadian male |
| `ksp` | Indian male |

A SpeechT5 voice is a 512-number speaker embedding (an x-vector from SpeechBrain's
`spkrec-xvect-voxceleb`), so any x-vector from that extractor works, including one of your own voice.
Save it with numpy and convert it:

```bash
python -m loom_exporter.speecht5_voices microsoft/speecht5_tts -o voices \\
    --from my_xvector.npy --name me --license "CC0-1.0"
```

Then pass `voice="voices/me.gguf"`. The CMU ARCTIC recordings are "free for use for any purpose
(commercial or otherwise)" provided Carnegie Mellon University's copyright notice is kept; every voice
file records its licence and origin (`loom.voice.license`, `loom.voice.origin`).""",
        extra_files=[
            "`voices/*.gguf` -- the seven CMU ARCTIC speakers' x-vectors as loom voice files, from "
            "`Matthijs/cmu-arctic-xvectors` (each speaker's `arctic_a0508` utterance) by "
            "`loom_exporter.speecht5_voices`. Only needed to pick a voice other than the built-in `slt`.",
        ],
        limitations=
            "**One file holds both models.** SpeechT5 predicts mel spectrograms; the waveform comes "
            "from `microsoft/speecht5_hifigan`, which this export carries in the same GGUF. Both are MIT.\n\n"
            "**Every frame depends on a random draw.** SpeechT5 keeps its decoder prenet's dropout ON "
            "at inference (a Tacotron 2 choice). loom-py seeds it with 0 unless you pass `seed`, so the "
            "same call gives the same audio and another `seed` gives another take. Verified against transformers' `generate_speech` with the draws pinned: "
            "the same number of frames and a waveform within 6e-06 rms.\n\n"
            "**Numbers are spelled out for you** (`$15,000.50` is read \"fifteen thousand point five zero "
            "dollars\"): the vocabulary has no digits, so the file carries the reference's own number "
            "normaliser (`SpeechT5Tokenizer(normalize=True)`), which loom runs before tokenizing. It "
            "needs loom 1.0.0-rc12 or later; on rc11 and earlier a number reaches the model as "
            "an unknown token, as it does upstream by default.\n\n"
            "**English only**, trained on LibriTTS. Stops on the model's own stop head, at most ten "
            "decoder steps (20 frames, 0.32 s) per input character.",
    ),
    ModelCard(
        slug="supertonic-2", checkpoint=Path("/home/flavio/Dev/supertonic-tts/assets/pt"),
        export_task="text-to-speech", export_model="supertonic", task_type="text-to-speech",
        takes_text=True,
        base_repo="Supertone/supertonic-2", license_id="other",
        license_name="OpenRAIL-M", license_url="https://huggingface.co/Supertone/supertonic-2/blob/main/LICENSE",
        language=["en", "ko", "es", "pt", "fr"],
        # The one TTS model here whose GGUF already declares its own rate, so this only restates it:
        # `supertonic_export.DEC_SAMPLE_RATE`, the rate its `decoder` emits at.
        sample_rate=44100,
        title="Supertonic 2",
        summary="Supertone's Supertonic 2 on-device TTS model, exported for loom.cpp. Encodes text "
                "itself -- no external phonemiser needed.",
        limitations=
            "**One synthesis call carries at most `model.hparam(\"txt_len\")` ids** -- 512 in this "
            "export, roughly 490 characters once the `<lang>...</lang>` wrap and the inserted final "
            "period are counted, so a short paragraph. Anything shorter is padded and masked by the "
            "driver, so any count up to the ceiling synthesizes correctly; anything longer has to be "
            "split by the caller, and this export deliberately does not do that for you (where a "
            "sentence may be broken is a text-domain decision, not a model contract). The text length "
            "is *fixed* rather than dynamic for two independent reasons -- a single dynamic-length "
            "symbol per graph, and a relative-position windowing step that cannot be traced "
            "dynamically -- so the graphs are traced at several widths and the driver runs the "
            "smallest that fits your text. Short text therefore does not pay for the ceiling.\n\n"
            "**One voice is built in.** `infer` uses it when you pass no style, and takes any other "
            "voice as a `style_ttl`/`style_dp` pair. What this export does *not* carry is the two "
            "style encoders, so it cannot derive a style from your own audio -- cloning a new voice "
            "needs the upstream checkpoint. Selecting among existing voices does not.",
        usage_extra="""### Choosing a voice

This file embeds one voice (`F1`) and uses it whenever no style is passed. Nine more ship in this repo
under `voice_styles/`:

```python
import json
from huggingface_hub import hf_hub_download

path = hf_hub_download("loom-ai-org/supertonic-2-loom", filename="voice_styles/M1.json")
style = json.load(open(path))

# Each file holds two embeddings, stored with a leading batch axis: style_ttl is (1, 50, 256) and
# style_dp is (1, 8, 16). `infer` takes them flat, so drop the batch axis and concatenate the rows.
flatten = lambda entry: [v for row in entry["data"][0] for v in row]
style_ttl = flatten(style["style_ttl"])   # 50 * 256 = 12800 floats
style_dp = flatten(style["style_dp"])     #  8 *  16 =   128 floats

# The door passes any input it does not name straight to the model, so a style rides along with the
# text -- and what comes back is still `loom.Audio`, at the file's own rate.
audio = model.text2speech.infer("hello world", style_ttl=style_ttl, style_dp=style_dp, seed=1234)
audio.save("m1.wav")
```

The two arguments travel together: pass neither for the built-in voice, or both to select another. A
different voice predicts a different duration, so the waveform generally changes length as well as
timbre.

Plain lists are fine -- this package has no runtime dependencies and accepts any sequence of floats, so
`numpy.asarray(...).ravel()` works equally well if numpy is already around.""",
        extra_files=[
            "`voice_styles/*.json` -- ten precomputed voices (`F1`-`F5`, `M1`-`M5`), copied unmodified\n"
            "  from the upstream checkpoint. `F1` is also embedded in the GGUF as the default, so these\n"
            "  are only needed to select a different voice. See the usage example above.",
        ],
    ),
    ModelCard(
        slug="vits-piper-en-gb-miro",
        vc4_fuse_off=["vits-piper-en-gb-miro.gguf"],
        checkpoint=Path("/home/flavio/Dev/piper/pipertts_en-GB_miro/epoch=9772-step=1494014.ckpt"),
        export_task="text-to-speech", export_model="vits", task_type="text-to-speech",
        base_repo="OpenVoiceOS/pipertts_en-GB_miro", license_id="other",
        license_name=None, license_url=None,
        language=["en"],
        language_note="upstream declares no `license:` tag; check https://huggingface.co/OpenVoiceOS/pipertts_en-GB_miro "
                       "directly before redistributing",
        # The only one of the five that IS on disk, though not in the `.ckpt` this exports: the Piper
        # voice's `miro_en-GB.onnx.json` declares `audio.sample_rate: 22050`. Per-VOICE rather than
        # per-architecture -- another Piper voice may differ, so this belongs to this catalogue entry.
        sample_rate=22050,
        title="Piper VITS en-GB (miro)", summary="OpenVoiceOS's Piper-compatible VITS en-GB \"miro\" voice, exported for loom.cpp. Takes phoneme ids, not text.",
        copied_files=_IPA_DICT_LEXICON, extra_files=_IPA_DICT_EXTRA_FILES,
        # Measured 2026-10-10: Whisper-small WER on the 30 shortest LibriSpeech-dummy sentences (235
        # words), both framings, three front ends (loom.cpp Retro-081). The espeak-convention fold
        # (ADR-071) made the door WORSE here (25.5% -> 30.2%), so this export declares no phoneme style.
        limitations=(
            "**The best input is espeak-ng's phonemes** (voice `en-gb-x-rp`), the G2P this voice was "
            "trained on. Whisper-small's word error rate on 30 LibriSpeech sentences was 13.2% with "
            "them and 25.5% through the built-in G2P with the ipa-dict lexicon. espeak-ng is GPL-3.0, "
            "which is why it is not bundled.\n\n"
            "**loom 1.0.0-rc17 or later** frames the ids the way Piper's training did, with a blank right "
            "after the start token. Older versions run this file with the earlier framing, a little "
            "less accurately (14.9% and 29.4% on the same test)."
        ),
    ),
    ModelCard(
        slug="styletts2-ljspeech",
        checkpoint=Path("styletts2_model/ckpt/Models/LJSpeech/epoch_2nd_00100.pth"),
        export_task="text-to-speech", export_model="styletts2", task_type="text-to-speech",
        base_repo="yl4579/StyleTTS2-LJSpeech", license_id="mit",
        language_note="the HF repo carries no `license:`/`language:` tags; MIT per the upstream "
                       "GitHub repo's LICENSE (github.com/yl4579/StyleTTS2)",
        language=["en"],
        # From the checkpoint's own `config.yml`: `preprocess_params.sr: 24000`. NOT the `slm.sr: 16000`
        # a few lines above it in the same file -- that is the speech language model discriminator's
        # input rate, used in training only, and it is the wrong number to reach for here.
        sample_rate=24000,
        title="StyleTTS2 (LJSpeech)", summary="yl4579's StyleTTS2 LJSpeech checkpoint, exported for loom.cpp. Takes phoneme ids, not text.",
        copied_files=_IPA_DICT_LEXICON, extra_files=_IPA_DICT_EXTRA_FILES,
    ),
    ModelCard(
        slug="dac-44khz", checkpoint=Path("dac-44khz"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="descript/dac_44khz", license_id="mit", language=[],
        # The HF repo publishes NO `license:` tag and its README is an unfilled template, so the tag
        # here comes from the upstream project -- github.com/descriptinc/descript-audio-codec, whose
        # LICENSE is MIT and whose README says so of the WEIGHTS specifically ("Weights are released
        # as part of this repo under MIT license"), which is the claim that matters for a re-upload.
        # Same shape of gap, and same resolution, as StyleTTS2's entry above.
        language_note="a codec, not a language model: it carries no vocabulary and no language. "
                       "The upstream HF repo carries no `license:` tag; MIT is from the project's own "
                       "LICENSE and its README's explicit statement about the weights.",
        title="DAC 44.1 kHz (decoder)",
        summary="Descript Audio Codec at 44.1 kHz, decode half, exported for loom.cpp. Family 11: "
                "codec tokens in, a waveform out.",
        limitations=(
            "**This is the DECODE half only.** `encode` is audio-in/codes-out -- a different contract "
            "with a different modality pair -- and no model that decodes through this codec ever calls "
            "it, so exporting it would be weight in the file for a door nothing opens. To go the other "
            "way, use the upstream checkpoint.\n\n"
            "It takes **9 code streams per frame at 86.13 frames per second**, and one frame decodes "
            "to 512 samples. Codes from a different codec -- or from DAC at a different sample rate -- "
            "are integers in the right range and produce noise rather than an error.\n\n"
            "**It does not undo a delay pattern.** An AR model that emits these codes typically offsets "
            "stream *k* by *k* steps; realigning them is a property of that model, not of the codec, so "
            "feed it aligned codes."
        ),
    ),
    ModelCard(
        slug="encodec-32khz", checkpoint=Path("encodec-32khz"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="facebook/encodec_32khz", license_id="cc-by-nc-4.0", language=[],
        # **The one entry here whose license is not permissive, and it took tracing.** The upstream
        # repo declares NO `license:` tag and its README has no license line. Two candidates: the
        # EnCodec CODE on github.com/facebookresearch/encodec is MIT, and this specific CHECKPOINT was
        # trained as part of MusicGen ("intended to be used in conjunction with the MusicGen models",
        # its own card), whose weights ship CC-BY-NC-4.0. A re-upload is about the weights, so the
        # non-commercial tag is the safe reading and the one used here. Same shape of gap as DAC's and
        # StyleTTS2's entries; different resolution, because the permissive candidate covers the code
        # rather than these weights.
        language_note="a codec, not a language model: it carries no vocabulary and no language. The "
                       "upstream repo carries NO `license:` tag; `cc-by-nc-4.0` follows the MusicGen "
                       "release this checkpoint was trained as part of, which is the stricter of the "
                       "two readings. The EnCodec code itself is MIT, which covers the code and not "
                       "these weights.",
        title="EnCodec 32 kHz (decoder)",
        summary="Meta's EnCodec at 32 kHz -- MusicGen's codec -- decode half, exported for loom.cpp. "
                "Family 11: codec tokens in, a waveform out.",
        limitations=(
            "**This is the DECODE half only.** `encode` is audio-in/codes-out -- a different contract "
            "with a different modality pair -- and no model that decodes through this codec ever calls "
            "it, so exporting it would be weight in the file for a door nothing opens. To go the other "
            "way, use the upstream checkpoint.\n\n"
            "It takes **4 code streams per frame at 50 frames per second**, and one frame decodes to "
            "640 samples. That is the 2.2 kbps bandwidth this checkpoint is configured at; codes from "
            "EnCodec at another bandwidth are a different number of streams and are refused on the "
            "width rather than decoded.\n\n"
            "**Its decoder contains an LSTM, which the engine walks per frame.** The file carries "
            "three graph topologies rather than one, with the recurrence run between them -- the "
            "timestep loop is inside the engine, not in the script, and the whole thing is invisible "
            "from the outside. It is why a clip costs about 0.44x real time here where a purely "
            "convolutional codec is far cheaper: 8.8 ms per frame, flat from 25 frames to 400.\n\n"
            "**It does not undo a delay pattern.** An AR model that emits these codes typically offsets "
            "stream *k* by *k* steps; realigning them is a property of that model, not of the codec, so "
            "feed it aligned codes."
        ),
    ),
    ModelCard(
        slug="snac-24khz", checkpoint=Path("snac-24khz"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="hubertsiuzdak/snac_24khz", license_id="mit", language=[],
        language_note="a codec, not a language model: it carries no vocabulary and no language. "
                       "The upstream repo declares `license: mit` on its own card, and the package "
                       "(github.com/hubertsiuzdak/snac) is MIT too.",
        title="SNAC 24 kHz (decoder)",
        summary="Multi-Scale Neural Audio Codec at 24 kHz, decode half, exported for loom.cpp. "
                "Family 11: codec tokens in, a waveform out -- and the first with its codebooks at "
                "different frame rates.",
        limitations=(
            "**This is the DECODE half only.** `encode` is audio-in/codes-out -- a different contract "
            "with a different modality pair -- and no model that decodes through this codec ever calls "
            "it, so exporting it would be weight in the file for a door nothing opens. To go the other "
            "way, use the upstream checkpoint.\n\n"
            "**A row is one COARSEST frame, and it is 7 ids wide.** SNAC's three codebooks run at "
            "different rates -- `vq_strides` `[4, 2, 1]`, so codebook 0 emits one code where codebook "
            "2 emits four -- and the flat frame-major layout this file takes is one row per coarsest "
            "frame at **11.72 frames per second**, decoding to 2048 samples each. The 7 columns are "
            "**level-major**: column 0 is codebook 0, columns 1-2 are codebook 1's two sub-frames in "
            "order, columns 3-6 are codebook 2's four. An AR model that emits SNAC tokens 7 at a time "
            "(Orpheus and its relatives) may interleave them depth-first instead; rearranging them is "
            "the caller's job, as the delay pattern is.\n\n"
            "**The decode is stochastic, like the model it comes from, and it is seeded.** SNAC's "
            "decoder adds `randn * linear(x)` at four points. A graph cannot draw that itself, so the "
            "driver draws it and passes it in -- seeded from `seed=` and defaulting to a fixed value, "
            "so two runs of the same codes agree unless you ask them not to:\n\n"
            "```python\n"
            "a = model.codes2speech.infer(codes)              # the same waveform every time\n"
            "b = model.codes2speech.infer(codes, seed=99)     # a different draw\n"
            "```\n\n"
            "Dropping the noise instead gives the mean of that distribution, which is 2.4% away in "
            "relative RMS and measurably duller up high; this file does not do that.\n\n"
            "**Its noise floor is reconstructed, not reproduced.** At 0.98 kbps a steady background "
            "hiss in the source comes back slightly modulated -- audible as a slow wave under quiet "
            "passages. That is the upstream model's own behaviour at this bitrate, present in the "
            "reference decoder too, and not something the export introduces.\n\n"
            "**It does not undo a delay pattern.** An AR model that emits these codes typically offsets "
            "stream *k* by *k* steps; realigning them is a property of that model, not of the codec, so "
            "feed it aligned codes."
        ),
    ),
    ModelCard(
        slug="qwen3-tts-12hz-0.6b", checkpoint=Path("qwen3-tts-12hz-0.6b"),
        task_type="text-to-codes", pipeline_tag="text-to-speech", clones_voice=True,
        # The ICL block continues the snippet above (same `model`, `codec`, `reference`) and rebinds
        # `audio`, so the model-card gate grades ICL's audio; the x-vector block above still runs. The
        # transcript is jfk.wav's, the clip the gate stands in for the reader's `reference.wav`.
        usage_extra="""### Cloning with the transcript (ICL)

Upstream's higher-fidelity mode: the clip's transcript and the clip's own codec tokens go into the
prompt, as if the model had just said it. This file draws those tokens itself -- the codec's encoder
rides inside it -- so what you add is the clip again as `ref_audio=` and what it says as `ref_tokens=`.

```python
# What reference.wav says, word for word (this one is JFK's inaugural address, public domain).
reference_text = ("And so, my fellow Americans, ask not what your country can do for you; "
                  "ask what you can do for your country.")
codes = model.text2codes.infer(
    "The quick brown fox jumps over the lazy dog.",
    waveform=reference.tolist(),                  # the speaker's x-vector, as above
    ref_audio=reference.tolist(),                 # the same clip, encoded to codes by this file
    ref_tokens=model.tokenize(reference_text),    # and what it says
    language_id=2050, max_new_tokens=200, seed=1234,
)
audio = codec.codes2speech.infer(codes)
audio.save("icl.wav")
```

A few clear seconds is enough. The clip is used in whole 80 ms codec frames, and those frames count
against the prompt at 12.5 per second.""",
        base_repo="Qwen/Qwen3-TTS-12Hz-0.6B-Base", license_id="apache-2.0",
        language=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        title="Qwen3-TTS 12Hz 0.6B Base",
        summary="Qwen's voice-cloning TTS talker, exported for loom.cpp. Family 10: text and a "
                "reference voice in, neural-codec tokens out -- pair it with "
                "`qwen3-tts-tokenizer-12hz-loom` for audio.",
        limitations=(
            "**This model does not produce audio.** It emits sixteen streams of Qwen3-TTS codec "
            "tokens, and the codec turns those into a waveform -- "
            "[`qwen3-tts-tokenizer-12hz-loom`](https://huggingface.co/loom-ai-org/qwen3-tts-tokenizer-12hz-loom), "
            "which ships inside this same checkpoint upstream. They stay separate because one codec "
            "serves every size and variant of this talker, and because the codes are the useful "
            "intermediate.\n\n"
            "**The voice comes from a reference clip, and there is no speaker table.** This "
            "checkpoint's `spk_id` is empty, so cloning is the only mode: pass `waveform=` and the "
            "speaker encoder extracts an x-vector from it. Pass `x_vector=` instead to reuse one you "
            "already have -- it is 1024 floats and it is the whole of what the voice contributes. "
            "Copies of this file downloaded before 2026-09-29 abort the process on `waveform=`; "
            "download it again.\n\n"
            "**Pass the sentence as it is.** The talker was trained on "
            "`<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n`, and this file "
            "wraps whatever it is given in that template. Ids you have already wrapped yourself -- "
            "`tokens=` that open with `<|im_start|>assistant\\n` -- are passed through as they are, "
            "and so is a reference transcript in ICL mode below.\n\n"
            "**The reference TEXT is used if you pass it -- that is ICL mode.** Upstream's "
            "higher-fidelity clone mode conditions on a transcript of the reference clip plus the "
            "clip's own codec tokens, replayed as if the model had just spoken it. Pass `ref_audio=` "
            "(the same clip, 24 kHz) and `ref_tokens=` (its transcript, tokenized with this model's "
            "own tokenizer) and this file draws those codes itself: the codec's ENCODE half rides "
            "inside this GGUF, since the prompt is its only caller. Pass `ref_code=` instead if you "
            "already hold them, frame-major and sixteen wide. Omit both and you get the x-vector mode "
            "above, which is what the rest of this card describes.\n\n"
            "**A reference clip is used in whole codec frames.** 1920 samples at 24 kHz, 80 ms: the "
            "driver trims to a multiple of that before encoding, so up to 79 ms of the clip's tail is "
            "not heard. Every convolution in the encode stack pads by a length-derived amount that "
            "would not otherwise trace, and on a frame boundary that amount is provably zero.\n\n"
            "**`language_id` is a raw number**, because that is what the checkpoint declares -- "
            "English 2050, Chinese 2055, Spanish 2054, German 2053, Japanese 2058, French 2061, "
            "Korean 2064, Russian 2069, Portuguese 2071, Italian 2070. Omit it and English is "
            "assumed.\n\n"
            "**It samples by default.** The export declares this checkpoint's own decoding -- "
            "`temperature 0.9`, `top_k 50`, `repetition_penalty 1.05`, and a second set for the code "
            "predictor -- so two runs of a sentence give two takes; `seed=` is what pins one. "
            "`temperature=0` decodes greedily and reproduces `transformers` **exactly**: verified at "
            "672 codes over 42 frames, every one identical, and the pair's audio transcribes back to "
            "the sentence it was given.\n\n"
            "**The repetition penalty is not optional here.** `transformers` applies it as a "
            "processor rather than a warper, so it moves a greedy argmax too, and without it this "
            "model never emits its end token -- it runs to `max_new_tokens`. Passing "
            "`repetition_penalty=1.0` turns it off and is a good way to see that.\n\n"
            "**`max_new_tokens` counts audio frames at 12.5 per second**, not decoder steps -- one "
            "frame is sixteen transformer passes here, since a code predictor emits fifteen of the "
            "sixteen codebooks from the talker's hidden state.\n\n"
            "**Generation is slower than the parameter count suggests**, for two reasons that are "
            "this export's rather than the model's. The code predictor runs without a KV cache (it "
            "re-reads its own sixteen-position prefix each step, which is what lets it share a file "
            "with a cached talker), and the attention is materialised as MHA rather than GQA -- "
            "`k_proj`/`v_proj` are duplicated so the key/value head count matches the query's, +69 M "
            "parameters and a doubled cache, because the grouped form does not survive conversion.\n\n"
            "**It is a big download**: 3.9 GB, F32, like the rest of this collection. Nearly a third "
            "of it is the 151936 x 2048 text embedding table. `loom-export --quantize Q8_0` on the "
            "upstream checkpoint packs the eligible weights to about 1.1 GB if you would rather have "
            "that."
        ),
    ),
    ModelCard(
        slug="qwen3-tts-tokenizer-12hz",
        # The `speech_tokenizer/` SUBFOLDER of the talker's checkpoint, not its root: the root is the
        # family-10 LM that emits these codes and exports through `qwen3_tts_export`.
        checkpoint=Path("qwen3-tts-12hz-0.6b/speech_tokenizer"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="Qwen/Qwen3-TTS-12Hz-0.6B-Base", license_id="apache-2.0", language=[],
        language_note="a codec, not a language model: it carries no vocabulary and no language. "
                       "The licence is the talker repo's, since this ships inside it.",
        title="Qwen3-TTS Tokenizer 12 Hz (decoder)",
        summary="Qwen3-TTS's own 12.5 Hz speech tokenizer, decode half, exported for loom.cpp. "
                "Family 11: codec tokens in, a 24 kHz waveform out -- and the family's first leaf "
                "with a transformer in it.",
        limitations=(
            "**This is the DECODE half only**, like every codec in this collection: `encode` is "
            "audio-in/codes-out, a different contract, and no model that decodes through this codec "
            "ever calls it.\n\n"
            "**It decodes in CHUNKS, because its reference does.** `chunked_decode(chunk_size=300, "
            "left_context_size=25)` is what Qwen's own `decode` calls, so past 300 frames -- 24 "
            "seconds -- the model's answer *is* a sequence of bounded calls. Measured on real codes, "
            "a whole-sequence pass is bit-identical to the chunked one through 299 frames and then "
            "parts company: 1.1% relative RMS at 301 and 8.9% at 700. Matching it is also what keeps "
            "this runnable: the decoder attends over the frame axis, so one long call at a 4096-frame "
            "ceiling would build a 4096x4096 score matrix in each of 8 layers.\n\n"
            "**Feed it 16 codes per frame, frame-major**, in codebook order. The talker that produces "
            "them is [`qwen3-tts-12hz-0.6b-loom`](https://huggingface.co/loom-ai-org/qwen3-tts-12hz-0.6b-loom); "
            "both files declare `codec.n_codebooks`, so a mismatched pair says so rather than "
            "producing audio of the wrong duration."
        ),
    ),
    ModelCard(
        slug="dia-1.6b", checkpoint=Path("dia-1.6b"),
        task_type="text-to-codes", pipeline_tag="text-to-speech",
        base_repo="nari-labs/Dia-1.6B", license_id="apache-2.0", language=["en"],
        title="Dia-1.6B",
        summary="Nari Labs' Dia-1.6B dialogue TTS model, exported for loom.cpp. Family 10: text in, "
                "neural-codec tokens out -- pair it with `dac-44khz-loom` for audio.",
        limitations=(
            "**This model does not produce audio.** It emits nine streams of DAC codec tokens, and a "
            "codec turns those into a waveform -- [`dac-44khz-loom`](https://huggingface.co/loom-ai-org/dac-44khz-loom), "
            "which is the codec this checkpoint was trained against. They stay separate because one "
            "codec serves many models like this one, and because the codes are the useful "
            "intermediate. The usage snippet above is the whole of the joining.\n\n"
            "**It samples, and it is high-variance.** The export declares this checkpoint's own "
            "decoding -- `temperature 1.8`, `top_k 50`, `top_p 0.9`, and classifier-free guidance at "
            "`3.0` -- so two runs of the same sentence give two different takes. Some of them are not "
            "the sentence: on the snippet's own text, one seed in four gave it back verbatim, one "
            "gave laughter and two gave near-silence. That is the model rather than the export "
            "(`transformers` behaves identically), which is why the snippet names a seed. **Expect "
            "to try several.**\n\n"
            "Guidance costs a second decoder pass at every step, so generation is about twice the "
            "work of a comparable LM. Pass `guidance_scale=1.0` to turn it off -- faster, and worse.\n\n"
            "`max_new_tokens` counts **audio frames** at 86.13 per second, not decoder steps: the two "
            "differ by this family's delay pattern, which the driver applies and undoes for you. "
            "Reaching the cap forces a clean ending rather than truncating, so a budget that is too "
            "small gives you a complete, shorter utterance.\n\n"
            "**Speaker tags are part of the text.** `[S1]` and `[S2]` are tokens this checkpoint was "
            "trained on and are what make it a dialogue model; text without one is out of "
            "distribution. Non-verbal cues like `(laughs)` work the same way. Voices are not "
            "selectable -- without an audio prompt the model picks one, and the seed is what decides "
            "it.\n\n"
            "**It is a big download**: 6.4 GB, F32, like every other model in this collection. These "
            "are reference exports as much as they are downloads, and one lossy artifact among "
            "seventeen faithful ones is a difference nothing in the file would tell you about. "
            "`loom-export --quantize Q8_0` on the upstream checkpoint packs the eligible weights to "
            "about 1.8 GB if you would rather have that -- it moves the logits slightly, which for a "
            "sampler means a different take rather than a worse one."
        ),
    ),
    ModelCard(
        slug="musicgen-small", checkpoint=Path("musicgen-small"),
        task_type="text-to-codes", pipeline_tag="text-to-audio",
        snippet="text-to-codes-musicgen",
        base_repo="facebook/musicgen-small", license_id="cc-by-nc-4.0", language=["en"],
        title="MusicGen Small",
        summary="Meta's MusicGen Small text-to-music model, exported for loom.cpp. Family 14: a text "
                "description in, EnCodec tokens out -- pair it with `encodec-32khz-loom` for audio.",
        limitations=(
            "**This model does not produce audio.** It emits four streams of EnCodec tokens, and "
            "[`encodec-32khz-loom`](https://huggingface.co/loom-ai-org/encodec-32khz-loom) -- the codec "
            "it was trained with -- turns them into 32 kHz mono audio. The usage snippet above is the "
            "whole of the joining.\n\n"
            "**The prompt describes the music; it is not lyrics.** Genre, instruments, tempo and mood "
            "in English, through the T5 vocabulary this file carries. MusicGen Small makes no vocals.\n\n"
            "**It samples, at the settings `transformers` uses for this checkpoint**: `top_k 50` and "
            "classifier-free guidance at `3.0`. (Meta's own `audiocraft` library samples with `top_k "
            "250`; this file follows the checkpoint's Hugging Face generation config.) Two runs give two "
            "takes; `seed=` pins one, and `temperature=0` decodes greedily, which reproduces "
            "`transformers`' `generate(do_sample=False)` code for code.\n\n"
            "`max_new_tokens` counts **audio frames** at 50 per second, so 250 is five seconds. The "
            "default is 1496 frames, about 30 s, which is the checkpoint's own generation length and "
            "its training clip length. The decoder's 2048 positions cap one call at 2045 frames (40.9 s).\n\n"
            "Guidance costs a second decoder pass at every step, so it roughly doubles the work. "
            "`guidance_scale=1.0` turns it off: faster, and the music follows the prompt less closely. "
            "On a 4-thread laptop-class CPU, two seconds of music took about 27 s with guidance and "
            "14 s without; a GPU or more cores helps.\n\n"
            "**Expect lo-fi sound; that comes from the model, not from this export.** MusicGen "
            "generates music as a 2.2 kbps EnCodec stream: four 2048-entry codebooks at 50 frames a "
            "second. That is enough for style, rhythm and instrumentation, and it sounds about like "
            "an old radio. This file's codes match `transformers` exactly, and the codec matches it "
            "to 3e-5, so a sharper result would have to come from a larger MusicGen checkpoint, not "
            "a different runtime.\n\n"
            "Mono and text-conditioned only. The melody-conditioned and stereo MusicGen checkpoints are "
            "different models and are not covered by this file. 2.1 GB, F32."
        ),
    ),
    ModelCard(
        slug="moss-tts-local-transformer-v1.5", checkpoint=Path("moss-tts-local-transformer-v1.5"),
        task_type="text-to-codes", pipeline_tag="text-to-speech",
        snippet="text-to-codes-moss",
        # Exported on the workstation: the F32 conversion peaks at 34.2 GB, over this dev box's RAM.
        base_repo="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", license_id="apache-2.0",
        language=["zh", "yue", "en", "ar", "cs", "da", "de", "nl", "es", "fr", "fi", "el", "he", "hi",
                  "hu", "ja", "it", "ko", "mk", "ms", "ru", "fa", "pl", "pt", "sv", "ro", "sw", "tl",
                  "th", "tr", "vi"],
        title="MOSS-TTS Local Transformer v1.5",
        summary="OpenMOSS's multilingual TTS model, exported for loom.cpp. Family 10: text in, "
                "neural-codec tokens out -- pair it with `moss-audio-tokenizer-v2-loom` for 48 kHz "
                "stereo audio.",
        # The cloning block needs a voice file the reader makes, so the card gate stops at it as a
        # reader-supplied precondition (FileNotFoundError), after the first block's audio is bound.
        usage_extra="""### Cloning a voice

Upstream clones a voice from one or more reference clips by putting their codec tokens in the prompt.
loom takes those tokens from a **voice file**: the clips already encoded, made once per voice with
[loom-exporter](https://github.com/loom-ai-org/loom-exporter). Making one runs upstream's own
processor and the MOSS-Audio-Tokenizer-v2 encoder in PyTorch, so it needs `torch`, `torchaudio` and
`transformers` and both upstream checkpoints on disk -- this repo and the codec's carry decoders only.
Using one needs nothing but loom.

```sh
git clone https://github.com/loom-ai-org/loom-exporter && cd loom-exporter
# Looks for the codec beside the TTS checkpoint (a directory named MOSS-Audio-Tokenizer-v2, any case),
# or pass --codec <dir>. --license is the RECORDING's, which only you know.
python -m loom_exporter.moss_tts_voices ~/models/MOSS-TTS-Local-Transformer-v1.5 -o voices \\
    --wav me.wav --name me --license "CC0-1.0"
```

```python
# A voice file is a path (or a name, for one under `voices/` beside the model file).
codes = model.text2codes.infer("The quick brown fox jumps over the lazy dog.", language="en",
                               voice="voices/me.gguf", seed=1)
codec.codes2speech.infer(codes).save("cloned.wav")
```

**Several speakers are one voice file**: repeat `--wav`, one clip per speaker in order, and write the
text as `[S1] ... [S2] ...`. A few clear seconds per clip is enough; a clip's frames count against the
2048 positions a prompt and its audio share, at 12.5 per second.

A voice file holds codec tokens, so it is stamped with a fingerprint of the codec's quantizer and fits
any model that reads this codec's codes; loom refuses one made with a different codec. The voice's
licence is its recording's, and so is the consent: clone only voices you have the right to use.""",
        limitations=(
            "**This model does not produce audio.** It emits 12 streams of MOSS-Audio-Tokenizer "
            "codec tokens, and the codec turns those into a waveform -- "
            "[`moss-audio-tokenizer-v2-loom`](https://huggingface.co/loom-ai-org/moss-audio-tokenizer-v2-loom). "
            "They stay separate because the codec is shared across the MOSS family and because the "
            "codes are the useful intermediate.\n\n"
            "**12 codebooks into a 32-codebook codec, and nothing to do about it.** The codec is a "
            "residual quantizer, and decoding the first 12 of its 32 codebooks is what upstream's own "
            "processor asks for. The codec file declares an id meaning \"this codebook is absent\", "
            "and `codes2speech.infer` fills each 12-wide row out with it, so the usage above passes "
            "the codes straight across.\n\n"
            "**`language=` is a code from the contract**: the 31 languages this model supports, "
            "`model.contract[\"languages\"]`. It selects the prompt's language line, which upstream "
            "recommends setting; omitted, the line says `None`, which upstream's README says can "
            "regress some languages slightly.\n\n"
            "**It samples by default, at upstream's recommended settings** -- audio temperature 1.7, "
            "top-k 25, top-p 0.8 -- so two runs of a sentence give two takes, and `seed=` pins one. "
            "`temperature=0, text_temperature=0` decodes greedily and reproduces upstream's "
            "`generate(do_sample=False)` **exactly**: every code of 38 and 40 frames identical, and "
            "the same frame chosen to stop on. The sampled decode is verified the same way, with its "
            "random draws pinned on both sides.\n\n"
            "**Cloning takes a voice file, not a clip.** Upstream clones by putting a reference clip's "
            "codec tokens in the prompt, which needs the codec's ENCODER; neither this repo nor the "
            "codec's carries it, so the clip is encoded once, in Python, into a voice file (see "
            "above), and the prompt it builds is upstream's exactly -- verified code for code with one "
            "reference and with two. Without a voice the model picks one, and the seed decides which. "
            "Upstream's continuation mode (a prompt clip continued as the model's own speech) and the "
            "template's other optional lines (a duration in tokens, a free-form instruction, quality, "
            "sound events) are not exposed.\n\n"
            "**`max_new_tokens` counts audio frames at 12.5 per second.** One frame is one pass of the "
            "36-layer backbone plus twelve of a one-layer local transformer that draws the codebooks "
            "in turn; the model decides for itself when to stop.\n\n"
            "**It is a big download, and slow on a CPU**: 16.8 GB, F32, like the rest of this "
            "collection (4.55B parameters, less the 1.56 GB text head this release never reads). A "
            "24-core workstation generates about 3 frames per second, against the 12.5 real time "
            "needs."
        ),
    ),
    ModelCard(
        slug="moss-audio-tokenizer-v2", checkpoint=Path("moss-audio-tokenizer-v2"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="OpenMOSS-Team/MOSS-Audio-Tokenizer-v2", license_id="apache-2.0", language=[],
        language_note="a codec, not a language model: it carries no vocabulary and no language.",
        title="MOSS-Audio-Tokenizer v2 (decoder)",
        summary="OpenMOSS's 48 kHz stereo audio tokenizer, decode half, exported for loom.cpp. "
                "Family 11: codec tokens in, interleaved stereo out -- and the family's first leaf "
                "with no convolution at all.",
        usage_extra=(
            "The audio is **interleaved stereo**: `audio.channels` is 2, `audio.samples` runs "
            "`L R L R ...`, `audio.duration` accounts for it, `audio.save()` writes a two-channel WAV "
            "and `numpy.asarray(audio)` is `[frames, 2]`.\n\n"
            "Rows **narrower** than 32 decode as a prefix of the codebooks: the rest of each row is "
            "filled with the id the file declares as absent. That is how "
            "[`moss-tts-local-transformer-v1.5-loom`](https://huggingface.co/loom-ai-org/moss-tts-local-transformer-v1.5-loom)'s "
            "12 codebooks decode:\n\n"
            "```python\n"
            "print(model.hparam(\"codec.absent_code\"), audio.channels)\n"
            "audio = model.codes2speech.infer([[0] * 12 for _ in range(frames)])   # 12 of 32\n"
            "```"
        ),
        limitations=(
            "**This is the DECODE half only**, like every codec in this collection: `encode` is "
            "audio-in/codes-out, a different contract, and no model that decodes through this codec "
            "calls it. It is also what voice cloning with MOSS-TTS would need, so cloning is not "
            "available through these two repos.\n\n"
            "**`infer` decodes a clip in ONE call, never in overlapping chunks**, because no chunking is "
            "exact here; `codes2speech.stream()` is, the other way: each of the six transformer stages "
            "carries a ring KV cache of its own from one push to the next (loom.cpp ADR-103). "
            "The decoder is six causal transformer stacks (12.5 Hz up to 400 Hz) with windowed "
            "attention, and 92 layers of windows reach further back than any chunk could carry: a "
            "chunked decode with 8 s of overlap is still 48% away from the model's own answer. The "
            "attention is computed in blocks, so memory grows linearly with the clip rather than "
            "quadratically. The ceiling is 4096 frames, 5.5 minutes, which is upstream's own "
            "generation budget. Verified against upstream's decode at 1.2e-06 relative RMS on 30 s of "
            "speech.\n\n"
            "**Feed it frame-major rows of up to 32 codes at 12.5 frames per second**; one frame is "
            "3840 samples per channel at 48 kHz. On a 2-core CPU a 30 s clip takes about two "
            "minutes."
        ),
    ),
    # Audio8-TTS (Edge0, Apache-2.0 with a NOTICE that travels): a Fish-S2-style DualAR and its codec,
    # two repos by ADR-022 -- the codec is byte-identical in Audio8-TTS-Preview-0.6b (same LFS sha256),
    # so one codec repo serves both. Measured 2026-10-30 (dev box, 4 threads): greedy codes identical to
    # `generate(do_sample=False)` at F32 (810/810 ids, 81 frames; cloned 4000/4000, 400 frames); codec
    # 4.6e-6 max from `decode_audio`; sampled takes read back by Parakeet-TDT. Q8_0's greedy codes
    # differ from frame 0 (a 4096-way argmax flips) -- graded by ear and ASR, as the sampled F32 is.
    ModelCard(
        slug="audio8-tts-realistic-0.6b", checkpoint=Path("audio8-tts-realistic-0.6b"),
        task_type="text-to-codes", pipeline_tag="text-to-speech",
        snippet="text-to-codes-audio8",
        base_repo="Edge0/Audio8-TTS-Realistic-0.6b", license_id="apache-2.0",
        language=["zh", "en", "ja", "ko", "de", "fr", "es", "it", "ru", "ar", "fi", "hi", "id", "ms", "nl",
                  "no", "pl", "pt", "sv", "th", "tr", "vi", "yue"],
        title="Audio8-TTS Realistic 0.6B",
        summary="Edge0's Audio8-TTS-Realistic (0.6B), a 23-language DualAR text-to-speech model with "
                "zero-shot voice cloning, exported for loom.cpp in two precisions. Family 10: text in, "
                "neural-codec tokens out -- pair it with `audio8-tts-codec-loom` for 44.1 kHz audio.",
        variants=[
            ("F32", "full precision, 2.4 GB. Greedy codes identical to upstream's "
                    "`generate(do_sample=False)`, with and without a cloned voice."),
            ("Q8_0", "650 MB, about a quarter of the download. Not code-identical to F32 -- a 4096-way "
                     "choice flips early and the take differs from there -- and close to it in "
                     "intelligibility: 36 LibriSpeech sentences, sampled and read back by Parakeet-TDT, "
                     "came back at 5.2% WER against F32's 3.5%, most of both being names, \"Mr.\" heard "
                     "for \"Mister\" and a stray word heard at the end of a take. No faster than F32 on "
                     "an x86 CPU."),
        ],
        copied_files=[("NOTICE", "audio8-tts-realistic-0.6b/NOTICE")],
        usage_extra="""### Cloning a voice

Upstream clones a voice from one reference clip AND its exact transcript, both in the prompt; the clip
goes in as codec tokens. loom takes the two from a **voice file**, made once per voice with
[loom-exporter](https://github.com/loom-ai-org/loom-exporter). Making one runs the codec's encoder in
PyTorch, so it needs `torch`, `torchaudio` and `transformers` and the upstream checkpoint on disk --
these repos carry the decoder only. Using one needs nothing but loom.

```sh
git clone https://github.com/loom-ai-org/loom-exporter && cd loom-exporter
# --text is the clip's EXACT transcript; --license is the RECORDING's, which only you know.
python -m loom_exporter.audio8_tts_voices ~/models/Audio8-TTS-Realistic-0.6b -o voices \\
    --wav me.wav --text "The exact words spoken in the clip." --name me --license "CC0-1.0"
```

```python
# A voice file is a path (or a name, for one under `voices/` beside the model file).
codes = model.text2codes.infer("The quick brown fox jumps over the lazy dog.", voice="voices/me.gguf",
                               seed=1)
codec.codes2speech.infer(codes).save("cloned.wav")
```

Upstream recommends a clean clip of 3-15 seconds. A voice file holds codec tokens, so it is stamped with
a fingerprint of the codec's quantizers and loom refuses one made with a different codec. The voice's
licence is its recording's, and so is the consent: clone only voices you have the right to use.""",
        limitations=(
            "**This model does not produce audio.** It emits ten streams of codec tokens, and the codec "
            "turns those into a 44.1 kHz waveform -- "
            "[`audio8-tts-codec-loom`](https://huggingface.co/loom-ai-org/audio8-tts-codec-loom). They "
            "stay separate because the codec is shared (Audio8-TTS-Preview ships the same file) and "
            "because the codes are the useful intermediate.\n\n"
            "**It samples by default, at its generation config's settings** -- temperature 0.7, top-k 50, "
            "top-p 0.9, and upstream's repetition-aware redraw -- so two runs give two takes and `seed=` "
            "pins one. The sampler is upstream's own rule, not `transformers'`: top-k and top-p are "
            "measured before the temperature. `temperature=0` decodes greedily and reproduces upstream's "
            "`generate(do_sample=False)` **exactly** at F32, code for code, and with a cloned voice too; "
            "greedy tends to run on past the sentence, which sampling does not.\n\n"
            "**There is no language switch**: the model reads the language from the text. Without a voice "
            "it picks one, and the seed decides which.\n\n"
            "**One call is one prompt of at most 2048 positions** -- the text, a cloned voice's transcript "
            "and its frames (21.5 a second), and the audio generated -- and `max_new_tokens` (512 by "
            "default, about 24 s) counts audio frames. For long text, synthesise it sentence by "
            "sentence.\n\n"
            "**Slow on a CPU.** One frame is one pass of the 24-layer slow transformer and nine of the "
            "4-layer fast one; a 4-core x86 CPU makes about 3 frames a second at F32 (real time is "
            "21.5), and the codec takes about four seconds per second of audio."
        ),
    ),
    ModelCard(
        slug="audio8-tts-codec", checkpoint=Path("audio8-tts-realistic-0.6b/codec.pth"),
        task_type="audio-codec", pipeline_tag="text-to-audio",
        base_repo="Edge0/Audio8-TTS-Realistic-0.6b", license_id="apache-2.0", language=[],
        language_note="a codec, not a language model: it carries no vocabulary and no language.",
        title="Audio8-TTS codec (decoder)",
        summary="The 44.1 kHz neural audio codec of Edge0's Audio8-TTS, decode half, exported for "
                "loom.cpp. Family 11: ten codebooks of codec tokens in, mono audio out.",
        copied_files=[("NOTICE", "audio8-tts-realistic-0.6b/NOTICE")],
        limitations=(
            "**This is the DECODE half only**, like every codec in this collection: `encode` is "
            "audio-in/codes-out, a different contract, and the TTS model never calls it. Voice cloning "
            "encodes its reference clip once, in Python, into a voice file -- see "
            "[`audio8-tts-realistic-0.6b-loom`](https://huggingface.co/loom-ai-org/audio8-tts-realistic-0.6b-loom).\n\n"
            "**Feed it frame-major rows of 10 codes at 21.5 frames a second**; one frame is 2048 samples. "
            "Codebook 0 is the 4096-entry semantic codebook and codebooks 1-9 hold 1024 entries each; an id "
            "past a codebook's end decodes as its last entry, which is what upstream's decoder does.\n\n"
            "**A clip is decoded in one call**, as upstream decodes, up to 2048 frames (95 s) -- the most "
            "the TTS model can produce in one call. Verified against upstream's decoder at 4.6e-06 max "
            "absolute difference. The decoder is a large convolution stack at 44.1 kHz: on a 4-core CPU "
            "it takes about four seconds per second of audio. F32, 523 MB."
        ),
    ),
    ModelCard(
        slug="flan-t5-small", checkpoint=Path("flan-t5-small"),
        # `text2text-generation` is this export's task and is NOT a tag HuggingFace recognizes -- it
        # was retired from their list, which now splits that space into `summarization`,
        # `translation` and `text-generation`. An unrecognized tag leaves the card showing an
        # inconsistency on the Hub, which is the whole reason `pipeline_tag` is a separate field.
        # `text-generation` is the closest recognized fit and an honest one: text in, text out,
        # through the same `text2text` door as the causal LMs. Upstream `google/flan-t5-small`
        # declares no pipeline tag at all, so there is nothing to inherit.
        task_type="text2text-generation", pipeline_tag="text-generation",
        base_repo="google/flan-t5-small", license_id="apache-2.0",
        # As upstream declares them. The list is the flan collection's, not this checkpoint's measured
        # competence -- see the limitations below, which say so.
        language=["en", "fr", "ro", "de", "multilingual"],
        title="FLAN-T5 Small",
        summary="Google's instruction-tuned T5-small, exported for loom.cpp. Family 6: text in, text "
                "out, through an encoder read once and a KV-cached decoder that cross-attends to it -- "
                "the first encoder-decoder TEXT model and the first SentencePiece Unigram vocabulary "
                "in this collection.",
        limitations=(
            "**It is 80M parameters, and it answers like it.** flan-t5-small is the smallest member of "
            "the flan collection: it follows an instruction's SHAPE reliably and is often wrong about "
            "the content. Asked for the capital of France it says `london`, and `transformers` says the "
            "same thing on the same checkpoint -- that is the model, not the export. Use it to try the "
            "interface, and step up to `flan-t5-base` or larger for answers you intend to keep.\n\n"
            "**The instruction is part of the text.** There is no chat template and no system turn; "
            "prompts look like `translate English to German: ...` or `Answer the following question. "
            "...`, which is how the checkpoint was tuned. A bare sentence with no instruction is out of "
            "distribution and usually comes back as a fragment of itself.\n\n"
            "**Greedy, not beam search.** The upstream `config.json` names 4 beams for its translation "
            "and summarization presets. The export decodes one token at a time from the argmax (or from "
            "the sampler, if you pass `temperature=`), so translations here are the greedy path through "
            "the same model rather than what the published presets would give.\n\n"
            "Sequences are capped at 512 tokens on each side. T5 has no learned position table, so "
            "nothing in the file stops a longer source -- but its relative-position buckets saturate at "
            "128 tokens of distance and the KV cache is built at 512, which is the length this export "
            "is honest about."
        ),
    ),
    ModelCard(
        slug="distilbert-ner", checkpoint=Path("distilbert-ner"),
        task_type="token-classification",
        base_repo="dslim/distilbert-NER", license_id="apache-2.0", language=["en"],
        title="DistilBERT-NER",
        summary="dslim's DistilBERT fine-tuned on CoNLL-2003 for named-entity recognition, exported "
                "for loom.cpp. Family 12: text in, one class per token out.",
        limitations=(
            "Trained on CoNLL-2003, which is **newswire from 1996-1997** -- entity names that did not "
            "exist then, and text that does not read like a news wire, are outside what it saw. It "
            "recognises four types (`PER`, `ORG`, `LOC`, `MISC`) and nothing else, and it is **cased**: "
            "lowercasing your input before passing it costs real accuracy, because capitalisation is "
            "most of what a NER model has to go on.\n\n"
            "The labels line up with the tokenizer's PIECES, not with your words. A word the "
            "vocabulary splits gets one label per piece, and they can disagree -- deciding which one "
            "wins is the caller's rule, which is why the export hands back the pieces alongside the "
            "labels rather than a list of words.\n\n"
            "The export takes one sequence at a time and no padding, so there is no batch dimension "
            "to fill and no attention mask to pass. Sequences are capped at 512 tokens by the "
            "checkpoint's own learned position table."
        ),
    ),
    ModelCard(
        slug="punctuate-all", checkpoint=Path("punctuate-all"),
        task_type="token-classification", restores_punctuation=True,
        base_repo="kredor/punctuate-all", license_id="mit",
        language=["en", "de", "fr", "es", "bg", "it", "pl", "nl", "cs", "pt", "sk", "sl"],
        title="Punctuate-All (12 languages)",
        summary="kredor's XLM-RoBERTa-base fine-tuned on Europarl for punctuation restoration, "
                "exported for loom.cpp. Family 12: text in, one class per token out -- here the class "
                "is the mark that follows the token. Twelve languages against FullStop's four, and "
                "half the size, because the encoder is XLM-R base rather than large.",
        limitations=(
            "Trained on **Europarl**, which is parliamentary proceedings: formal, complete sentences "
            "in a register that is not chat, not code and not casual speech. It restores six classes "
            "and nothing else (`.`, `,`, `?`, `-`, `:`, and `0` for no mark), so it will not give you "
            "semicolons, quotation marks or apostrophes, and it does not capitalise -- truecasing is a "
            "different head.\n\n"
            "**Two of the six classes are weak and the upstream card says so.** Its own report gives "
            "F1 0.99 for no-mark, 0.95 for `.` and 0.86 for `,`, but **0.39 for `-` and 0.58 for "
            "`:`** -- the confusion matrix has half of all true `-` predicted as `,`. Treat the "
            "hyphen and colon classes as advisory.\n\n"
            "Feed it text with the punctuation already **removed**. Given punctuated input it still "
            "labels every token and you get marks on top of marks.\n\n"
            "The labels line up with the tokenizer's PIECES, not with your words -- a SentencePiece "
            "vocabulary splits `wolfgang` into three -- and the mark you want is the one on a word's "
            "LAST piece. The usage snippet above does that walk; the export hands back the pieces "
            "alongside the labels rather than guessing at the rule for you.\n\n"
            "The export takes one sequence at a time and no padding, so there is no batch dimension "
            "to fill and no attention mask to pass. Sequences are capped at 512 tokens by the "
            "checkpoint's own learned position table."
        ),
    ),
    # Family 13: small audio classifiers and embedders (loom.cpp ADR-062). One door per output KIND --
    # `speech2class` for a distribution per clip or per frame, `speech2embeddings` for one vector per
    # clip -- and three snippets for the first, because what a reader does with the rows differs: a VAD
    # is a speech curve, a language id is read top-k, a segmentation model's classes are speaker SETS.
    ModelCard(
        slug="titanet-large",
        checkpoint=Path("titanet-large/speakerverification_en_titanet_large.nemo"),
        task_type="audio-embedding",
        # The Hub has no audio-embedding tag; `feature-extraction` is the one it gives a model whose
        # output is a vector rather than a label.
        pipeline_tag="feature-extraction",
        base_repo="nvidia/speakerverification_en_titanet_large", license_id="cc-by-4.0",
        language=["en"],
        title="TitaNet-Large (speaker embeddings)",
        summary="NVIDIA NeMo's TitaNet-Large speaker-verification model, exported for loom.cpp. "
                "Family 13: audio in, one 192-dimensional speaker embedding per clip out.",
        limitations=(
            "The vector comes back **unnormalised**, exactly as the model's own embedding layer "
            "produces it. Comparing two -- cosine similarity is what TitaNet was trained for -- and "
            "choosing the threshold that means \"same speaker\" are yours: a threshold is a property of "
            "the application (its false-accept cost, its recording conditions), not of the model.\n\n"
            "One embedding per call, over the whole clip. Diarizing a recording means embedding its "
            "segments one by one and clustering them; that loop is the host's.\n\n"
            "Trained on VoxCeleb, Fisher, Switchboard, LibriSpeech and SRE -- English-dominant, mostly "
            "telephone and interview speech. Audio must be mono 16 kHz."
        ),
    ),
    ModelCard(
        slug="marblenet-vad-v2",
        checkpoint=Path("frame-vad-marblenet-v2/frame_vad_multilingual_marblenet_v2.0.nemo"),
        task_type="audio-classification", pipeline_tag="voice-activity-detection",
        snippet="audio-classification-vad", frame_ms=20,
        base_repo="nvidia/frame_vad_multilingual_marblenet_v2.0", license_id="other",
        license_name="NVIDIA Open Model License Agreement",
        license_url="https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license",
        language=["en", "es", "fr", "de", "ru", "zh"],
        title="Frame-VAD Multilingual MarbleNet v2.0",
        summary="NVIDIA NeMo's 91.5K-parameter frame-level voice activity detector, exported for "
                "loom.cpp. Family 13: audio in, a speech probability for every 20 ms frame out.",
        limitations=(
            "The answer is a **probability per frame, not a decision**. Upstream's own card says the "
            "output may need smoothing and thresholding (0.5 is its example); both are left to you, "
            "because every consumer of a VAD -- an ASR front end, a recorder, a diarizer -- wants "
            "different onset and offset behaviour.\n\n"
            "One row per 20 ms of input, starting at 0 s: `result.times` gives each row's start. "
            "Audio must be mono 16 kHz.\n\n"
            "Distributed under the **NVIDIA Open Model License Agreement**, which upstream names; read "
            "it before shipping this in a product."
        ),
    ),
    ModelCard(
        slug="ecapa-voxlingua107", checkpoint=Path("ecapa-voxlingua107"),
        task_type="audio-classification", snippet="audio-classification-language",
        base_repo="speechbrain/lang-id-voxlingua107-ecapa", license_id="apache-2.0",
        # Upstream's own list, minus "multilingual" (not an ISO-639 code, and HF rejects it). Its YAML
        # also writes Norwegian as a bare `no`, which a YAML parser reads as `false`; restored here.
        language=["ab", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bi", "bo", "br", "bs", "ca",
                  "ceb", "cs", "cy", "da", "de", "el", "en", "eo", "es", "et", "eu", "fa", "fi", "fo",
                  "fr", "gl", "gn", "gu", "gv", "ha", "haw", "hi", "hr", "ht", "hu", "hy", "ia", "id",
                  "is", "it", "he", "ja", "jv", "ka", "kk", "km", "kn", "ko", "la", "lm", "ln", "lo",
                  "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn",
                  "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sco", "sd", "si", "sk", "sl",
                  "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr",
                  "tt", "uk", "ud", "uz", "vi", "war", "yi", "yo", "zh"],
        title="ECAPA-TDNN VoxLingua107 (spoken language identification)",
        summary="SpeechBrain's ECAPA-TDNN spoken-language identifier over VoxLingua107's 107 "
                "languages, exported for loom.cpp. Family 13: audio in, one language distribution per "
                "clip out.",
        limitations=(
            "**One whole clip per call.** The export takes no `length`, so a batch of padded clips "
            "cannot be passed: the padding would be heard as part of the audio. Call it once per "
            "clip.\n\n"
            "Trained on VoxLingua107, which is speech scraped from YouTube: a few seconds of clean "
            "speech is plenty, and closely related languages (the upstream card's examples are "
            "Bosnian/Croatian/Serbian and the Scandinavian languages) are routinely confused -- read "
            "the top few answers rather than only the first. Audio must be mono 16 kHz."
        ),
    ),
    ModelCard(
        slug="pyannote-segmentation-3.0", checkpoint=Path("pyannote-segmentation-3.0"),
        task_type="audio-classification", pipeline_tag="voice-activity-detection",
        snippet="audio-classification-segmentation",
        base_repo="pyannote/segmentation-3.0", license_id="mit",
        title="pyannote segmentation 3.0",
        summary="pyannote.audio's speaker segmentation model (SincNet + BiLSTM, powerset output), "
                "exported for loom.cpp. Family 13: audio in, for every ~17 ms frame a distribution "
                "over which of up to three speakers are talking.",
        limitations=(
            "**Trained on 10-second windows.** The export accepts other lengths, but what the model "
            "learned is 10 s of audio at a time, and a full recording is processed by sliding that "
            "window over it -- a loop the host owns, as pyannote.audio's own pipeline does.\n\n"
            "**Speaker labels are LOCAL to a window.** `speaker1` in one window and `speaker1` in the "
            "next are not known to be the same person; this model segments, it does not identify. "
            "Full diarization adds a speaker embedding per segment (see `titanet-large-loom`) and a "
            "clustering step across windows, as the upstream card explains.\n\n"
            "The seven classes are speaker SETS (pyannote's powerset encoding): no speech, one of three "
            "speakers alone, or one of the three pairs. Audio must be mono 16 kHz.\n\n"
            "Upstream gates its repo behind an accept-terms form although the licence is MIT; this "
            "copy is gated the same way."
        ),
    ),
    ModelCard(
        # The directory holds `silero_vad.jit` from the `silero-vad` 6.2.3 wheel; the JIT, not the
        # wheel's tinygrad safetensors, is what is exported (audio_classification_export says why).
        slug="silero-vad", checkpoint=Path("silero-vad"),
        task_type="audio-classification", pipeline_tag="voice-activity-detection",
        snippet="audio-classification-vad", frame_ms=32,
        source_url="https://github.com/snakers4/silero-vad", source_name="Silero VAD v6.2.3 (16 kHz)",
        license_id="mit",
        language_note="Language-agnostic: upstream reports training on corpora covering over 6,000 "
                      "languages.",
        title="Silero VAD v6",
        summary="Silero's voice activity detector (STFT + CNN + LSTM, ~300K parameters), exported for "
                "loom.cpp. Family 13: audio in, a speech probability for every 32 ms frame out.",
        limitations=(
            "The answer is a **probability per frame, not a decision**. Silero's own "
            "`get_speech_timestamps` thresholds it (0.5), pads each segment and drops short ones; "
            "that post-processing is left to you, because every consumer of a VAD wants different "
            "onset and offset behaviour.\n\n"
            "One row per 512 samples (32 ms) of input, starting at 0 s: `result.times` gives each "
            "row's start. In `infer` the whole clip is one call -- the model's streaming state is carried "
            "across every frame of it, exactly as upstream's frame loop carries it -- and "
            "`speech2class.stream()` carries the same state from one push to the next (loom.cpp ADR-106), "
            "so a live stream's rows are one call's. Audio must be mono "
            "16 kHz; upstream's 8 kHz model, in the same JIT, is not exported.\n\n"
            "The weights are upstream's, RE-LAID OUT: the per-frame reflect pad is folded into the "
            "STFT kernel and the four per-frame convolutions become dense pointwise maps, so the whole "
            "clip is one pass. The arithmetic is the same -- checked against upstream's own JIT at "
            "every export -- and the probabilities agree with it to its own float rounding (1.6e-5 "
            "worst case on real speech, against an f64 reference it is itself 1.0e-5 from)."
        ),
    ),
    ModelCard(
        # The checkpoint directory is the Hub repo's `config.json`, `model.safetensors` and
        # `student.py` (upstream's own torch definition, which the loader imports). Four precisions in
        # one repo, at the user's request (2026-10-03). Each note's cosine is per 20 ms frame against
        # upstream's student.py run at f64, on samples/jfk.wav (550 frames), measured 2026-10-03; the
        # same order held on noise, a 1-frame clip, an odd length and a 60 s clip. The F32 figure is
        # f32 summation order: an f32 DFT accumulated in 8 SIMD lanes lands at the same 3.4e-5.
        slug="wakehubert-tiny", checkpoint=Path("wakehubert-tiny"),
        task_type="audio-embedding", pipeline_tag="feature-extraction",
        snippet="audio-frame-embedding", frame_ms=20,
        base_repo="TigreGotico/wakehubert-tiny", license_id="apache-2.0",
        # Upstream's list minus "multilingual", which is not an ISO-639 code.
        language=["en", "de", "nl", "fr", "es", "it", "pt", "pl"],
        title="WakeHuBERT tiny (streaming speech features for wake words)",
        summary="TigreGotico's 0.64M-parameter causal feature extractor, distilled from HuBERT-base for "
                "wake-word detection, exported for loom.cpp in four precisions. Family 13: audio in, "
                "one 128-dimensional feature vector per 20 ms frame out.",
        variants=[
            ("F32", "full precision, 3.3 MB. Matches upstream's PyTorch model to float rounding: "
                    "largest difference 3.4e-5 on features up to 11.5, cosine 1.000000 on every frame."),
            # Speeds: scripts/bench_wakehubert.py in loom.cpp, Ryzen 3 3250U, 2026-10-03 (Epic-03).
            ("F16", "2.0 MB. Mean cosine 1.000000 to the PyTorch model, worst frame 0.999998. A size "
                    "choice, not a speed one: on an x86 CPU it runs about 1.4x SLOWER than F32 (the "
                    "quantized files run at F32's speed)."),
            ("Q8_0", "1.4 MB. Mean cosine 0.99992, worst frame 0.99978 -- closer than upstream's own "
                     "`wakehubert_int8.onnx` (mean 0.9975)."),
            # Q4_1, not Q4_0 (the user's call, 2026-10-03): Q4_0 measured mean 0.981 / worst 0.94 on
            # the same clip, for 0.1 MB less.
            ("Q4_1", "1.2 MB. Mean cosine 0.987, worst frame 0.972: a measurably different feature "
                     "space. A detector trained on the F32 features needs re-validating on these, or "
                     "training on them."),
        ],
        limitations=(
            "**Needs loom 1.0.0-rc15 or later.** This file's embeddings are per FRAME: "
            "`model.speech2embeddings.infer(audio)` returns a `FrameEmbeddings` (`rows`, `times`, "
            "`dim`, `frame_rate`), cut by the width the file declares. rc14 and earlier refuse the "
            "file at that door with an error naming the granularity; there, `model.infer(waveform=audio)` "
            "returns the same frames as one flat row-major list, 128 values per frame.\n\n"
            "**`infer` is one whole clip; `stream()` is live.** The model is strictly causal -- frame *t* "
            "depends only on audio before sample 320 x (t + 1), within a 2.5 s receptive field -- and it "
            "was trained to describe each HuBERT frame 100 ms late, so a detector built on it reacts about "
            "that long after the word ends. `speech2embeddings.stream()` runs the one-pass graph over the "
            "last 122 frames (2.44 s) per push, as upstream advises (loom.cpp ADR-120): each frame's row "
            "as soon as its 320 samples are in, within 4.8e-06 of one call's. "
            "A clip shorter than 320 samples gives no frames. Audio must be mono 16 kHz.\n\n"
            "**Every precision keeps the front end in F32.** The log-mel's DFT basis is the one weight "
            "this model cannot spare precision in: at F16 its rounding in the near-empty high bins of a "
            "loud frame is amplified by the log, which took the worst frame to cosine 0.976 before the "
            "basis was exempted. Upstream's own int8 file keeps its front end in float too.\n\n"
            "Upstream evaluates it on one English wake word and one benchmark, and notes that agreement "
            "with the teacher predicts detection quality poorly: judge it, and any of the quantized "
            "files, by a detector trained on its features."
        ),
    ),
]

CATALOG_BY_SLUG = {m.slug: m for m in CATALOG}


# Appears under the install block of every phoneme-input TTS card. Written to be read by someone who
# has just installed the extra and is about to be disappointed by English: the bundled G2P is
# rule-based, and English is one of the deep-orthography languages that cannot be reached that way.
PHONEMIZER_NOTE = """
**NOTE:** This is a work in progress. For now, in order to avoid license conflicts and keep
dependencies at a minimum, we opted for orthography2ipa as our "swiss-knife" phonemizer. For
deep-orthography languages like English, to get stressing rules and context-based phonemization, the
phonemizer must register a reference lexicon (e.g., ipa-dict) to get highly accurate phonemization.
Full quality can be achieved by phonemizing the text yourself using your engine of choice and feeding
it to the model via the argument `phonemes` as in the example below.
"""

USAGE_SNIPPETS = {
    # The HIGH-LEVEL door for each task, because that is what a reader arriving from a model page
    # wants: one call, end to end, with the windowing/sampling/assembly a model needs already applied.
    # The low-level API is one line at the bottom of every card pointing at the repos, since which
    # inputs a driver takes is a property of the model rather than of a card template.
    "text-generation": """import loom

model = loom.Model.from_pretrained("{repo_id}")
print(model.text2text.infer("The capital of France is", max_new_tokens=14))
""",
    # The instruction-tuned door. `chat` applies the checkpoint's OWN chat template -- carried in the
    # GGUF as role tags and assembled by the engine -- so the model is asked a question inside a turn
    # rather than handed a prefix to continue. Decoding follows the checkpoint's own
    # `generation_config.json`; `temperature=0.0` is how you ask for greedy instead.
    "text-generation-chat": """import loom

model = loom.Model.from_pretrained("{repo_id}")
print(model.text2text.chat("Who discovered Brazil?", max_new_tokens=256))

# The same model, one turn at a time, and with the decode rule named rather than inherited:
print(model.chat([("user", "Name one river in Brazil.")], temperature=0.0))
""",
    # A file whose driver builds its translation prompt (PLaMo 3: `model.can_translate`, loom.cpp
    # ADR-132): the request's arguments, never a hand-written prompt.
    "text-generation-translate": """import loom

model = loom.Model.from_pretrained("{repo_id}")
print(model.text2text.translate("会議は来週の月曜日に変更されました。", target_lang="en"))

# Japanese out, polite, with a glossary; and the same request token by token.
print(model.text2text.translate("Please open the dashboard.", target_lang="ja", source_lang="en",
                                form="polite", glossary={"dashboard": "ダッシュボード"}))
for piece in model.text2text.translate_stream("Bonjour tout le monde.", target_lang="en"):
    print(piece, end="", flush=True)
""",
    # Two ASR snippets, for the same reason there are two TTS ones: `language=` is not a property of
    # the task. `selects_language` below is what picks between them.
    "automatic-speech-recognition": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. This model decodes in the one language it was trained for and
# takes no `language=` argument -- passing one warns and is ignored, because nothing in its decode
# could act on it.
result = model.speech2text.infer(audio, timestamps=True)
print(result.text)

# It emits no timestamp tokens, so `segments` is one span covering the whole clip and
# `result.timestamped` is False. Check that before treating a start/end as a boundary the model chose.
for segment in result.segments:
    print(segment.start, segment.end, segment.text)
""",
    # The same door from a repo of several precisions, which has to name its file.
    "automatic-speech-recognition-variants": """import loom

# This repo holds more than one precision of the model; name the file you want (see "Files" below).
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# Audio is a mono float list at 16 kHz. This model decodes in the one language it was trained for and
# takes no `language=` argument -- passing one warns and is ignored, because nothing in its decode
# could act on it.
result = model.speech2text.infer(audio)
print(result.text)
""",
    # A repo of several VOICES (sanoTTS), each its own model, with the English lexicon the text door
    # uses shipped beside them. Each voice declares the IPA conventions it was trained in, and the door
    # folds the G2P's output to them (loom.cpp ADR-071) -- which is what makes the built-in path usable on
    # a voice this small.
    # The lexicon is named by its https://.../resolve/main/ URL, not `hf://{repo_id}/...`: orthography2ipa's
    # `hf://` looks in a DATASET repo of that name, and these are model repos -- 401 on every card that did.
    "text-to-speech-voices": """import loom

# This repo holds many voices, each its own model; name the file you want (see "Files" below).
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# The built-in text door: orthography2ipa, plus a pronunciation lexicon for English that ships in this
# repo (hexgrad/misaki's, Apache-2.0). The voice declares the IPA conventions it was trained in and the
# door rewrites the G2P's output to them before encoding.
loom.phonemizers.set_lexicon("https://huggingface.co/{repo_id}/resolve/main/lexicons/en_US-misaki.tsv", language="en-US")
audio = model.text2speech.infer("hello world")
audio.save("hello.wav")

# Full quality: phonemes from your own G2P, in the voice's own conventions (espeak's for the piperlite
# voices, misaki's for heart and heart-nano), are encoded as given.
# audio = model.text2speech.infer(phonemes="...")
""",
    # A phoneme-input model with a door: its own repo ships the lexicon the door reads (Vocetta2).
    "text-to-speech-lexicon": """import loom

model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# The built-in text door: orthography2ipa, plus the US English pronunciation lexicon that ships in this
# repo (hexgrad/misaki's, Apache-2.0). The model declares the IPA conventions it was trained in and the
# door rewrites the G2P's output to them before encoding.
loom.phonemizers.set_lexicon("https://huggingface.co/{repo_id}/resolve/main/lexicons/en_US-misaki.tsv", language="en-US")
audio = model.text2speech.infer("hello world")
audio.save("hello.wav")

# Full quality: misaki-style IPA from your own G2P is encoded as given.
# audio = model.text2speech.infer(phonemes="...")
""",
    # The same door for a model trained on espeak-ng's IPA (Vaniq-Edge), whose own front end is
    # phonemizer + espeak-ng -- GPL-3, which is why the door is not that.
    # tiny-voca's door (loom.cpp ADR-133): its own front end, dizione, with the data this repo ships.
    "text-to-speech-dizione": """import os
from huggingface_hub import snapshot_download
import loom

# dizione (pip install git+https://github.com/n4ze3m/dizione) is the model's own phonemizer; its data
# ships in this repo. Without dizione the door falls back to orthography2ipa, which reads worse.
os.environ["DIZIONE_DATA"] = os.path.join(snapshot_download("{repo_id}", allow_patterns=["phonemizer/*"]),
                                          "phonemizer")
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")
# Two built-in speakers: speaker=0 is F2, speaker=1 is M2.
audio = model.text2speech.infer("hello world", speaker=1)
audio.save("hello.wav")
""",
    # Paradee's door (loom.cpp ADR-135): Kokoro's own front ends when installed, the voice picking the language.
    "text-to-speech-kokoro": """import loom

# The model's own front ends, as upstream runs it: misaki for English (pip install "misaki[en]") and
# Paradee's G2P for Hindi, French and Spanish (pip install git+https://github.com/sahilmahendrakar/paradee).
# Without them the door falls back to orthography2ipa, which reads worse.
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")
print(model.voices)   # af_heart (the default), bf_isabella, am_puck, bm_fable, hf_alpha, hm_omega, ff_siwis, em_alex
audio = model.text2speech.infer("hello world")
audio.save("hello.wav")

# The voice picks the language, as upstream's does:
model.text2speech.infer("Il fait très beau aujourd'hui.", voice="ff_siwis").save("bonjour.wav")
model.text2speech.infer("La biblioteca abre a las nueve.", voice="em_alex", speed=1.1).save("hola.wav")
""",
    # kale-tts-1-tiny: the file carries upstream's own JavaScript front end (loom.cpp ADR-142), so text goes in as
    # written; ten voices by name, the British two reading the British front end by themselves.
    "text-to-speech-kale": """import loom

model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# The front end is in the file: numbers, dates, money and units said as words, Kale's word list and its
# homograph rules, and a guesser for words it has never seen. No phonemiser to install.
audio = model.text2speech.infer("Hello world.", voice="kenzie")
audio.save("hello.wav")
model.text2speech.infer("It is 9:30 on March 3, and it costs $4.50.", voice="kenzie").save("numbers.wav")

# Ten voices, by name. Amy and Jack read British English ("the third of March") on their own.
print(model.contract["voices"])
model.text2speech.infer("The meeting moved to 3/4 at 10 a.m.", voice="amy").save("amy.wav")
""",
    "text-to-speech-lexicon-espeak": """import loom

model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# The built-in text door: orthography2ipa, plus the US English pronunciation lexicon that ships in this
# repo (hexgrad/misaki's, Apache-2.0). The model was trained on espeak-ng's IPA, declares it, and the
# door rewrites the G2P's output to espeak's conventions before encoding.
loom.phonemizers.set_lexicon("https://huggingface.co/{repo_id}/resolve/main/lexicons/en_US-misaki.tsv", language="en-US")
audio = model.text2speech.infer("hello world")
audio.save("hello.wav")

# Full quality, upstream's own front end: espeak-ng's IPA with stress and punctuation, encoded as given.
# from phonemizer import phonemize
# ipa = phonemize("Hello world.", language="en-us", backend="espeak", strip=True,
#                 preserve_punctuation=True, with_stress=True)
# audio = model.text2speech.infer(phonemes=ipa)
""",
    # A model whose table is ARPAbet (AuroraTTS-100K): the door's IPA is folded to it, and CMUdict --
    # what g2p_en, its training front end, looks words up in -- ships as the lexicon.
    "text-to-speech-arpabet": """import loom

model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# The built-in text door: orthography2ipa, plus CMUdict's US English pronunciations, which ship in this
# repo as IPA (BSD-2-Clause). The model reads ARPAbet with stress digits, as g2p_en writes it; the door
# rewrites the G2P's IPA to that before encoding.
loom.phonemizers.set_lexicon("https://huggingface.co/{repo_id}/resolve/main/lexicons/en_US-cmudict.tsv", language="en-US")
audio = model.text2speech.infer("hello world")
audio.save("hello.wav")

# Full quality, upstream's own front end: g2p_en's tokens, space-separated, with `|` for its word
# boundary (the table spells it `|`, so that `D HH` and `DH` stay apart).
# from g2p_en import G2p
# arpabet = " ".join("|" if t == " " else t for t in G2p()("Hello world."))
# audio = model.text2speech.infer(phonemes=arpabet)
""",
    "automatic-speech-recognition-multilingual": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. Long files are windowed for you, and a model that emits
# timestamps is seeked to where it closed its last segment rather than cut at a fixed stride.
# Omit `language=` to let the model detect it; `task="translate"` renders the speech in English.
result = model.speech2text.infer(audio, language="en", timestamps=True)
print(result.text)
for segment in result.segments:
    print(segment.start, segment.end, segment.text)
""",
    # Canary's door: no language detection, and a target language of its own (ADR-061).
    "automatic-speech-recognition-canary": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. Past 40 s, what the model was trained on, it is decoded in
# overlapping windows and stitched, as NeMo does (see Known limitations for the version this needs).
# `language` is what the audio is in; it is not detected, and defaults to English.
result = model.speech2text.infer(audio)
print(result.text)

# `target_language` is what to WRITE, and it defaults to English: German audio with no target comes
# back translated, and language="de", target_language="de" keeps it German.
print(model.speech2text.infer(audio, language="en", target_language="fr").text)
""",
    # Nemotron 3.5 ASR's door: it identifies the language itself, and takes the checkpoint's own locale
    # names when told.
    "automatic-speech-recognition-nemotron": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. With no `language` the model identifies it itself.
result = model.speech2text.infer(audio)
print(result.text)

# Or name it, in the checkpoint's own locale names: "en-US", "de-DE", "zh-CN", ... (all 121 are in
# `model.contract["asr_languages"]`, "auto" included). A wrong name returns an empty transcript.
print(model.speech2text.infer(audio, language="de-DE").text)
""",
    # A language-prompted recognizer shipped in several precisions: the variants door plus `language=`.
    "automatic-speech-recognition-language-variants": """import loom

# This repo holds more than one precision of the model; name the file you want (see "Files" below).
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# Audio is a mono float list at 16 kHz. With no `language` the model identifies it itself ("auto").
result = model.speech2text.infer(audio)
print(result.text)

# Or name it, in the checkpoint's own prompt names: "de", "fr", "pl", "de-DE", ...
# (all of them, "auto" included, are in `model.contract["asr_languages"]`).
print(model.speech2text.infer(audio, language="de").text)
""",
    # Kyutai STT's door: the same call, at the Mimi codec's 24 kHz. loom does not resample, so a card
    # whose model takes another rate than the 16 kHz every other ASR card assumes has to say so in code.
    "automatic-speech-recognition-24khz": """import loom
from scipy.signal import resample_poly   # any resampler will do

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 24 kHz -- this model's rate, not the 16 kHz most ASR models take
# (`model.contract["sample_rate"]` says so). From a 16 kHz recording, resample it first:
audio_24k = resample_poly(audio, 3, 2).tolist()
result = model.speech2text.infer(audio_24k)
print(result.text)
""",
    # Two TTS snippets, because "TTS" is not one answer. Which one a model gets is `takes_text` below,
    # a per-model fact read off the export rather than assumed from the task -- the single phoneme-ids
    # snippet this used to have was simply wrong for Supertonic, whose GGUF carries its own vocabulary.
    "text-to-speech": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# {slug} is trained on phonemes. Its symbol table ships in the GGUF, so the only piece that is not in
# the file is grapheme-to-phoneme -- a property of the language rather than of this checkpoint, which
# is why it is the `phonemes` extra above rather than part of the model.

# THE FULL-QUALITY PATH: phonemes you produced yourself, with whatever G2P you trust. The symbol table
# in the GGUF is what encodes them, so anything that emits IPA works.
audio = model.text2speech.infer(phonemes="h\u0259\u02c8lo\u028a w\u02c8\u025c\u02d0ld", sample_rate={sample_rate})
audio.save("out.wav")

# THE BUILT-IN PATH: text straight in, phonemized by the bundled rule-based G2P. Good enough for
# shallow orthographies; for English see the note above, and give it a lexicon so it has stress and
# real vowels to work with -- "time" is /t\u026am/ without one.
#
# This repo ships one: open-dict-data/ipa-dict's British English wordlist (MIT,
# lexicons/LICENSE.ipa-dict), ~65k words with stress, as `word<TAB>ipa`. Any such TSV works in its
# place -- a local path, an http(s):// URL, or hf://<dataset repo>/<path>.
loom.phonemizers.set_lexicon("https://huggingface.co/{repo_id}/resolve/main/lexicons/en_UK.tsv")

# sample_rate={sample_rate}: this checkpoint does not carry its own rate, so it is a value you have to
# know from the model's documentation and pass. It is used only if the GGUF declares none; a wrong rate
# does not fail, it plays the voice at the wrong speed.
audio = model.text2speech.infer("hello world", sample_rate={sample_rate})
audio.save("out.wav")
""",
    # The fourth door, and the first non-audio one. Fixed text rather than a placeholder, for the same
    # reason every TTS card says "hello world": the release gate reads the card's OWN output back and
    # grades it, so the sentence has to be one an expectation can be written against.
    # The encoder-decoder text door (family 6). Deliberately the SAME `text2text` interface the causal
    # LMs use: a host asking for text and getting text back should not have to know whether one stack
    # or two produced it, which is what the shared modality pair in `contract()` says.
    #
    # The snippet's prompt carries the INSTRUCTION, because that is how a flan checkpoint is asked --
    # there is no chat template and no system turn, and a bare sentence is out of distribution.
    "text2text-generation": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# The instruction is part of the text -- this is an instruction-TUNED encoder-decoder, not a chat
# model, and it has no template to apply.
print(model.text2text.infer(
    "translate English to German: The weather today is cold and rainy in the north.",
    max_new_tokens=32))

# The same door, on the other tasks this checkpoint was tuned for:
print(model.text2text.infer("Answer the following question. What is the capital of France?"))
print(model.text2text.infer(
    "summarize: The committee met on Tuesday to discuss the annual budget. After three hours of "
    "debate, the members agreed to postpone the vote until the following month, citing incomplete "
    "figures from the finance office.",
    max_new_tokens=64))
""",
    "token-classification": """import loom

model = loom.Model.from_pretrained("{repo_id}")

result = model.text2class.infer("My name is Wolfgang and I live in Berlin")
print(result.text)
# My/O name/O is/O Wolfgang/B-PER and/O I/O live/O in/O Berlin/B-LOC

# The labels come back beside the PIECES the tokenizer produced, not the words you wrote -- a
# WordPiece encode splits unknown and long words, so "Wolfgang" may be one piece here and three in
# another sentence. Joining them back into words is a rule only you can make, which is why both
# halves are handed over rather than one.
for token in result:
    print(token.piece, token.label)

# Every class this checkpoint can choose between, in the order its ids run:
print(result.labels)

# The framing tokens the encode adds ([CLS] and [SEP]) are dropped for you, on the ids the file
# declares rather than on their spelling. Ask for the raw alignment if you want them:
raw = model.text2class.infer("My name is Wolfgang and I live in Berlin", strip_special=False)
print(len(raw), "rows including [CLS] and [SEP], against", len(result), "without")
""",
    # A masked language model (loom.cpp ADR-151): one file, two interfaces. The sentence is fixed so the
    # release gate can expect a word.
    "fill-mask": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# The likeliest words for each [MASK], best first. `top_k` sets how many (5 by default).
fills = model.text2class.infer("The capital of France is [MASK].")
for piece, probability, token in fills[0].candidates:
    print(repr(piece), round(probability, 3))
print(fills.text)  # the sentence with its likeliest word in place

# The same file's encoder: one vector per token, [CLS] and [SEP] included.
embeddings = model.text2embeddings.infer("The capital of France is Paris.")
print(len(embeddings), "tokens x", embeddings.dim)
vector = embeddings.mean()  # one vector for the whole text
""",
    # The same door on a checkpoint whose classes are punctuation MARKS rather than entity TAGS, and
    # the first card in this set whose model is not English-only or WordPiece. Its sentence is fixed for
    # the reason every other one is -- the release gate reads the card's own output back and grades it --
    # and it is deliberately the same sentence the NER card labels, so the two cards demonstrate two
    # readings of one identical call.
    "token-classification-punctuation": """import loom

model = loom.Model.from_pretrained("{repo_id}")

result = model.text2class.infer("hello my name is wolfgang and i live in berlin do you know it")
print(result.text)
# hell/, o/, my/0 name/0 is/0 ... berlin/. do/0 you/0 know/0 it/?

# Every class this checkpoint can choose between, in the order its ids run. "0" is "no mark here",
# which is most tokens in most sentences:
print(result.labels)
# ['0', '.', ',', '?', '-', ':']

# Restoring the text is the point of this model, and the rule is one line long: a mark belongs to the
# WORD, so it is the label on the word's LAST piece. A piece starts a new word when decoding it
# together with the piece before puts a space between them -- which is what the vocabulary knows and
# the piece text alone does not.
restored = ""
for i, token in enumerate(result):
    following = result[i + 1] if i + 1 < len(result) else None
    restored += token.piece
    if following is None or " " in model.detokenize([token.token, following.token]):
        if token.label != "0":
            restored += token.label
        restored += " "
print(restored.strip())
# hello, my name is wolfgang and i live in berlin. do you know it?

# The framing tokens the encode adds (<s> and </s>) are dropped for you, on the ids the file declares
# rather than on their spelling. Ask for the raw alignment if you want them:
raw = model.text2class.infer("hello my name is wolfgang and i live in berlin do you know it",
                             strip_special=False)
print(len(raw), "rows including <s> and </s>, against", len(result), "without")
""",
    # Family 13 (ADR-062). Every one of these runs the WHOLE clip in one call and returns the model's
    # own distribution -- the rows, the label names and the time each frame row starts at are read off
    # the file -- so what differs between the three classifier cards is only what a reader does with
    # the rows. The release gate grades the last result each card binds.
    "audio-classification-vad": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. One call over the whole clip, one row per {frame_ms} ms frame back.
result = model.speech2class.infer(audio)
print(result.granularity, result.labels)
# frame ['non_speech', 'speech']

# A probability per frame, not a decision: the threshold and any smoothing are yours. With a plain
# 0.5 threshold, the speech curve becomes segments:
speech = result.probability("speech")
segments, start = [], None
for t, p in zip(result.times, speech):
    if p >= 0.5 and start is None:
        start = t
    elif p < 0.5 and start is not None:
        segments.append((round(start, 2), round(t, 2)))
        start = None
if start is not None:
    segments.append((round(start, 2), round(len(audio) / 16000, 2)))
print(segments)   # [(start_seconds, end_seconds), ...]
""",
    "audio-classification-language": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz, one whole clip per call. The answer is one row: a probability
# for every language the model knows, labelled "<code>: <name>".
result = model.speech2class.infer(audio)
print(result.best[0])
# en: English

# Closely related languages share probability, so read the top few rather than only the first:
for label, p in result.top(3):
    print(f"{label:24s} {p:.3f}")
""",
    "audio-classification-segmentation": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. The model was trained on 10-second windows; a longer
# recording is processed by sliding one over it.
window = audio[:10 * 16000]
result = model.speech2class.infer(window)
print(result.labels)
# ['non_speech', 'speaker1', 'speaker2', 'speaker3', 'speaker1+speaker2', 'speaker1+speaker3', 'speaker2+speaker3']
print(len(result), "frames,", round(result.frame_rate, 2), "per second")

# Each frame's most likely speaker SET, collapsed into turns. The speaker numbers are local to this
# window: telling who is who across windows takes an embedding model and a clustering step.
turns = []
for t, label in zip(result.times, result.best):
    if not turns or turns[-1][1] != label:
        turns.append((round(t, 2), label))
for start, label in turns:
    print(f"{start:6.2f}s  {label}")
""",
    # A frame-level feature extractor: one vector per frame. The door (loom-py-rt 1.0.0rc15) cuts the
    # flat answer into rows by the file's declared `loom.output.embedding_dim` and puts a time on each
    # from its frame rate (loom.cpp ADR-062), so the card does no arithmetic of its own. Plain lists,
    # because `loom-py-rt` has no numpy dependency and the card installs nothing else. `{gguf}` because
    # the repo carries several precisions and `from_pretrained` will not choose.
    "audio-frame-embedding": """import loom

# This repo holds four precisions of one model; name the file you want (see "Files" below).
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# Audio is a mono float list at 16 kHz. The answer is one row of features per frame, and each row
# knows when its frame starts.
features = model.speech2embeddings.infer(audio)
print(len(features), features.dim)
# one row per {frame_ms} ms of audio, 128 features each: 550 128 for an 11 s clip
for start, row in zip(features.times[:3], features.rows[:3]):
    print(f"{start:.2f}s", [round(x, 3) for x in row[:4]])

# Each row describes the speech about 100 ms before its frame ends; a wake-word classifier is trained
# on a window of these rows, and its decision rule is yours.
""",
    "audio-embedding": """import math

import loom

model = loom.Model.from_pretrained("{repo_id}")

# Audio is a mono float list at 16 kHz. One call embeds one clip; the vector comes back unnormalised.
embedding = model.speech2embeddings.infer(audio)
print(len(embedding))
# 192

# "Same speaker?" is a comparison between two embeddings, and the threshold is yours. Two halves of
# one recording score high; two different voices score near zero.
def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))

half = len(audio) // 2
first = model.speech2embeddings.infer(audio[:half])
second = model.speech2embeddings.infer(audio[half:])
print(f"{cosine(first, second):.2f}")
""",
    # A codec DECODER, which is the one card here whose input a reader cannot type. Codes come from
    # an encoder or from an AR codec-token LM, so the snippet demonstrates the GEOMETRY -- how many
    # streams, how wide, how many frames to a second -- and decodes a run of them. The numbers it
    # prints are what the release gate grades, and they are the exact thing that was silently wrong in
    # the first working export of this family: a decoder that returns one frame's worth of audio for
    # any input produces a plausible file and the wrong length.
    "audio-codec": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# The geometry a caller needs, declared by the file rather than looked up in a paper:
n_codebooks = model.hparam("codec.n_codebooks")       # code streams per frame
codebook_size = model.hparam("codec.codebook_size")   # valid id range per stream
frame_rate = model.hparam("codec.frame_rate", "f32")  # codes per second
print(n_codebooks, codebook_size, frame_rate, model.contract["sample_rate"])

# Codes are FRAME-MAJOR: all `n_codebooks` codes for frame 0, then frame 1, and so on. This file
# is the DECODE half -- real codes come from the matching encoder, or an AR model that emits them.
frames = round(frame_rate)                            # one second of audio
codes = [[0] * n_codebooks for _ in range(frames)]
audio = model.codes2speech.infer(codes)
print(len(audio), "samples at", audio.sample_rate, "Hz =", round(audio.duration, 3), "s")
audio.save("out.wav")

# A flat list works too, and is what a driver that emitted the codes hands over. One that is not a
# whole number of frames is refused rather than reinterpreted at a different width.
audio = model.codes2speech.infer([0] * (frames * n_codebooks))
""",
    # An AR codec-token LM, which is the one card here whose model does not produce its own output
    # kind: it emits codec TOKENS and a second file turns them into audio (loom.cpp ADR-022). So the
    # snippet is the only one that loads two models, and the chaining -- two calls and the array
    # between them -- is the thing it exists to show.
    #
    # **The seed is in the snippet, and it is not decoration.** This checkpoint declares
    # `do_sample: true` at temperature 1.8 with classifier-free guidance, which is genuinely
    # high-variance: of four seeds tried on this sentence, one gave it back verbatim, one gave
    # laughter and two gave near-silence, and `transformers` behaves the same way (loom.cpp
    # Retro-032). A card that drew an unseeded sample would look like a broken model to whoever ran
    # it next.
    "text-to-codes": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# What comes back is codec TOKENS, not audio -- frame-major, one row per frame, `n_codebooks` wide.
# `max_new_tokens` counts AUDIO FRAMES rather than decoder steps.
codes = model.text2codes.infer(
    "[S1] Hey, can you shut down the computer, my friend?",
    max_new_tokens=260, seed=1234,
)
print(len(codes), "frames x", len(codes[0]), "codebooks")

# The second half of the pair, in a repo of its own: one codec serves many models like this one, and
# the codes are worth having on their own -- cache them, edit them, decode them somewhere else.
codec = loom.Model.from_pretrained("loom-ai-org/dac-44khz-loom")
audio = codec.codes2speech.infer(codes)
print(len(audio), "samples at", audio.sample_rate, "Hz =", round(audio.duration, 2), "s")
audio.save("out.wav")

# Nothing goes between those two calls. Both files declare the width of a frame, so a pair that does
# not fit says so instead of producing audio of the wrong duration:
print(model.hparam("codec.n_codebooks"), "==", codec.hparam("codec.n_codebooks"))

# This model SAMPLES by default, at the settings its own generation config declares. `seed=` above is
# what makes a result reproducible; drop it for a different take, or decode greedily for the same
# answer every time -- greedy is much flatter, and not what this checkpoint was tuned for.
print(model.hparam("sampling.temperature", "f32"), model.hparam("sampling.guidance_scale", "f32"))
""",
    "text-to-codes-voice-clone": """import loom
import librosa

model = loom.Model.from_pretrained("{repo_id}")

# The voice is a REFERENCE CLIP, not a speaker id -- this checkpoint carries no speaker table. A few
# clear seconds is enough. 24 kHz is what the speaker encoder expects, so resample on the way in.
reference, _ = librosa.load("reference.wav", sr=24000)

# What comes back is codec TOKENS, not audio -- frame-major, one row per frame, 16 codebooks wide.
# `max_new_tokens` counts AUDIO FRAMES, at 12.5 per second.
codes = model.text2codes.infer(
    "The quick brown fox jumps over the lazy dog.",
    waveform=reference.tolist(),
    language_id=2050,          # English; see "Known limitations" for the rest
    max_new_tokens=200, seed=1234,
)
print(len(codes), "frames x", len(codes[0]), "codebooks")

# The other half of the pair, in a repo of its own: the codec serves every size and variant of this
# talker, and the codes are worth having on their own -- cache them, edit them, decode them elsewhere.
codec = loom.Model.from_pretrained("loom-ai-org/qwen3-tts-tokenizer-12hz-loom")
audio = codec.codes2speech.infer(codes)
print(len(audio), "samples at", audio.sample_rate, "Hz =", round(audio.duration, 2), "s")
audio.save("out.wav")

# Nothing goes between those two calls. Both files declare the width of a frame, so a pair that does
# not fit says so instead of producing audio of the wrong duration:
print(model.hparam("codec.n_codebooks"), "==", codec.hparam("codec.n_codebooks"))

# This model SAMPLES by default, at its own generation config's settings. `seed=` is what makes a
# take reproducible; pass temperature=0 for greedy, which reproduces `transformers` exactly.
print(model.hparam("sampling.temperature", "f32"),
      model.hparam("sampling.repetition_penalty", "f32"))
""",
    # MusicGen: Dia's two-file shape with EnCodec as the codec. The prompt is a DESCRIPTION of the
    # music, and the frame rate (50 per second) is what a reader needs to choose a length.
    "text-to-codes-musicgen": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# The prompt DESCRIBES the music -- genre, instruments, mood. What comes back is EnCodec TOKENS, not
# audio: frame-major, 4 codebooks wide, 50 frames per second, so max_new_tokens=250 is five seconds.
codes = model.text2codes.infer("80s pop track with bassy drums and synth", max_new_tokens=250, seed=1)
print(len(codes), "frames x", len(codes[0]), "codebooks")

# The second half of the pair, in a repo of its own: the codec this model was trained with.
codec = loom.Model.from_pretrained("loom-ai-org/encodec-32khz-loom")
audio = codec.codes2speech.infer(codes)
print(len(audio), "samples at", audio.sample_rate, "Hz =", round(audio.duration, 2), "s")
audio.save("out.wav")

# Nothing goes between those two calls. Both files declare the width of a frame:
print(model.hparam("codec.n_codebooks"), "==", codec.hparam("codec.n_codebooks"))

# This model SAMPLES by default, with classifier-free guidance; `seed=` pins a take, and
# temperature=0 decodes greedily (transformers' generate(do_sample=False), code for code).
print(model.hparam("sampling.top_k"), model.hparam("sampling.guidance_scale", "f32"))
""",
    # MOSS-TTS: Dia's two-file shape with a different codec, a `language=` and no guidance. The codec
    # is 32 codebooks wide and this model emits 12; the codec declares an absent id and
    # `codes2speech` fills the rows with it, so nothing goes between the two calls here either.
    "text-to-codes-moss": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# What comes back is codec TOKENS, not audio -- frame-major, one row per frame, 12 codebooks wide, at
# 12.5 frames per second. `language=` is one of the codes in model.contract["languages"].
codes = model.text2codes.infer("The quick brown fox jumps over the lazy dog.", language="en", seed=1)
print(len(codes), "frames x", len(codes[0]), "codebooks")

# The second half of the pair, in a repo of its own. The codec has 32 codebooks and decodes the first
# 12 as a prefix: it declares which id means "absent", and codes2speech fills each row out with it.
codec = loom.Model.from_pretrained("loom-ai-org/moss-audio-tokenizer-v2-loom")
audio = codec.codes2speech.infer(codes)
print(audio.channels, "channels at", audio.sample_rate, "Hz =", round(audio.duration, 2), "s")
audio.save("out.wav")                         # 48 kHz stereo

# This model SAMPLES by default, at upstream's recommended settings; `seed=` pins a take. Greedy
# (both draws) reproduces upstream's generate(do_sample=False) exactly:
greedy = model.text2codes.infer("Hello there.", language="en", temperature=0, text_temperature=0,
                                max_new_tokens=20)
""",
    # Audio8-TTS: MOSS's two-file shape with its own codec, no language and a sampled default.
    "text-to-codes-audio8": """import loom

model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# What comes back is codec TOKENS, not audio -- frame-major, one row per frame, 10 codebooks wide, at
# 21.5 frames per second. The model reads the language from the text.
codes = model.text2codes.infer("The quick brown fox jumps over the lazy dog.", seed=1)
print(len(codes), "frames x", len(codes[0]), "codebooks")

# The second half of the pair, in a repo of its own: the codec this model's checkpoint ships.
codec = loom.Model.from_pretrained("loom-ai-org/audio8-tts-codec-loom")
audio = codec.codes2speech.infer(codes)
print(len(audio), "samples at", audio.sample_rate, "Hz =", round(audio.duration, 2), "s")
audio.save("out.wav")                         # 44.1 kHz mono

# Nothing goes between those two calls. Both files declare the width of a frame:
print(model.hparam("codec.n_codebooks"), "==", codec.hparam("codec.n_codebooks"))

# This model SAMPLES by default; `seed=` pins a take. temperature=0 decodes greedily and reproduces
# upstream's generate(do_sample=False) code for code:
greedy = model.text2codes.infer("Hello there.", temperature=0, max_new_tokens=40)
""",
    "text-to-speech-with-vocab": """import loom

model = loom.Model.from_pretrained("{repo_id}")

# This model encodes text itself -- no phonemiser needed at all.
print(model.tokenizer)                       # kind, vocabulary size, default language

# sample_rate={sample_rate}: a rate is not something a checkpoint necessarily carries, so it is a value
# you have to know from the model's documentation and pass. It is used only if the GGUF declares none;
# a wrong rate does not fail, it plays the voice at the wrong speed.
audio = model.text2speech.infer("hello world", sample_rate={sample_rate})
audio.save("out.wav")

# That uses the voice the file itself defaults to. Whether it carries others is under "Known
# limitations" (and, where it does, a section below says how to pick one).
""",
    # `text-to-speech-with-vocab` for a repo of several precisions (Pocket TTS): the same door, with the
    # file named, because `from_pretrained` refuses to choose between GGUFs.
    "text-to-speech-with-vocab-variants": """import loom

# This repo holds more than one precision of the model; name the file you want (see "Files" below).
model = loom.Model.from_pretrained("{repo_id}", "{gguf}")

# This model encodes text itself -- no phonemiser needed at all.
print(model.tokenizer)                       # kind, vocabulary size, default language

# sample_rate={sample_rate}: a rate is not something a checkpoint necessarily carries, so it is a value
# you have to know from the model's documentation and pass. It is used only if the GGUF declares none;
# a wrong rate does not fail, it plays the voice at the wrong speed.
audio = model.text2speech.infer("hello world", sample_rate={sample_rate})
audio.save("out.wav")

# That uses the voice the file itself defaults to. Whether it carries others is under "Known
# limitations" (and, where it does, a section below says how to pick one).
""",
    # F5-TTS: a voice-cloning TTS with no voice of its own, so every call takes a reference clip AND its
    # transcript, through `Text2Speech`'s `reference=` door (loom.cpp ADR-056), which joins them the way
    # `loom_cli --ref-text` does. That door shipped in loom-py-rt 1.0.0rc12, so this card must not be
    # published before that release is on PyPI (loom.cpp's Host API item). The example clip is JFK's
    # (public domain), the one the model-card gate stands in for the reader's recording, so the
    # transcript below is its own.
    "text-to-speech-voice-clone": """import loom
import librosa

model = loom.Model.from_pretrained("{repo_id}")

# The voice is a REFERENCE CLIP plus WHAT IT SAYS, word for word -- this model has no voice of its own.
# A few clear seconds (at most ~12) is enough. It reads audio at {sample_rate} Hz, so resample on the way in.
reference, _ = librosa.load("reference.wav", sr={sample_rate})
reference_text = ("And so, my fellow Americans, ask not what your country can do for you; "
                  "ask what you can do for your country.")

# The model in-fills ONE spectrogram whose first frames are the reference; the door joins the transcript
# to the text and returns only the GENERATED speech, at {sample_rate} Hz.
audio = model.text2speech.infer("hello world", reference=reference.tolist(),
                                reference_text=reference_text, seed=42)
audio.save("out.wav")
""",
}


# The STREAMING section each card gets (loom-py-rt 1.0.0's stream doors; loom.cpp Epic-06): one block, after
# the usage snippet, continuing from the `model` it loaded. Which block is the door's, and what it says is
# whether the FILE's driver has the live path (`stream_open` / `stream_feed` / `stream_finish`,
# `driver_streams`) -- a door without one still streams for a TTS (a sentence per `infer`) and a recogniser
# (Silero VAD lines, ADR-127), and does not for the others, which then get no section.
#
# **A block binds no result the card gate grades.** The gate grades the LAST value of a shape the card binds
# (a waveform, a transcription, a frame answer), and a stream's pieces have those shapes; a block that left
# one bound would have the gate grade a piece instead of the card's own result -- which is how Paradee's
# card failed on the 1.0.0 sweep. So pieces stay inside comprehensions, and what is bound is a stream, a
# list or a number.
_ASR_LIVE = """# Live: push audio as it arrives -- here a second at a time, as a microphone would hand it over -- and
# read the transcript as it grows. `update.revised` is True when earlier text changed (a model that
# re-decodes as audio arrives); `finish()` decodes what is left.
stream = model.speech2text.stream()
step = {rate}                              # one second of audio
for start in range(0, len({speech}), step):
    update = stream.push({speech}[start:start + step])
    if update.delta:
        print(f"{update.seconds:5.1f} s  {update.text}")
print(stream.finish().text)
"""
_ASR_LINES = """# Live, in lines of speech: this file has no live path of its own, so the stream cuts the audio into lines
# with Silero VAD and re-runs the one pass over each line a push touches (loom.cpp ADR-127). Push audio as
# it arrives -- here a second at a time -- and read the lines that changed.
vad = loom.Model.from_pretrained("loom-ai-org/silero-vad-loom")
stream = model.speech2text.stream(vad=vad)
step = 16000                              # one second of audio
for start in range(0, len({speech}), step):
    for line in stream.push({speech}[start:start + step]):
        print(("final " if line.complete else "...   ") + line.text)
for line in stream.finish():
    print("final " + line.text)
"""
_TTS_LIVE = """# Live: the audio a piece at a time, cut by the model's own driver -- joined, the pieces are `infer`'s
# waveform (`stream.exact`). Play each piece as it comes.
stream = model.text2speech.stream("Hello there. How are you today?"{tts_args})
sizes = [len(piece) for piece in stream]
print(stream.exact, len(sizes), "pieces,", round(stream.seconds, 2), "s")
"""
_TTS_SENTENCES = """# A sentence at a time: this file has no live path of its own, so the stream speaks the text one sentence
# per `infer` call (`stream.exact` is False: the joins differ from one call over the whole text). Play
# each piece as it comes.
stream = model.text2speech.stream("Hello there. How are you today?"{tts_args})
sizes = [len(piece) for piece in stream]
print(stream.exact, len(sizes), "pieces,", round(stream.seconds, 2), "s")
"""
_FRAMES_LIVE = """# Live: push audio as it arrives -- here a second at a time -- and read each frame's answer once its audio
# is in. The rows of every push joined are what one `infer` over the whole audio returns.
stream = model.{door}.stream()
step = 16000                              # one second of audio
answers = [stream.push(audio[start:start + step]) for start in range(0, len(audio), step)]
answers.append(stream.finish())
print(sum(len(answer) for answer in answers), "rows,", stream.frame_rate, "per second")
"""
_CODEC_LIVE = """# Live: push codes as they arrive and get their audio back; the pieces joined are what one `infer` over
# every frame pushed returns.
stream = model.codes2speech.stream()
pieces = [stream.push(codes[i:i + 4]) for i in range(0, len(codes), 4)]
pieces.append(stream.finish())
print(sum(len(piece) for piece in pieces), "samples")
"""
_CODES_LIVE = """# Live: the codes as they are drawn, each piece decoded as it arrives -- the two streams chained
# (loom.cpp ADR-102). Play each piece as it comes.
sizes = [len(piece) for piece in codec.codes2speech.stream(model.text2codes.stream({codes_args}))]
print(len(sizes), "pieces,", sum(sizes), "samples")
"""
_TOKENS_LIVE = """# The same, handed back as it is drawn:
for piece in model.text2text.{call}:
    print(piece, end="", flush=True)
print()
"""
# Per usage snippet: (live-path block, block for a file without one) -- None where that case gets no section.
_ASR = (_ASR_LIVE.replace("{speech}", "audio").replace("{rate}", "16000"), _ASR_LINES.replace("{speech}", "audio"))
STREAM_SNIPPETS = {
    "automatic-speech-recognition": _ASR,
    "automatic-speech-recognition-variants": _ASR,
    "automatic-speech-recognition-multilingual": _ASR,
    "automatic-speech-recognition-canary": _ASR,
    "automatic-speech-recognition-nemotron": _ASR,
    "automatic-speech-recognition-language-variants": _ASR,
    # Kyutai's rate is 24 kHz, and the snippet resamples to `audio_24k` (VAD lines are 16 kHz: live only).
    "automatic-speech-recognition-24khz": (_ASR_LIVE.replace("{speech}", "audio_24k").replace("{rate}", "24000"), None),
}
for _key, _args in (("text-to-speech-with-vocab", ", sample_rate={sample_rate}"),
                    ("text-to-speech-with-vocab-variants", ", sample_rate={sample_rate}"),
                    ("text-to-speech-voices", ""), ("text-to-speech-lexicon", ""),
                    ("text-to-speech-lexicon-espeak", ""), ("text-to-speech-arpabet", ""),
                    ("text-to-speech-kokoro", ""), ("text-to-speech-dizione", ", speaker=1"),
                    ("text-to-speech-kale", ', voice="kenzie"'),
                    # After the snippet's `set_lexicon`, so its text door has the lexicon it set.
                    ("text-to-speech", ", sample_rate={sample_rate}"),
                    ("text-to-speech-voice-clone",
                     ", reference=reference.tolist(), reference_text=reference_text, seed=42")):
    STREAM_SNIPPETS[_key] = (_TTS_LIVE.replace("{tts_args}", _args), _TTS_SENTENCES.replace("{tts_args}", _args))
for _key in ("audio-classification-vad", "audio-classification-segmentation"):
    STREAM_SNIPPETS[_key] = (_FRAMES_LIVE.replace("{door}", "speech2class"), None)
STREAM_SNIPPETS["audio-frame-embedding"] = (_FRAMES_LIVE.replace("{door}", "speech2embeddings"), None)
STREAM_SNIPPETS["audio-codec"] = (_CODEC_LIVE, None)
for _key, _args in (("text-to-codes", '"[S1] Hello there.", max_new_tokens=60, seed=1234'),
                    ("text-to-codes-voice-clone",
                     '"Hello there.", waveform=reference.tolist(), language_id=2050, max_new_tokens=40, seed=1234'),
                    ("text-to-codes-musicgen", '"80s pop track with bassy drums and synth", max_new_tokens=100, seed=1'),
                    ("text-to-codes-moss", '"Hello there.", language="en", max_new_tokens=40, seed=1'),
                    ("text-to-codes-audio8", '"Hello there.", max_new_tokens=40, seed=1')):
    STREAM_SNIPPETS[_key] = (_CODES_LIVE.replace("{codes_args}", _args), None)
for _key, _call in (("text-generation", 'stream("The capital of France is", max_new_tokens=14)'),
                    ("text-generation-chat", 'chat_stream("Name one river in Brazil.", max_new_tokens=64)'),
                    ("text2text-generation",
                     'stream("translate English to German: The weather is cold.", max_new_tokens=32)')):
    STREAM_SNIPPETS[_key] = (_TOKENS_LIVE.replace("{call}", _call), None)


def stream_snippet(card: "ModelCard", live: bool) -> Optional[str]:
    """The streaming block for this card, or None: see `STREAM_SNIPPETS`."""
    pair = STREAM_SNIPPETS.get(snippet_key(card))
    return None if pair is None else pair[0 if live else 1]


def driver_streams(gguf_path: Path) -> bool:
    """Whether the file's driver has the live path every engine stream opens: `stream_open`, `stream_feed`
    and `stream_finish` (loom.cpp's `TranscriptionStream` / `SpeechStream` / `FrameStream::supported`)."""
    import re
    from gguf import GGUFReader

    field = GGUFReader(str(gguf_path)).fields.get("model.driver_script")
    if field is None:
        return False
    source = bytes(field.parts[field.data[0]]).decode("utf-8", "replace")
    return all(re.search(rf"(?:\bfunction\s+{fn}\s*\(|\b{fn}\s*=\s*function\b)", source)
               for fn in ("stream_open", "stream_feed", "stream_finish"))


#: The only placeholders a usage snippet may carry. Substituted by name rather than through
#: `str.format`, which was the previous mechanism and is wrong for this content: a snippet is PYTHON,
#: and Python has braces. The first card to write `{n_codebooks}` inside an explanatory comment
#: crashed the build with `KeyError: 'n_codebooks'`, and the first one to show a dict or a set literal
#: would have done the same. Targeted replacement cannot: an unknown brace is just text.
SNIPPET_PLACEHOLDERS = ("repo_id", "slug", "sample_rate", "frame_ms", "gguf")


def render_snippet(text: str, **values) -> str:
    """One usage snippet with its placeholders filled in.

    Raises on a placeholder this table does not know rather than leaving it in the published card:
    a card that shipped a literal `{voice}` would be telling a reader to type it.
    """
    unknown = set(values) - set(SNIPPET_PLACEHOLDERS)
    if unknown:
        raise ValueError(f"unknown snippet placeholder(s) {sorted(unknown)}; "
                         f"add them to SNIPPET_PLACEHOLDERS if they are real")
    for key in SNIPPET_PLACEHOLDERS:
        text = text.replace("{" + key + "}", str(values.get(key, "")))
    return text


def repo_id(card: ModelCard) -> str:
    return f"loom-ai-org/{card.slug}-loom"


def snippet_key(card: ModelCard) -> str:
    """Which `USAGE_SNIPPETS` entry this model's card gets. The task decides it for every family except
    TTS, where whether the GGUF carries a vocabulary is a per-model fact -- see `takes_text`."""
    if card.snippet:
        return card.snippet
    if card.task_type == "text-generation" and card.chat:
        return "text-generation-chat"
    if card.task_type == "text-to-speech" and card.takes_text:
        return "text-to-speech-with-vocab"
    if card.task_type == "automatic-speech-recognition" and card.selects_language:
        return "automatic-speech-recognition-multilingual"
    if card.task_type == "token-classification" and card.restores_punctuation:
        return "token-classification-punctuation"
    if card.task_type == "text-to-codes" and card.clones_voice:
        return "text-to-codes-voice-clone"
    return card.task_type


def resolve_checkpoint(card: ModelCard, models_root: Path) -> Path:
    return card.checkpoint if card.checkpoint.is_absolute() else models_root / card.checkpoint


def export_args(card: ModelCard) -> List[str]:
    args = []
    if card.export_task:
        args += ["--task", card.export_task]
    if card.export_model:
        args += ["--model", card.export_model]
    return args


def render_readme(card: ModelCard, gguf_name: str, runtime: Optional[Tuple[str, List[str]]] = None,
                  text_runtime: Optional[Tuple[str, List[str]]] = None,
                  feature_runtime: Optional[Tuple[str, List[Tuple[str, str]]]] = None,
                  live: bool = False) -> str:
    # A TTS snippet interpolates `sample_rate`, so an entry that never set one would render the literal
    # `sample_rate=None` into a card telling readers to pass it -- a wrong example is worse than no
    # example, and this is the only field where the value cannot be checked against anything on disk.
    if card.task_type == "text-to-speech" and not card.sample_rate:
        raise ValueError(
            f"{card.slug}: no sample_rate. Every TTS card's usage snippet states one, because a rate is "
            f"not something these checkpoints carry -- look it up in the model's documentation and "
            f"record it on the catalogue entry, with where you got it."
        )

    if card.variants and card.packages:
        raise ValueError(f"{card.slug}: `variants` (precisions of one model) and `packages` (several "
                         f"models) do not combine.")
    n_files = len(card.variants or card.packages)
    if n_files and "{gguf}" not in USAGE_SNIPPETS[snippet_key(card)]:
        raise ValueError(f"{card.slug}: the repo carries {n_files} GGUFs and its snippet "
                         f"does not name one; `from_pretrained` refuses to choose.")
    if "{frame_ms}" in USAGE_SNIPPETS[snippet_key(card)] and not card.frame_ms:
        raise ValueError(f"{card.slug}: no frame_ms, and its usage snippet states the frame length.")

    lang_lines = "".join(f"- {code}\n" for code in card.language)
    frontmatter = ["---", f"license: {card.license_id}"]
    if card.language:
        frontmatter += ["language:", lang_lines.rstrip("\n")]
    if card.base_repo:
        frontmatter += [f"base_model:", f"- {card.base_repo}"]
    # `tags:` carries the CANONICAL task, and that is not decoration. Two readers need it.
    #
    # `upload_all.py` refuses to publish a card whose task contradicts the GGUF beside it -- the
    # failure being a card regenerated from one catalogue entry beside weights rebuilt from another,
    # which nothing downstream would notice. That check used to compare `pipeline_tag` against the
    # file's `loom.task` directly, which worked only while the two vocabularies were the same one.
    # They are not any more: three canonical tasks have no HuggingFace tag (`audio-codec`,
    # `text-to-codes`, `text2text-generation`), so the card publishes a recognized tag and states its
    # real task here. The uploader then compares two SELF-declarations rather than consulting a
    # mapping table that would be a second authority able to drift.
    #
    # It is also the honest thing to show a reader: `dia-1.6b`'s page says `pipeline_tag:
    # text-to-speech` because that is what the Hub understands, and `text-to-codes` because that is
    # what the model does.
    frontmatter += [f"pipeline_tag: {card.pipeline_tag or card.task_type}",
                    "tags:", "- loom", f"- {card.task_type}",
                    "library_name: loom-py-rt", "---", ""]

    if card.base_repo:
        source_line = f"[`{card.base_repo}`](https://huggingface.co/{card.base_repo})"
    else:
        source_line = f"[{card.source_name}]({card.source_url})"

    if card.license_id == "other":
        if card.license_name and card.license_url:
            license_line = f"[{card.license_name}]({card.license_url}) -- inherited from the base model above."
        elif card.license_name:
            license_line = f"{card.license_name} -- inherited from the base model above."
        else:
            license_line = "Inherited from the base model above; see its repo for terms."
    else:
        license_line = f"`{card.license_id}`, inherited from the base model above."

    if card.language:
        lang_line = ", ".join(f"`{c}`" for c in card.language)
    else:
        lang_line = "(none tagged upstream)"
    if card.language_note:
        lang_line += f"\n\n{card.language_note}"

    limitations_section = f"\n## Known limitations\n\n{card.limitations}\n" if card.limitations else ""
    # Both land verbatim: `usage_extra` right after the snippet's closing fence, `extra_files` as
    # further bullets under the GGUF's own.
    usage_extra_section = f"\n{card.usage_extra}\n" if card.usage_extra else ""
    # Right after the usage snippet, so it continues from the `model` that loaded and every later block
    # still runs after it, as before.
    streaming = stream_snippet(card, live)
    streaming_section = (
        "\n### Streaming\n\n```python\n"
        + render_snippet(streaming, repo_id=repo_id(card), slug=card.slug, sample_rate=card.sample_rate,
                         frame_ms=card.frame_ms, gguf=gguf_name)
        + "```\n") if streaming else ""

    # Phoneme-input TTS needs one more extra than everything else, and needs saying WHY. The phonemizer
    # is optional (`loom-py-rt` declares no runtime dependencies on purpose), so a card that installs
    # only `[hub]` and then calls the text door sends the reader to a LookupError; and a card that
    # installs it without qualification implies the result is production-quality English, which
    # rule-based transduction is not. `takes_text` is the discriminator, same as for the snippet:
    # Supertonic encodes graphemes itself and needs none of this.
    needs_phonemes = card.task_type == "text-to-speech" and not card.takes_text
    install_extras = "hub,phonemes" if needs_phonemes else "hub"
    # The note describes orthography2ipa as THE front end, which is wrong for a model whose door runs
    # its own (tiny-voca's dizione, ADR-133; Paradee's misaki and G2P, ADR-135): there the fallback is
    # stated in the card's limitations.
    phonemizer_note = (PHONEMIZER_NOTE if needs_phonemes
                       and card.snippet not in ("text-to-speech-dizione", "text-to-speech-kokoro") else "")
    # `pip install -U` reaches the newest runtime, but a reader who already has an older one pinned
    # meets the file before they meet the error; the error names the op and not the release.
    runtime_note = ""
    # A release at or below the floor is what the install line already asks for.
    from packaging.version import Version
    floor = Version(RUNTIME_FLOOR)
    runtime = runtime if runtime and Version(runtime[0]) > floor else None
    text_runtime = text_runtime if text_runtime and Version(text_runtime[0]) > floor else None
    feature_runtime = feature_runtime if feature_runtime and Version(feature_runtime[0]) > floor else None
    if runtime and feature_runtime:
        from packaging.version import Version
        if Version(feature_runtime[0]) >= Version(runtime[0]):
            runtime = None          # the newer release carries the ops too; one note, not two
    if runtime:
        version, ops = runtime
        named = " and ".join(f"`{op}`" for op in ops)
        runtime_note = (f"\n**Needs `loom-py-rt` {version} or later.** This file uses the engine's {named} "
                        f"op{'s' if len(ops) > 1 else ''}, new in that release; an older runtime stops "
                        f"with `unknown op '{ops[0]}'`.\n")
    if text_runtime:
        version, rules = text_runtime
        runtime_note += (f"\n**Needs `loom-py-rt` {version} or later to read text exactly as the reference "
                         f"does.** This file's text front end uses {' and '.join(rules)}, new in that release. "
                         f"An older runtime loads it and speaks, but prepares some text differently: dashes, "
                         f"curly quotes, and a period between two numbers.\n")
    if feature_runtime:
        version, features = feature_runtime
        uses = " and ".join(what for what, _ in features)
        older = "; ".join(o for _, o in features)
        runtime_note += (f"\n**Needs `loom-py-rt` {version} or later.** This file uses {uses}, new in that "
                         f"release: {older}.\n")
    if card.vc4_fuse_off and floor < Version("1.0.0"):   # 1.0.0 fixes the VC4 fusion (Retro-109)
        named = " and ".join(f"`{name}`" for name in card.vc4_fuse_off)
        one = len(card.vc4_fuse_off) == 1
        runtime_note += (
            f"\n**On a Raspberry Pi Zero or Pi 1-3 with `loom-py-rt` 1.0.0rc20 or earlier, set "
            f"`GGML_VC4_FUSE=0` before loading {named}.** The GPU backend in those releases aborts on "
            f"{'this file' if one else 'these files'} under the default `device=\"auto\"` (a `GGML_ASSERT` "
            f"in `conv_f32_run`). The variable turns off its fusion and the GPU still runs the "
            f"convolutions; `device=\"cpu\"` also works. `loom-py-rt` 1.0.0 fixes it, and no other "
            f"machine is affected.\n")
    extra_files_section = "".join(f"- {bullet}\n" for bullet in card.extra_files)
    weights_line = ("Weights are unmodified; this repo packages the same parameters into\n"
                    "loom.cpp's GGUF format.")
    if card.packages:
        weights_line = ("Each file is one upstream voice, its parameters in loom.cpp's GGUF format "
                        "(see Files).")
    if card.variants:
        weights_line = ("The F32 file carries the same parameters unmodified, in loom.cpp's GGUF "
                        "format;\nthe others are quantized from them (see Files).")
    # A card whose snippet calls `infer` directly is already ON the layer the paragraph below would
    # point down to, so it says that instead of calling `infer` a door.
    if "model.infer(" in USAGE_SNIPPETS[snippet_key(card)]:
        layer_line = (
            "The call above is `model.infer(...)`, which passes your arguments straight to the driver "
            "this GGUF\nembeds; no high-level door answers this model's output yet.")
    else:
        layer_line = (
            "The call above is the high-level door: one per task, named for the modality pair it maps "
            "between, with\nthe windowing, sampling and assembly this model needs already applied. "
            "Under it, `model.infer(...)`\npasses your arguments straight to the driver this GGUF "
            "embeds -- which is where you go for a knob the\ndoor does not name.")
    if card.variants:
        gguf_files_section = (
            "One model in several precisions; every file carries the same graph and driver. The "
            "quantized ones pack the convolution and projection weights (`loom-export --quantize "
            "<type>`), so their numbers differ from the original model's by the amount noted.\n\n"
            + "".join(f"- `{variant_gguf_name(card, qtype)}` -- {note}\n" for qtype, note in card.variants))
    elif card.packages:
        gguf_files_section = (
            "Several voices; each file is its own model, exported from its own upstream package, with "
            "its own graph and driver.\n\n"
            + "".join(f"- `{name}` -- {note}\n" for _, name, note in card.packages))
    else:
        gguf_files_section = f"- `{gguf_name}` -- the model, exported with loom-exporter.\n"
    # Named in the Files list rather than left to be discovered from the byte count: a quantized
    # export is not the same artifact as the F32 one, and a reader comparing this against their own
    # export needs to know which they are looking at.

    body = f"""# {card.title}

{card.summary}

This is a [loom.cpp](https://github.com/loom-ai-org/loom.cpp) export: a single self-describing GGUF
that carries its own graph topologies, tokenizer (if any) and driver script, produced by
[loom-exporter]({EXPORTER_URL}).

## Original model

Exported from {source_line}. {weights_line}

## License

{license_line}

## Language(s)

{lang_line}

## Usage

Run it with [loom-py]({LOOM_PY_URL}) -- `loom-py-rt` on PyPI:

```sh
pip install -U "loom-py-rt[{install_extras}]>={RUNTIME_FLOOR}"
```
{runtime_note}{phonemizer_note}
```python
{render_snippet(USAGE_SNIPPETS[snippet_key(card)], repo_id=repo_id(card), slug=card.slug, sample_rate=card.sample_rate, frame_ms=card.frame_ms, gguf=gguf_name)}```
{streaming_section}{usage_extra_section}
### The layer underneath

{layer_line}

`model.driver_source` prints that driver, including a header comment documenting every argument it
accepts for this model, and is the authority on it. See [loom-py]({LOOM_PY_URL}) for the API and
[loom.cpp]({LOOM_CPP_URL}) for what the engine does between the two.
{limitations_section}
## Files

{gguf_files_section}{extra_files_section}"""
    return "\n".join(frontmatter) + body


def variant_gguf_name(card: ModelCard, qtype: str) -> str:
    return f"{card.slug}-{qtype.lower()}.gguf"


def gguf_names(card: ModelCard) -> List[Tuple[str, Optional[str]]]:
    """Every GGUF this card's repo carries, as `(file name, --quantize type or None)`; the first is
    the one the snippet loads."""
    if card.packages:
        return [(name, None) for _, name, _ in card.packages]
    if not card.variants:
        return [(f"{card.slug}.gguf", None)]
    return [(variant_gguf_name(card, qtype), None if qtype == "F32" else qtype)
            for qtype, _ in card.variants]


def do_export(card: ModelCard, checkpoint: Path, out_gguf: Path, quantize: Optional[str] = None) -> None:
    from loom_exporter.main_export import main_export

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    main_export(str(checkpoint), str(out_gguf), task=card.export_task, model=card.export_model,
                quantize=quantize)


def build_one(card: ModelCard, models_root: Path, output_dir: Path, readme_only: bool) -> None:
    model_dir = output_dir / card.slug
    files = gguf_names(card)
    gguf_name = files[0][0]

    if readme_only:
        missing = [name for name, _ in files if not (model_dir / name).exists()]
        if missing:
            print(f"  [skip] {card.slug}: --readme-only but {', '.join(missing)} not in {model_dir}")
            return
    else:
        checkpoint = resolve_checkpoint(card, models_root)
        if not checkpoint.exists():
            print(f"  [skip] {card.slug}: checkpoint not found at {checkpoint}")
            return
        sources = ([checkpoint / sub for sub, _, _ in card.packages] if card.packages
                   else [checkpoint] * len(files))
        for (name, quantize), source in zip(files, sources):
            print(f"  [export] {card.slug}  ({source} -> {model_dir / name}"
                  f"{', ' + quantize if quantize else ''})")
            do_export(card, source, model_dir / name, quantize)
        for dest, source in card.copied_files:
            src = Path(source) if Path(source).is_absolute() else models_root / source
            (model_dir / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, model_dir / dest)

    if card.frame_ms:
        for name, _ in files:
            check_frame_ms(card, model_dir / name)
    runtime = required_runtime([model_dir / name for name, _ in files])
    text_runtime = required_text_runtime([model_dir / name for name, _ in files])
    feature_runtime = required_feature_runtime([model_dir / name for name, _ in files])
    (model_dir / "README.md").write_text(render_readme(card, gguf_name, runtime, text_runtime,
                                                       feature_runtime, driver_streams(model_dir / gguf_name)))
    print(f"  [ok] {card.slug}: {model_dir}")


# The release that first carried each engine op, for the ops a runtime older than the current one
# cannot load. Only ops added after the zoo's earliest supported runtime belong here: an op every
# runtime knows gives a card nothing to say.
OP_FIRST_RUNTIME = {
    "STFT": "1.0.0rc18",   # ADR-080
    "ISTFT": "1.0.0rc18",  # ADR-080
    "ARGMAX": "1.0.0",     # P4.53: Zipformer's joint reduces its logits in the graph
}


# The release that first carried each TEXT RULE a file can declare, by the key that declares it. Unlike an
# op, an older runtime does not refuse the file: it ignores the key and prepares the text the old way, so
# the card says what changes rather than what fails.
TEXT_RULE_FIRST_RUNTIME = {
    # (key, the value that needs it or None for "present"): (release, what it is)
    ("tokenizer.ggml.pocket_tts.char_replace_from", None): ("1.0.0rc19", "the reference's `replace_characters`"),
    ("tokenizer.ggml.pocket_tts.decimal_period_rule", 2): ("1.0.0rc19", "its v4 decimal-period rule"),
}


def required_text_runtime(gguf_paths: List[Path]) -> Optional[Tuple[str, List[str]]]:
    """The oldest `loom-py-rt` that prepares text exactly as every one of `gguf_paths` declares, with
    the rules that need it -- or None when any supported runtime does."""
    from gguf import GGUFReader
    from packaging.version import Version

    needed = {}
    for path in gguf_paths:
        fields = GGUFReader(str(path)).fields
        for (key, value), (version, what) in TEXT_RULE_FIRST_RUNTIME.items():
            field = fields.get(key)
            if field is not None and (value is None or int(field.parts[field.data[0]][0]) == value):
                needed[what] = version
    if not needed:
        return None
    version = max(needed.values(), key=Version)
    return version, [what for what, v in needed.items() if v == version]


def _declares_gru_cell(fields) -> bool:
    """A topology the engine's recurrent sweep steps as a GRU: `h_prev` in, `h_new` alone out."""
    import json
    for key, field in fields.items():
        if key.startswith("model.graph_topology."):
            topology = json.loads(bytes(field.parts[field.data[0]]))
            inputs = {i.get("name") for i in topology.get("inputs", [])}
            if topology.get("outputs") == ["h_new"] and "h_prev" in inputs and "c_prev" not in inputs:
                return True
    return False


def _declares_style(style: str):
    def check(fields) -> bool:
        field = fields.get("loom.tts.phoneme_style")
        return field is not None and bytes(field.parts[field.data[0]]).decode() == style
    return check


def _sweeps_projected_lstms(fields) -> bool:
    """A driver whose BiLSTMs read their input projections (ADR-137): `loom.run_bi_recurrent_pair_and_retain`."""
    field = fields.get("model.driver_script")
    return field is not None and b"run_bi_recurrent_pair_and_retain" in bytes(field.parts[field.data[0]])


def _declares_voice_rows(fields) -> bool:
    """Voices the file carries and picks by row, with each one's language (`loom.tts.voice_languages`)."""
    return "loom.tts.voice_languages" in fields


def _declares_quiet_split(fields) -> bool:
    """A family-3 file whose long audio `transcribe` cuts at quiet points (`loom.asr.split_*`)."""
    return "loom.asr.split_max_samples" in fields


def _reads_top_k_rows(fields) -> bool:
    """A masked LM's driver (ADR-151): `loom.top_k_row`, beside the `[MASK]` whitespace rule and the second
    interface, which came with it."""
    field = fields.get("model.driver_script")
    return field is not None and b"loom.top_k_row" in bytes(field.parts[field.data[0]])


def _driver_samples_untempered(fields) -> bool:
    """A driver that asks `loom.sample_row` to truncate before the temperature (ADR-095)."""
    field = fields.get("model.driver_script")
    return field is not None and b"truncation = 'untempered'" in bytes(field.parts[field.data[0]])


# The release that first carried each engine or loom-py CAPABILITY a file can need that is not an op --
# composed of ops every runtime knows, so `OP_FIRST_RUNTIME` cannot see it. Read from the file like the
# ops: (detector, release, what the file uses, what an older runtime does with it).
FEATURE_FIRST_RUNTIME = [
    (_declares_gru_cell, "1.0.0rc20", "GRU cells in the engine's recurrent sweep",
     "an older engine refuses the cell (`a cell topology must declare both 'h_new' and 'c_new'`)"),
    (_declares_style("arpabet"), "1.0.0rc20", "the text door's `arpabet` phoneme style",
     "an older loom-py refuses text with `unknown phoneme style 'arpabet'` (`phonemes=` and `tokens=` "
     "still work)"),
    (_declares_quiet_split, "1.0.0rc20", "long audio cut at quiet points into pieces it decodes one at a time",
     "an older engine decodes the clip in one pass, which this file's cache holds only for short audio "
     "-- past it, the call stops with an error naming `loom.kv_cache_size`"),
    (_declares_style("kokoro"), "1.0.0", "the text door's `kokoro` phoneme style (Kokoro's own G2P conventions)",
     "an older loom-py refuses text with `unknown phoneme style 'kokoro'` (`phonemes=` and `tokens=` still "
     "work)"),
    (_sweeps_projected_lstms, "1.0.0", "BiLSTMs whose input half is one product before the sweep",
     "an older engine stops with `attempt to call a nil value (field 'run_bi_recurrent_pair_and_retain')`"),
    (_declares_voice_rows, "1.0.0", "choosing one of the file's voices by name (`voice=\"bf_isabella\"`), "
     "and the G2P language following it",
     "an older loom-py looks for a voice file of that name and fails; without `voice=` the file speaks its "
     "first voice"),
    # Not released yet (2026-12-04): the number is what the next release is expected to be called. Check it
    # against the release before building these cards.
    (_reads_top_k_rows, "1.1.0", "filling `[MASK]`s and text embeddings",
     "an older engine stops with `attempt to call field 'top_k_row' (a nil value)`, and an older loom-py has "
     "no `text2embeddings`"),
    (_driver_samples_untempered, "1.0.0rc20", "the sampler's untempered top-k/top-p and dropped crossing id",
     "an older engine ignores both options and samples with `transformers'` truncation instead -- it "
     "still speaks, from a slightly different distribution"),
]


def required_feature_runtime(gguf_paths: List[Path]) -> Optional[Tuple[str, List[Tuple[str, str]]]]:
    """The oldest `loom-py-rt` with every capability in `FEATURE_FIRST_RUNTIME` that `gguf_paths` use,
    and `(what, what an older runtime does)` for those that need it -- or None."""
    from gguf import GGUFReader
    from packaging.version import Version

    needed = {}
    for path in gguf_paths:
        fields = GGUFReader(str(path)).fields
        for detect, version, what, older in FEATURE_FIRST_RUNTIME:
            if detect(fields):
                needed[(what, older)] = version
    if not needed:
        return None
    version = max(needed.values(), key=Version)
    return version, [entry for entry, v in needed.items() if v == version]


def graph_ops(gguf_path: Path) -> set:
    """Every op named by any of the file's graph topologies."""
    import json
    from gguf import GGUFReader

    found = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("op"), str):
                found.add(node["op"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for key, field in GGUFReader(str(gguf_path)).fields.items():
        if key.startswith("model.graph_topology."):
            walk(json.loads(bytes(field.parts[field.data[0]])))
    return found


def required_runtime(gguf_paths: List[Path]) -> Optional[Tuple[str, List[str]]]:
    """The oldest `loom-py-rt` that loads every one of `gguf_paths`, with the ops that require it --
    or None when any supported runtime does. Read from the files rather than recorded on the
    catalogue entry, because which ops an export lowers to is the exporter's choice and changes
    under a card that does not."""
    from packaging.version import Version

    ops = set().union(*(graph_ops(path) for path in gguf_paths)) & OP_FIRST_RUNTIME.keys()
    if not ops:
        return None
    version = max((OP_FIRST_RUNTIME[op] for op in ops), key=Version)
    return version, sorted(op for op in ops if OP_FIRST_RUNTIME[op] == version)


def check_frame_ms(card: ModelCard, gguf_path: Path) -> None:
    """The card's `frame_ms` against the frame rate the file itself declares -- the one number in a
    frame classifier's card that is hand-recorded and also on disk."""
    from gguf import GGUFReader

    field = GGUFReader(str(gguf_path)).fields.get("loom.output.frame_rate")
    if field is None:
        raise ValueError(f"{card.slug}: frame_ms is set but {gguf_path.name} declares no frame rate.")
    declared = 1000.0 / float(field.parts[field.data[0]][0])
    if abs(declared - card.frame_ms) > 0.5:
        raise ValueError(f"{card.slug}: the card says {card.frame_ms} ms frames and the file declares "
                         f"{declared:.2f} ms.")


def running_venv() -> str:
    """Best-effort label for which of the two export venvs is running this interpreter -- just the
    trailing path component of sys.prefix, which is `piper` or `ovos` for the venvs this repo uses."""
    return Path(sys.prefix).name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slugs", nargs="*", help="Model slugs to build (see --list). Default: none.")
    parser.add_argument("--all", action="store_true", help="Build every catalog entry this venv can export")
    parser.add_argument("--list", action="store_true", help="Print the catalog and exit")
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT,
                         help=f"Where checkpoints live (default {DEFAULT_MODELS_ROOT})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                         help=f"Where to write <slug>/ dirs (default {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--readme-only", action="store_true",
                         help="Regenerate README.md only, for slugs whose GGUF already exists")
    parser.add_argument("--force-venv", action="store_true",
                         help="Build models tagged for the other venv anyway (will ImportError if it can't load)")
    args = parser.parse_args()

    if args.list:
        for card in CATALOG:
            print(f"{card.slug:28s} [{card.task_type:28s} venv={card.venv:5s}] {repo_id(card)}")
        return

    venv = running_venv()
    if args.all:
        selected = [c for c in CATALOG if args.force_venv or c.venv == venv]
        skipped = [c.slug for c in CATALOG if c not in selected]
        if skipped:
            print(f"[build_model_cards] this interpreter is '{venv}'; skipping (need a different venv): {skipped}")
    else:
        unknown = [s for s in args.slugs if s not in CATALOG_BY_SLUG]
        if unknown:
            parser.error(f"unknown slug(s): {unknown}; see --list")
        selected = [CATALOG_BY_SLUG[s] for s in args.slugs]
        if not selected:
            parser.error("give one or more slugs, or --all / --list")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for card in selected:
        if not args.force_venv and card.venv != venv and not args.readme_only:
            print(f"  [skip] {card.slug}: needs the '{card.venv}' venv, this interpreter is '{venv}'")
            continue
        reason = None if args.readme_only or card.export_requires is None else card.export_requires()
        if reason:
            print(f"  [skip] {card.slug}: {reason}")
            continue
        build_one(card, args.models_root, args.output_dir, args.readme_only)


if __name__ == "__main__":
    main()
