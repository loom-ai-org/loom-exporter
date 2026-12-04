# The driver components — what exists, what it checks, who uses it

This is the artifact P4.0.7 exists for (`EXPORT-PREPARATION.md` stage D.3, `BACKLOG.md` P4.0.7). A
driver — the Lua a GGUF embeds as `model.driver_script`, and the only orchestration a Loom model
carries — is assembled from **components**, one per contribution. The point of writing them down is
reuse: P4.1 (Whisper), P4.2 (GigaAM) and P4.3 (composition) are supposed to *reuse* these rather than
restate them, and that only works if a reader can trust a component without reading its implementation.
Two of the three are in: Whisper added exactly one field (`PrefillDecodeLoop.bound`) and no component,
and GigaAM added neither — it appears in the *used by* columns below without a line of driver code of
its own, because its transducer decode loop is Parakeet's, shared through
`transducer_export.BaseTransducerExportConfig`.

So the standing rule from `EXPORT-PREPARATION.md` §2 applies to every row below: **every field is either
checkable against the real model/topology, or explicitly documented as unchecked.** The tables say which
is which, and the counts come from the declarations themselves.

**Everything between the generated markers is produced by
`python -m loom_exporter.component_registry` and `lua_library.catalogue()`, from the registry, the
classes' own `__links__`/`__unchecked__` declarations, and the families' real component lists.**
`test_component_registry.py` regenerates and compares, so this file cannot quietly fall out of date.
Do not edit inside the markers; run the generator.

Related reading:

* [`EXPORT-PREPARATION.md`](EXPORT-PREPARATION.md) — why the driver is the load-bearing artifact here
  (§1.3: lean runtime, fat exporter) and the stage plan these components were built under.
* [`BACKLOG.md`](BACKLOG.md) P4.0.5–P4.0.7 — the spec protocol the links belong to, the builder, and
  this registry.
* `loom_exporter/driver_builder.py` — the `DriverComponent`/`DriverBuilder` contract itself.

---

## 1. How a driver is assembled

```
Decomposition : how the model becomes topologies
DriverBuilder : how those topologies become a driver     (selected BY the decomposition)
DriverComponent : one contribution to it
```

`DriverBuilder.build` runs the checks in the one order that makes each meaningful:

```
check links -> emit -> driver_ir.validate() -> check_subgraph_calls() -> DriverSymbol links
```

and, since D.1, looks each component up in the registry as it emits — so a component that ships in a
driver but appears in no catalogue fails the export rather than the review.

Five builders exist. The first three below share `driver_inputs` + `monolithic_call` and differ only in
the reduction at the end, which is the honest statement of how those families relate — a new family that
is one forward pass costs one epilogue.

| builder | shape | models |
|---|---|---|
| `PrefillArgmaxBuilder` | one traced graph, run once over the prompt, argmax the last row | qwen3, lfm2-monolithic, parakeet-tdt, parakeet-rnnt, any HF causal LM |
| `CtcGreedyBuilder` | the same forward pass, then per-frame argmax, collapse duplicates, drop the blank | conformer-ctc |
| `TokenLabelsBuilder` | the same forward pass, then one class per row, no collapse | any HF token classifier |
| `ModularChainBuilder` | prefix → [aux] → layer_0..N → suffix_0..M, then the same argmax | lfm2-modular |
| `MultiPhaseDriverBuilder` | a family's own component list (peeled), or one hand-written `.lua` adopted whole | kokoro, matcha, vits, styletts2, supertonic |

The last two are keyed by *orchestration* rather than by decomposition, and that is a finding rather
than a shortcut (P4.0.17, extended by P5): both are `Flattened` exports exactly like Qwen3, and what
differs is entirely what the host does with the one output. The family names its builder through
`synthesized_builder_key()`.

## 2. The components

<!-- generated: component catalogue -->

| component | class | emits | links | unchecked | used by |
|---|---|---|---|---|---|
| `driver_inputs` | `DriverInputs` | statements | 0 | 5 | audio8-tts-codec, chatterbox, cosyvoice3, dac, ecapa-tdnn-lid, encodec, f5-tts, funasr-paraformer, funasr-sensevoice, hf-causal-lm, hf-ctc-asr, hf-token-classifier, kyutai-stt, lfm2-modular, lfm2-monolithic, lfm2.5-audio, lfm2.5-audio-tts, marblenet-vad, moss-audio-tokenizer, plamo3, pocket-tts, pyannote-segmentation, qwen3, qwen3-tts-tokenizer-12hz, silero-vad, soprano, speecht5, titanet, voxcpm2, voxtral-tts, wakehubert, zipformer_streaming |
| `monolithic_call` | `MonolithicCall` | statements | 2 | 4 | audio8-tts-codec, dac, funasr-sensevoice, hf-causal-lm, hf-ctc-asr, hf-token-classifier, lfm2-monolithic, plamo3, qwen3 |
| `chunked_codec_call` | `ChunkedCodecCall` | statements | 2 | 6 | qwen3-tts-tokenizer-12hz |
| `padded_codec_call` | `PaddedCodecCall` | statements | 2 | 6 | moss-audio-tokenizer |
| `modular_chain` | `ModularChain` | statements | 0 | 1 | lfm2-modular |
| `prefill_decode_loop` | `PrefillDecodeLoop` | statements | 4 | 18 | canary, granite-speech, hf-causal-lm, lfm2-modular, lfm2-monolithic, moonshine, moonshine-streaming, oruk-loop, plamo3, qwen3, qwen3-asr, t5, whisper |
| `decode_loop_stream` | `DecodeLoopStream` | statements | 0 | 2 | *nobody* (see below) |
| `waveform_valid_length` | `WaveformValidLength` | statements | 0 | 5 | granite-speech, oruk-loop, qwen3-asr |
| `prompt_segments` | `PromptSegments` | statements | 2 | 5 | granite-speech, oruk-loop, qwen3-asr |
| `ctc_greedy_epilogue` | `CtcGreedyEpilogue` | statements | 1 | 6 | citrinet, conformer-ctc, funasr-sensevoice, hf-ctc-asr |
| `token_labels_epilogue` | `TokenLabelsEpilogue` | statements | 1 | 0 | funasr-paraformer, hf-token-classifier |
| `cif_boundary` | `CifBoundary` | statements | 1 | 6 | funasr-paraformer |
| `argmax_epilogue` | `ArgmaxEpilogue` | statements | 1 | 4 | hf-causal-lm, lfm2-modular, lfm2-monolithic, plamo3, qwen3 |
| `export_constants` | `ExportConstants` | prelude, statements | 0 | 2 | audio8-tts, audio8-tts-codec, auroratts, canary, chatterbox, citrinet, conformer-ctc, cosyvoice3, dac, dia, encodec, f5-tts, gigaam-rnnt, granite-speech, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, matcha, modernbert-masked-lm, moonshine, moonshine-streaming, moss-audio-tokenizer, moss-tts-local, musicgen, nemotron-asr, nemotron-unified-asr, omnivoice, oruk-loop, paradee, parakeet-rnnt, parakeet-tdt, pocket-tts, pyannote-segmentation, qwen3-asr, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, t5, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, whisper, zipformer, zipformer_streaming |
| `expr_function` | `ExprFunction` | prelude | 0 | 3 | oruk-loop, qwen3-asr |
| `raw_lua_driver` | `RawLuaDriver` | prelude, statements, postlude | 2 | 2 | *nobody* (see below) |
| `lua_fragment` | `LuaFragment` | prelude, statements | 4 | 4 | audio8-tts, audio8-tts-codec, auroratts, canary, chatterbox, citrinet, conformer-ctc, cosyvoice3, dac, dia, encodec, f5-tts, gigaam-rnnt, granite-speech, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, matcha, modernbert-masked-lm, moonshine, moonshine-streaming, moss-audio-tokenizer, moss-tts-local, musicgen, nemotron-asr, nemotron-unified-asr, omnivoice, oruk-loop, paradee, parakeet-rnnt, parakeet-tdt, pocket-tts, pyannote-segmentation, qwen3-asr, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, t5, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, whisper, zipformer, zipformer_streaming |
| `subgraph_call` | `SubgraphCallComponent` | statements | 2 | 9 | auroratts, canary, citrinet, conformer-ctc, cosyvoice3, encodec, f5-tts, funasr-paraformer, gigaam-rnnt, granite-speech, kokoro, matcha, moonshine, moonshine-streaming, nemotron-asr, nemotron-unified-asr, oruk-loop, parakeet-rnnt, parakeet-tdt, pyannote-segmentation, qwen3-asr, sanotts, sanotts-nano, silero-vad, styletts2, supertonic, t5, vaniq-edge, vits, vits-upstream, vocetta2, whisper, zipformer |
| `recurrent_call` | `RecurrentCall` | statements | 1 | 8 | encodec, silero-vad |
| `bi_recurrent_call` | `BiRecurrentCall` | statements | 3 | 6 | auroratts, pyannote-segmentation |
| `flow_matching_sampler` | `FlowMatchingSampler` | prelude, statements | 0 | 11 | cosyvoice3, f5-tts, matcha, supertonic |
| `driver_return` | `DriverReturn` | statements | 0 | 1 | audio8-tts, audio8-tts-codec, auroratts, chatterbox, cosyvoice3, dac, dia, ecapa-tdnn-lid, encodec, f5-tts, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, marblenet-vad, matcha, modernbert-masked-lm, moss-audio-tokenizer, moss-tts-local, musicgen, omnivoice, paradee, pocket-tts, pyannote-segmentation, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, tiny-voca, titanet, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, wakehubert, zipformer_streaming |
| `lua_library` | `LuaLibrary` | prelude | 1 | 0 | auroratts, f5-tts, funasr-paraformer, kale-tts, kokoro, matcha, moss-audio-tokenizer, omnivoice, paradee, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, styletts2, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2 |

### `driver_inputs` — `DriverInputs`

Binds every name the topologies below are called with: read from the caller's `inputs` table, or computed host-side (`cache_position` via loom.range, `attention_mask` via loom.causal_mask).

*Emits:* statements. *Used by:* audio8-tts-codec, chatterbox, cosyvoice3, dac, ecapa-tdnn-lid, encodec, f5-tts, funasr-paraformer, funasr-sensevoice, hf-causal-lm, hf-ctc-asr, hf-token-classifier, kyutai-stt, lfm2-modular, lfm2-monolithic, lfm2.5-audio, lfm2.5-audio-tts, marblenet-vad, moss-audio-tokenizer, plamo3, pocket-tts, pyannote-segmentation, qwen3, qwen3-tts-tokenizer-12hz, silero-vad, soprano, speecht5, titanet, voxcpm2, voxtral-tts, wakehubert, zipformer_streaming.

* nothing — every field is `__unchecked__`, with its reason

### `monolithic_call` — `MonolithicCall`

The single `run_subgraph` call a flattened export's driver makes, capturing the output's shape alongside its data so the epilogue knows the vocab size -- or, for a KV-cached topology, retaining the output engine-side and binding nothing, so the logits never become a Lua table at all.

*Emits:* statements. *Used by:* audio8-tts-codec, dac, funasr-sensevoice, hf-causal-lm, hf-ctc-asr, hf-token-classifier, lfm2-monolithic, plamo3, qwen3.

* `topology` — TopologyName
* `inputs` — TopologyInput(FieldRef(field='topology'), exact=True)

### `chunked_codec_call` — `ChunkedCodecCall`

The same `run_subgraph` a codec decoder makes, run over BOUNDED WINDOWS of the code sequence and stitched back into one waveform -- family 11's second call shape. Each chunk re-decodes `left_context` frames it has already emitted so its first kept frame has a populated receptive field, then drops `left_context * hop` samples from the front, so every output sample is produced exactly once by the call with the most history for it. Used by a codec whose reference decodes in chunks (Qwen3-TTS's 12 Hz tokenizer, whose `chunked_decode` this reproduces) -- which is also what keeps a decoder with ATTENTION over the frame axis from building a 4096x4096 score matrix per layer. Since that codec streams (loom.cpp ADR-102) its export is multi-phase and names this component in its own driver, so the column sees it.

*Emits:* statements. *Used by:* qwen3-tts-tokenizer-12hz.

* `topology` — TopologyName
* `inputs` — TopologyInput(FieldRef(field='topology'), exact=True)

### `padded_codec_call` — `PaddedCodecCall`

ONE `run_subgraph` over the whole code sequence, padded at the end to a whole number of blocks with the codec's absent id and trimmed back -- family 11's third call shape. For a codec whose graph BLOCKS its attention (MOSS-Audio-Tokenizer), so the blocks must tile the sequence and the graph cannot pad its own dynamic axis. Exact because the decoder is causal end to end; chosen over `chunked_codec_call` because that loop is exact only when a chunk's context covers the receptive field, and here 8 s of context is still 48% away.

*Emits:* statements. *Used by:* moss-audio-tokenizer.

* `topology` — TopologyName
* `inputs` — TopologyInput(FieldRef(field='topology'), exact=True)

### `modular_chain` — `ModularChain`

Threads one tensor through an independently-traced submodule chain: prefix -> [aux] -> layer_0..N -> suffix_0..M, each stage carrying its own resolved input map.

*Emits:* statements. *Used by:* lfm2-modular.

* `stages` — holds spec(s) with links of their own, checked in DriverBuilder.build, which registers every ChainStage with the export's own checker (DriverComponent.sub_specs) so a failure names the stage that failed rather than the chain it was in

### `prefill_decode_loop` — `PrefillDecodeLoop`

The `infer_with_past` generation loop: prefill, then decode one token at a time against the KV cache until max_new_tokens or eos_token. One loop rather than a prefill plus a decode loop, because a cached ATTENTION node makes the prefill its first iteration. **The `used by` column over-states this one for the causal LMs**, and it is the only entry where that is true: it is a field of every flattened causal-LM builder, but the exporter sets it only for a topology whose cross-step state is entirely the KV and conv-state caches (LFM2-monolithic's ShortConv history is the latter). Whisper is not in that caveat: its family declares this component outright, with `bound` supplying the encoder's output to every step, which is what makes the same loop a cross-attention decode loop (BACKLOG.md P4.1).

*Emits:* statements. *Used by:* canary, granite-speech, hf-causal-lm, lfm2-modular, lfm2-monolithic, moonshine, moonshine-streaming, oruk-loop, plamo3, qwen3, qwen3-asr, t5, whisper.

* `topology` — TopologyName
* `inputs` — TopologyInput(FieldRef(field='topology'), exact=True)
* `embed_topology` — WhenSet(TopologyName)
* `head_topology` — WhenSet(TopologyName)

### `decode_loop_stream` — `DecodeLoopStream`

`stream_open` / `stream_feed` / `stream_finish` over a `prefill_decode_loop`: the same loop cut at each drawn token, its cursor and stop flag kept in the host's StreamState (loom.cpp ADR-099). Added beside `infer_with_past`, which is unchanged.

*Emits:* statements. *Used by:* **no model** — see below.

* nothing — every field is `__unchecked__`, with its reason

> No model uses it today: used, but invisibly to `usage()`, which reads builder FIELDS: PrefillArgmaxBuilder emits it from `extra_entries` for its `decode` field, so every causal LM with a `prefill_decode_loop` that `stream_supported()` accepts carries it.

### `waveform_valid_length` — `WaveformValidLength`

Binds how many of a chunk-padded waveform's samples are real audio, and mirrors the frontend's own `torch.stft(center=True)` reflection over the head of the caller's zero padding -- so the mel frames that straddle the real end are the ones the checkpoint's extractor computed, not frames that ran into silence (BACKLOG.md P4.3e).

*Emits:* statements. *Used by:* granite-speech, oruk-loop, qwen3-asr.

* nothing — every field is `__unchecked__`, with its reason

### `prompt_segments` — `PromptSegments`

A prompt made of alternating text and non-text pieces -- family 3's audio embeddings substituted into an LM's input sequence -- fed to a KV-cached decoder as ONE CACHED CALL PER PIECE. That is identical to feeding it concatenated (attention is causal, so a call at n_past = k writes cells [k, k+n) and attends over [0, k+n)), which is what lets this exist without any backend-side tensor concatenation: an engine op that does not exist, and one OutputStore has no shape for. It stops one segment short and leaves the running n_past for `prefill_decode_loop.initial_n_past`, so the final text segment is the loop's own first iteration rather than a third spelling of the same call (BACKLOG.md P4.3).

*Emits:* statements. *Used by:* granite-speech, oruk-loop, qwen3-asr.

* `topology` — TopologyName
* `embed_topology` — WhenSet(TopologyName)

### `ctc_greedy_epilogue` — `CtcGreedyEpilogue`

Greedy CTC decode: per-frame argmax over the retained logits, then collapse consecutive duplicates and drop the blank. `argmax_epilogue`'s ASR counterpart -- the same single forward pass, but a reduction over EVERY row returning a sequence, rather than over one row returning a token.

*Emits:* statements. *Used by:* citrinet, conformer-ctc, funasr-sensevoice, hf-ctc-asr.

* `retained_module` — TopologyName

### `token_labels_epilogue` — `TokenLabelsEpilogue`

One class id per ROW of the retained output, in row order -- family 12's whole orchestration. `ctc_greedy_epilogue` without the collapse, and the absence is the point: here the alignment between row i and token i IS the answer, so consecutive duplicates are two tokens' labels rather than one repeated.

*Emits:* statements. *Used by:* funasr-paraformer, hf-token-classifier.

* `retained_module` — TopologyName

### `cif_boundary` — `CifBoundary`

Where a CIF predictor's tokens fire, decided HOST-SIDE between two graph phases: reads the predictor's alphas and the encoder's frame count out of the retained encoder phase, and binds the linear resampling matrix `cif_fire` computes from them. The one place in this catalogue where a host binding is not an optimisation -- the token count depends on the VALUES, the crossings are knife-edge, and the reference decides them at float64 rounded to float32, which a graph has no way to reproduce.

*Emits:* statements. *Used by:* funasr-paraformer.

* `encoder_module` — TopologyName

### `argmax_epilogue` — `ArgmaxEpilogue`

Returns the next token rather than the raw logits: argmax over the active row, read out of the producing module's retained output by name, or -- for a topology that marshalled its tensor -- over the returned table, guarded for an output that is not an array.

*Emits:* statements. *Used by:* hf-causal-lm, lfm2-modular, lfm2-monolithic, plamo3, qwen3.

* `retained_module` — WhenSet(TopologyName)

### `export_constants` — `ExportConstants`

Values only the checkpoint knows (a blank id, a duration set, a hidden width), bound as ordinary locals so every read of them is checked by driver_ir.validate -- rather than interpolated into hand-written Lua through a marker, where a misspelled read is a silent nil (BACKLOG.md P4.0.18). Top-level locals instead when a stream's functions read them.

*Emits:* prelude, statements. *Used by:* audio8-tts, audio8-tts-codec, auroratts, canary, chatterbox, citrinet, conformer-ctc, cosyvoice3, dac, dia, encodec, f5-tts, gigaam-rnnt, granite-speech, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, matcha, modernbert-masked-lm, moonshine, moonshine-streaming, moss-audio-tokenizer, moss-tts-local, musicgen, nemotron-asr, nemotron-unified-asr, omnivoice, oruk-loop, paradee, parakeet-rnnt, parakeet-tdt, pocket-tts, pyannote-segmentation, qwen3-asr, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, t5, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, whisper, zipformer, zipformer_streaming.

* nothing — every field is `__unchecked__`, with its reason

### `expr_function` — `ExprFunction`

A top-level `local function` returning one IR expression, for a stream's top-level fragment that needs a number `infer` computes inline (Qwen3-ASR's audio row count, ADR-121): the same node rendered twice rather than its arithmetic restated in the fragment.

*Emits:* prelude. *Used by:* oruk-loop, qwen3-asr.

* nothing — every field is `__unchecked__`, with its reason

### `raw_lua_driver` — `RawLuaDriver`

A hand-written `.lua` adopted whole -- prelude, one verbatim body block, postlude -- with its own `loom.run_subgraph` call sites parsed out and declared. The step every TTS family moved onto the builder through; no family is on it today.

*Emits:* prelude, statements, postlude. *Used by:* **no model** — see below.

* `external` — ConfigDerived(needs=['topologies'])
  <br>*says:* {label} declares topolog(ies) {detail} as coming from outside this export, but this export produces them.
* `_external_is_called` — ConfigDerived(needs=[])
  <br>*says:* {label} declares topolog(ies) {detail} as external, but its driver never calls them.
* `source` — holds spec(s) with links of their own, checked in DriverBuilder.build, via sub_specs() -- every loom.run_subgraph call site in this text with a literal topology name is parsed out and declared as a RunSubgraphCall, which is what gives the five hand-written drivers their first cross-check against the topologies they are actually shipped with

> No model uses it today: the adoption step's component (C.3). All five TTS families passed through it and all five are now peeled, so it ships with no user by design -- it is what the *next* hand-written driver is adopted by, in a commit whose gate is byte-identity. Deleting it would mean the next family's first step has to be written again. P4.0.18 removed its last CONSTRUCTION site along with the `driver_components() -> None` default that selected it: an unused component is fine, a live branch selecting an unused component is a route a new family could be taken down by accident.

### `lua_fragment` — `LuaFragment`

One hand-written block of a peeled driver, kept as its own `.lua` file, declaring what it reads and defines (and, since D.2, which topologies its computed call sites drive).

*Emits:* prelude, statements. *Used by:* audio8-tts, audio8-tts-codec, auroratts, canary, chatterbox, citrinet, conformer-ctc, cosyvoice3, dac, dia, encodec, f5-tts, gigaam-rnnt, granite-speech, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, matcha, modernbert-masked-lm, moonshine, moonshine-streaming, moss-audio-tokenizer, moss-tts-local, musicgen, nemotron-asr, nemotron-unified-asr, omnivoice, oruk-loop, paradee, parakeet-rnnt, parakeet-tdt, pocket-tts, pyannote-segmentation, qwen3-asr, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, t5, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, whisper, zipformer, zipformer_streaming.

* `drives` — ConfigDerived(needs=[])
  <br>*says:* {label} has computed call site(s) {detail} that no `drives` declaration covers, so the topologies they run are checked by nothing.
* `drives` — ConfigDerived(needs=[])
  <br>*says:* {label} declares call site(s) {detail} that its text does not contain.
* `defines` — ConfigDerived(needs=[])
  <br>*says:* {label} declares that it defines {detail}, but its text never mentions those names.
* `reads` — ConfigDerived(needs=[])
  <br>*says:* {label} declares that it reads {detail}, but its text never mentions those names.

### `subgraph_call` — `SubgraphCallComponent`

One `loom.run_subgraph` as IR rather than text, so `check_subgraph_calls` covers its output arity too -- what a peel buys structurally.

*Emits:* statements. *Used by:* auroratts, canary, citrinet, conformer-ctc, cosyvoice3, encodec, f5-tts, funasr-paraformer, gigaam-rnnt, granite-speech, kokoro, matcha, moonshine, moonshine-streaming, nemotron-asr, nemotron-unified-asr, oruk-loop, parakeet-rnnt, parakeet-tdt, pyannote-segmentation, qwen3-asr, sanotts, sanotts-nano, silero-vad, styletts2, supertonic, t5, vaniq-edge, vits, vits-upstream, vocetta2, whisper, zipformer.

* `topology` — TopologyName
* `inputs` — TopologyInput(FieldRef(field='topology'), exact=True)

### `recurrent_call` — `RecurrentCall`

One `loom.run_recurrent`: a whole sequence through one LSTM cell topology, with the timestep loop and the h/c carry on the C++ side. A stack is one per layer, chained.

*Emits:* statements. *Used by:* encodec, silero-vad.

* `topology` — TopologyName

### `bi_recurrent_call` — `BiRecurrentCall`

One bidirectional recurrent layer, both directions swept in C++ and retained as one `[h_fwd | h_bwd]` row per timestep: `loom.run_bi_recurrent_and_retain`, or with `input_topology` the layer's input projection and `loom.run_bi_recurrent_pair_and_retain` (ADR-144). A stack is one per layer.

*Emits:* statements. *Used by:* auroratts, pyannote-segmentation.

* `forward_topology` — TopologyName
* `backward_topology` — TopologyName
* `input_topology` — WhenSet(TopologyName)

### `flow_matching_sampler` — `FlowMatchingSampler`

A `FlowMatchingSpec`'s generated Euler-CFM sampler function, plus the line that calls it.

*Emits:* prelude, statements. *Used by:* cosyvoice3, f5-tts, matcha, supertonic.

* `spec` — holds spec(s) with links of their own, checked in DriverBuilder.build, via sub_specs() -- the spec's own TopologyName/TopologyOutputArity/TopologyInput links run against the export's real topologies

### `driver_return` — `DriverReturn`

What the entry function hands back to the host.

*Emits:* statements. *Used by:* audio8-tts, audio8-tts-codec, auroratts, chatterbox, cosyvoice3, dac, dia, ecapa-tdnn-lid, encodec, f5-tts, kale-tts, kokoro, kyutai-stt, lfm2.5-audio, lfm2.5-audio-tts, marblenet-vad, matcha, modernbert-masked-lm, moss-audio-tokenizer, moss-tts-local, musicgen, omnivoice, paradee, pocket-tts, pyannote-segmentation, qwen3-tts, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, silero-vad, snac, soprano, speecht5, styletts2, supertonic, tiny-voca, titanet, vaniq-edge, vits, vits-upstream, vocetta2, voxcpm2, voxtral-tts, wakehubert, zipformer_streaming.

* nothing — every field is `__unchecked__`, with its reason

### `lua_library` — `LuaLibrary`

Emits the `loom_lua` functions a driver declares, and only those -- the transitive closure of `uses`, in definition order.

*Emits:* prelude. *Used by:* auroratts, f5-tts, funasr-paraformer, kale-tts, kokoro, matcha, moss-audio-tokenizer, omnivoice, paradee, qwen3-tts-tokenizer-12hz, sanotts, sanotts-nano, styletts2, tiny-voca, vaniq-edge, vits, vits-upstream, vocetta2.

* `uses` — ConfigDerived(needs=[])
  <br>*says:* {label} declares loom_lua function(s) {detail}, which do not exist.

<!-- /generated -->

## 3. `loom_lua` — the driver-side standard library

A component emits statements; the hand-written Lua a family still needs lives in `lua/`, one atomic
function per file, and a driver carries only the transitive closure of what it declares. The `drives`
column is D.2: three of these functions call `loom.run_subgraph` with a name they compute from a
namespace their caller passes, and that column is the shape a caller's `HelperCall` expands against.
`<ns>` is the namespace the caller supplies.

<!-- generated: loom_lua catalogue -->

| function | requires | drives | called by |
|---|---|---|---|
| `array_sum` | — | — | kokoro, matcha, vits, styletts2 |
| `array_slice` | — | — | kokoro, styletts2 |
| `array_affine` | — | — | matcha, vits |
| `sigmoid` | — | — | *`predict_durations`* only |
| `round_half_to_even` | — | — | *`predict_durations`, `to_f32`* only |
| `durations_from_logw` | — | — | matcha, vits |
| `pad_last_to_multiple` | — | — | matcha |
| `repeat_by_duration_tfast` | — | — | matcha |
| `predict_durations` | `sigmoid`, `round_half_to_even` | — | kokoro, styletts2 |
| `run_bi_lstm` | — | `<ns>_fwd`, `<ns>_bwd` ← `layer_input`, `h_prev`, `c_prev`; `<ns>_input` ← `sequence` | kokoro, styletts2 |
| `run_resblk_stack` | — | `<ns>_block0`, `<ns>_block1`, `<ns>_block2` ← `x`, `style` | kokoro, styletts2 |
| `run_proj1x1` | — | `<ns>` ← `x` | kokoro, styletts2 |
| `to_f32` | `round_half_to_even` | — | *`aten_randn`, `cif_fire`* only |
| `cif_fire` | `to_f32` | — | **nothing** ⚠ |
| `aten_randn` | `to_f32` | — | **nothing** ⚠ |
| `compute_wsum` | — | — | kokoro, styletts2 |
| `karras_schedule` | — | — | styletts2 |
| `adpm2_step` | — | — | *`adpm2_sample`* only |
| `adpm2_sample` | `adpm2_step` | — | styletts2 |

<!-- /generated -->

## 4. What a failure looks like

Taken from real failing exports rather than from the source — each of these was produced by breaking
one declaration and running the export it belongs to (the negative gate `EXPORT-PREPARATION.md` §6
requires, recorded here so the next reader does not have to re-run them). This is the half of the
catalogue that says the declarations above are load-bearing rather than decorative.

**A component with no registry entry** (D.1 probe: `lua_fragment`'s entry removed, Kokoro export):

```
KeyError: loom_exporter.driver_components.LuaFragment is a driver component but is not in
the component registry, so it would appear in a shipped driver and in no catalogue. Add a
ComponentEntry to component_registry._entries(). Registered: ['argmax_epilogue', 'driver_inputs',
'driver_return', 'flow_matching_sampler', 'lua_library', 'modular_chain', 'monolithic_call',
'raw_lua_driver', 'subgraph_call'].
```

**An entry that claims the wrong emission** (D.1 probe: `subgraph_call`'s `emits` narrowed to
`prelude`, Kokoro export):

```
ValueError: component 'subgraph_call' (SubgraphCallComponent) emitted ['statements'], which its
registry entry does not declare (declares ['prelude']). The catalogue's 'emits' column is generated
from that declaration, so an out-of-date one publishes a false account of what the component
contributes to a driver.
```

**A call site nobody declared** (D.2 probe: one `HelperCall` renamed, Kokoro export):

```
LinkError: LuaFragment('04_f0n.lua') has computed call site(s) ['line 3: "f0n_shared_lstm"'] that no
`drives` declaration covers, so the topologies they run are checked by nothing. Declare them with a
HelperCall (a loom_lua helper that drives topologies) or a ComputedCall (a loom.run_subgraph whose
name this fragment computes).
```

**A declared namespace that was never exported** (D.2 probe, Kokoro export) — the ordinary
`TopologyName` message, which is the point: after D.2 a computed call site fails exactly the way a
mistyped literal does.

```
LinkError: 04_f0n.lua via run_bi_lstm:3 loom.run_subgraph('f0n_shared_lstmm_h_fwd') names topology
'f0n_shared_lstmm_h_fwd', which is not among the exported topologies ['albert_bert_encoder',
'decoder_vocoder', 'duration_adaln_0', ... 'top_lstm_h_fwd'].
```

**A library declaration that disagrees with the topology** (D.2 probe: `run_bi_lstm`'s declared inputs
changed to `c_state`, Kokoro export):

```
LinkError: 02_duration_encoder.lua via run_bi_lstm:12 loom.run_subgraph('duration_lstm_0_h_fwd') does
not match topology 'duration_lstm_0_h_fwd': supplies input(s) it does not declare: ['c_state']; leaves
declared input(s) unsupplied: ['c_prev']; topology declares ['layer_input', 'h_prev', 'c_prev'], spec
supplies ['layer_input', 'h_prev', 'c_state'].
```

## 5. How much of each driver is checked

Printed by every export, and reporting what is left over rather than only what is covered:

| family | as IR | parsed literal | computed sites declared → topologies | uncovered |
|---|---|---|---|---|
| kokoro | 2 | 2 | 9 → 35 | none — every exported topology is named by a call site |
| styletts2 | 2 | 4 | 9 → 35 | none |
| matcha | 3 | 0 | 0 | none |
| vits | 3 | 0 | 0 | none |
| supertonic | 3 | 0 | 0 | none |

"Every exported topology is named by a call site" is *reported*, not enforced: a family may
legitimately export something the host calls directly rather than the driver — P4.1's Whisper encoder
is the obvious candidate — and turning today's coincidence into a rule would prejudge that.
