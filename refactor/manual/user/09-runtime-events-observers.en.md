# Chapter 9 · Runtime, Events, Observers

> Mirror: [Theory §9](../theory/09-runtime-events-observers.en.md)

## 9.1 The Run Loop

A run is a loop. From an initial state, apply the step (Chapter 8) `num_steps` times; and along the way, emit events. This is `run_steps`: emit `run_started`, then for each step go through `run_one_step` (emit `step_started`, take the step, emit `step_finished`), and finally emit `run_finished`. It returns the final state, the per-step results, and the full event stream (`RuntimeRunResult`).

The loop is a **fold**: the state is threaded all the way through, each step consuming the previous state and producing the next (`state = step_result.state`, a pure rebinding, Chapter 8). Nothing more — a fold over the step index, whose operation is the step.

**One path** (Claim 9.2). Production, profiling, and memory measurement are **not** three different loops. They are the same loop, `run_steps`, with different observers attached. The loop itself never branches on a "mode." A profiling run is `run_steps` plus a timing observer; a memory run is `run_steps` plus a memory observer; a production run is `run_steps` plus an output observer. The same code, different onlookers.

**One entry** (Claim 9.3). The thin workflow entry (`RunRequest.from_paths`, `run_case`) configures this one runtime from the case files and attaches the observers and writers. Its defaults match the target run path, and it resolves that run path into the same products — case, mesh, state, runtime — producing genejax-style outputs (checkpoints, em_fields, events, report). So there is one entry, one path, and consistent products; `test_run_workflow` guards it (the numerical audit being the GENEX fixture milestone of Chapter 10, with live GeneJAX comparisons as migration-regression checks).

This is the runtime contract of Chapter 1: one runtime pipeline, with the modes as observers.

## 9.2 The Event Stream

As the loop runs, it emits a stream of events: `run_started`, then a pair `step_started`, `step_finished` per step, and finally `run_finished`. An ordered list — a deterministic record of what happened.

Each event is small and JSON-friendly: a name, a step number, a payload (`RuntimeEvent`). `runtime_event(name, step, **payload)`. They serialize straight into `events.json`.

The stream is a **free monoid**: events concatenate, the concatenation is associative, and the empty stream is the unit. `ObserverSet.emit` sends one event to all observers; across the run, concatenation builds up an entire "word." No event depends on an event that comes after it — the stream is only ever appended to.

Why does a free monoid matter? It is the most structureless structure — you can only concatenate, nothing else. That is exactly right for a record of events: the run only produces a word, and the consumers (§9.3) interpret it. The run does not pre-digest; it only emits.

## 9.3 Observers Only Read

Observers **consume** the stream; they never **drive** it. An observer has two methods: `emit(event)` — here is the next event; and `close()` — we are done. It reads each event as it passes.

An observer **folds** the event stream into a summary. `EventCounter` folds it into counts (how many of each event); `EventRecorder` folds it into… the whole stream again (it simply keeps everything). Either way: to summarize two stretches of events back to back is to combine their summaries. That is the homomorphism property — **an observer is a monoid homomorphism out of the event monoid.**

**Read-only, no feedback** (Claim 9.1). Everything flows one way: the loop emits, the observers consume. Nothing an observer does flows back into the loop's control. This is the side-effect boundary pointed to long ago (that discussion of purity): the loop and the step are pure (rebinding the state, Chapter 8); the observers are where side effects may live — writing a file, bumping a counter, recording a timestamp — but only as terminal consumers, downstream of everything, influencing nothing upstream.

This also restates why one path serves all modes (Claim 9.2): since observers cannot change the computation, swapping them changes only what is watched and written, never what is computed. Production attaches an output writer; profiling attaches timers; memory attaches probes — and the physics is bit-for-bit identical across the three.

Chapter 9 closes here. The runtime is one pure loop, emitting a deterministic event stream, watched by read-only observers. The reports (`RuntimeReport`) and the outputs (checkpoints, em_fields) are observer products. With this, the whole pipeline stands: case → model → state → lowered operator → stepper → loop → events → observers. What remains is to say on what ground we believe it all correct — Chapter 10, validation against the GENEX production-audit oracle.
