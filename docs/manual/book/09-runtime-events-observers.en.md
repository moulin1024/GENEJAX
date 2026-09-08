# Chapter 9 · Runtime, Events, Observers

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 9.1 The Run Loop

A run is a loop. From an initial state, apply the step (Chapter 8) `num_steps` times; and along the way, emit events. This is `run_steps`: emit `run_started`, then for each step go through `run_one_step` (emit `step_started`, take the step, emit `step_finished`), and finally emit `run_finished`. It returns the final state, the per-step results, and the full event stream. Structurally, the loop is a fold: the state is threaded all the way through, each step consuming the previous state and producing the next (`state = step_result.state`, a pure rebinding, Chapter 8). Nothing more.

> **Definition 9.1 (The run).** $\texttt{run\_steps}(\text{plan},y_0,N,\Phi_{\mathrm{d}t},\text{observers})$ is a catamorphism (a fold) over $[0,N)$: the carrier is the state, the algebra the step $\Phi_{\mathrm{d}t}$.

> **Theorem 9.1 (Claim 9.2: one path).** The carrier recursion of the fold is parametric in the observers — identical whatever observers are attached. Production, profiling, and memory differ only in the observer, not in the carrier recursion. Error: exact (structural). Guarded by `test_runtime_hardening`.

Production, profiling, and memory are not three different loops; they are the same `run_steps` with different observers attached. A profiling run is `run_steps` plus a timing observer, a memory run plus a memory observer, a production run plus an output observer — the same code, different onlookers.

> **Remark (Claim 9.3: the entry resolves the target run path).** The thin workflow entry (`RunRequest.from_paths`, `run_case`) configures this one runtime from the case files and attaches the observers and writers. It resolves the target run path into the same products — case, mesh, state, runtime — producing genejax-style outputs. The contract level is guarded by `test_run_workflow`; the numerical audit is the GENEX fixture milestone of Chapter 10, with live GeneJAX comparisons as migration-regression checks.

## 9.2 The Event Stream

As the loop runs, it emits a stream of events: `run_started`, then a pair `step_started`, `step_finished` per step, then `run_finished` — an ordered list, a deterministic record of what happened. Each event is small and JSON-friendly: a name, a step number, a payload (`RuntimeEvent`), serialized straight into `events.json`.

> **Definition 9.2 (Event stream).** The events form the free monoid $\mathrm{Event}^\ast$ on the event alphabet; a run emits the word
> $$\texttt{run\_started}\cdot(\texttt{step\_started}\cdot\texttt{step\_finished})^{N}\cdot\texttt{run\_finished}.$$
> `ObserverSet.emit` broadcasts each letter, in order, to all observers.

> **Remark.** The free monoid is the initial object among monoids on this alphabet: it imposes no interpretation, only order and concatenation. This is exactly right for a record of events — the run only produces a word, and all interpretation is deferred to the observers (§9.3), the homomorphisms out of it. The run does not pre-digest; it only emits.

## 9.3 Observers Only Read

Observers **consume** the stream; they never **drive** it. An observer has two methods — `emit(event)` (here is the next event) and `close()` (we are done) — and reads each event as it passes. It **folds** the stream into a summary: `EventCounter` into counts, `EventRecorder` into the whole stream again. Either way, to summarize two stretches back to back is to combine their summaries — the homomorphism property.

> **Definition 9.3 (Observer).** An observer is a monoid homomorphism $\Phi:\mathrm{Event}^\ast\to M$, with $\Phi(e_1 e_2)=\Phi(e_1)\star\Phi(e_2)$ and $\Phi(\varepsilon)=$ the identity. `EventCounter` takes $M=(\mathbb{N}^{\text{names}},+)\times(\text{the right-dominant monoid})$; `EventRecorder` takes $M=\mathrm{Event}^\ast$ (the identity homomorphism).

> **Theorem 9.2 (Claim 9.1: observers do not feed back).** Observers are homomorphisms **out of** $\mathrm{Event}^\ast$; there is no map from $M$ back into the carrier (the state) of the run. Hence observers cannot influence the computation. Error: exact (structural). Guarded by `test_runtime_observers_contract`.

> **Remark (the side-effect boundary).** The carrier recursion (the state, §8 and §9.1) is pure; $\Phi$ may carry side effects (writing a file, bumping a counter, recording a timestamp), but is terminal — downstream of the fold, never feeding back. This is the boundary the book has pointed to since the discussion of purity: the computation pure, the effects confined to the observer homomorphisms. And since $\Phi$ never feeds back, changing the observers changes only the homomorphism applied to the same word — neither the word nor the carrier — so production, profiling, and memory compute bit-for-bit identically (restating Claim 9.2); the report `RuntimeReport` is one such $\Phi$.

Chapter 9 closes here. The runtime is one pure loop, emitting a deterministic event stream, watched by read-only observers; the reports and the outputs are observer products. With this, the whole pipeline stands: case → model → state → lowered operator → stepper → loop → events → observers. What remains is to say on what ground we believe it all correct — Chapter 10, validation against the GENEX production-audit oracle.
