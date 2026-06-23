# Chapter 9 · Runtime, Events, Observers

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

The first eight chapters built one step: case → model → state → lowered operator → stepper. This chapter puts that step in a loop and runs it, and **watches** it run. Two things are central. First, the runtime is a pure fold — the state threaded through, each step eating the last and producing the next, nothing more; precisely because it is pure, Chapters 7 and 8's "unchanged under a change of layout" guarantees hold all the way up to this loop. Second, production, profiling, and memory measurement are not three loops but **one** loop with different observers attached, and the observers only read events and never flow back. This chapter proves each of these as a theorem.

## 9.1 The main loop

A run is a loop. From an initial state, do the step (Chapter 8) `num_steps` times; along the way, emit events. This is `run_steps`: first emit `run_started`, then for each step run `run_one_step` (emit `step_started`, do the step, emit `step_finished`), and finally emit `run_finished`. It returns the final state, each step's result, and the complete event stream.

This loop is, structurally, a fold: the state is threaded all the way down, each step eating the previous and producing the next (`state = step_result.state`, a pure rebinding, Chapter 8). Nothing more.

> **Definition 9.1 (Run).** $\texttt{run\_steps}(\text{plan},y_0,N,\Phi_{\mathrm{d}t},\text{observers})$ is a catamorphism (fold) over $[0,N)$: the carrier is the state, the algebra is the step $\Phi_{\mathrm{d}t}$.

Land "fold" in code: `run_steps` first emits `run_started`, then loops $N$ times over `run_one_step` (each time emitting `step_started`, doing the step, emitting `step_finished`), finally emits `run_finished`, and returns the final state, each step's result, and the complete event stream. The state is the carrier threaded all the way down, $\Phi_{\mathrm{d}t}$ the algebra that eats it and produces the next. One discipline is worth naming: if an observer errors, it is **fail-fast** — the exception propagates straight to the caller, and the runtime does not quietly hide a half-observed run. Events are dispatched in the same order `run_one_step`/`run_steps` return them, not reordered. Pure carrier + deterministic order + no hidden errors — together these make this loop trustworthy and reproducible.

> **Theorem 9.1 (Claim 9.2: one path).** The fold's carrier recursion is parametric in the observers — whatever observer is attached, the carrier recursion is exactly the same. Production, profiling, and memory differ only in their observers, not in the carrier recursion. Error: exact (structural). Guarded by `test_runtime_execution`.

Production, profiling, and memory measurement are not three different loops; they are the same `run_steps` with different observers attached. A profiling run is `run_steps` plus a timing observer, a memory run plus a memory observer, a production run plus an output observer — the same code, different onlookers.

The cash value of this "one path" was planted in Chapter 1: the performance you measure in profiling is the real performance in production, because they run the **same** `run_steps`, not a "simplified loop specially made for profiling." Memory measurement likewise — it measures the memory of a real run, because it is on the real run's path, only with a memory observer added. If production and profiling ran two pieces of code, the numbers you measured would be those of "the other piece of code," unrelated to production. So "the same code, different onlookers" is not a convenience but a **trust**: what is measured is what is run.

> **Remark (Claim 9.3: the entry resolves the target run path).** That thin workflow entry (`RunRequest.from_paths`, `run_case`) configures this same runtime from case files, and attaches observers and writers. It resolves the target run path into the same set of products — case, mesh, state, runtime — producing genejax-style output. The contract layer is guarded by `test_run_workflow`; its numerical audit is anchored to Chapter 10's GENEX fixture milestones, with the live-GeneJAX comparison only a migration-period regression.

This workflow entry is worth a word more, for it is the **final assembly point** of the book's whole spine. `RunRequest.from_paths` starts from a set of case-file paths, and `run_case` configures it all the way through: parse the case, generate/load the mesh, allocate the state, resolve the layout, lower the operators, build the stepper, attach the observers and writers, then run that `run_steps` loop. In other words, the parts the first eight chapters built section by section are here assembled, in the order case → mesh → state → runtime, into one complete run producing genejax-style output. It is thin, but it is the interface that turns "the spine in the documentation" into "a run that actually runs"; `test_run_workflow` guards its contract.

## 9.2 The event stream

As the loop runs, it emits a string of events: `run_started`, then a pair `step_started`, `step_finished` per step, finally `run_finished`. An ordered list — a deterministic record of "what happened." Each event is small and JSON-friendly: a name, a step number, a payload (`RuntimeEvent`), serialized straight into `events.json`.

> **Definition 9.2 (Event stream).** The events form the free monoid $\mathrm{Event}^\ast$ on the alphabet; a run emits the word
> $$\texttt{run\_started}\cdot(\texttt{step\_started}\cdot\texttt{step\_finished})^{N}\cdot\texttt{run\_finished}.$$
> `ObserverSet.emit` broadcasts each letter, in order, to all observers.

> **Remark.** The free monoid is the initial object among monoids on this alphabet: it imposes no interpretation, only order and concatenation. This is exactly right for an event record — the run only produces a word, and all interpretation is deferred to the observers (§9.3), the homomorphisms out of it. The run does not pre-digest; it only emits.

Why ceremoniously call the event stream a "free monoid" rather than just "a list"? Because "free" captures precisely the property we want: the runtime does **not interpret** what it emits. What it produces is only a string of ordered, concatenable letters — `run_started`, pairs of `step_started`/`step_finished`, `run_finished` — and what the string means (how many steps counted? how much memory used? which file to write?) is all deferred to the observers. This brings a very concrete benefit: events are small and JSON-friendly (a name, a step number, a payload), and the whole string serializes straight into `events.json`, becoming a deterministic record of "what happened." The same run, the same inputs, emits the same word — and this reproducibility is the foundation of all later diagnostics and audit.

## 9.3 Observers are read-only

An observer **consumes** this string of events; it never **drives** it. An observer has two methods: `emit(event)` (the next event has come) and `close()` (it is done), reading as each event passes. It **folds** the event stream into a summary: `EventCounter` folds to counts, `EventRecorder` folds to the whole string of events itself. Either way, summarizing two stretches of events back to back equals combining the two stretches' summaries — the property of a homomorphism.

> **Definition 9.3 (Observer).** An observer is a monoid homomorphism $\Phi:\mathrm{Event}^\ast\to M$, $\Phi(e_1 e_2)=\Phi(e_1)\star\Phi(e_2)$, $\Phi(\varepsilon)=$ the unit. `EventCounter` takes $M=(\mathbb{N}^{\text{names}},+)\times(\text{last-wins monoid})$, `EventRecorder` takes $M=\mathrm{Event}^\ast$ (the identity homomorphism).

In the code, an observer's contract is just two methods: `emit(event)` takes the next event, `close()` releases its own resources. The runtime manages them with an ordered collection `ObserverSet` (it normalizes observer tuples and provides `emit`, `emit_many`, `close`). Two minimal in-memory observers serve tests and lightweight callers: `EventRecorder` stores the whole string of events (the identity homomorphism above), `EventCounter` stores only counts, the total, the latest step number, the latest event time — its `summary()` gives the compact `EventSummary` used by runtime report building. The planned observers are four: output, profile, memory, validation. They may eventually write files and reports at the application edge, but may **never** implement physics operators, compile a backend, or drive the runtime loop — observers only watch, never touch the wheel.

> **Theorem 9.2 (Claim 9.1: observers do not flow back).** An observer is a homomorphism **out of** $\mathrm{Event}^\ast$; there is no map from $M$ back to the run carrier (the state). So an observer cannot influence the computation. Error: exact (structural). Guarded by `test_runtime_observers_contract`.

> **Remark (the side-effect boundary).** The carrier recursion (the state, §8, §9.1) is pure; $\Phi$ may have side effects (write files, accumulate counts, record timestamps), but it sits at the terminus — downstream of the fold, never flowing back. This is exactly the boundary the book has meant since the discussion of purity: the computation pure, side effects confined to the observer homomorphism. And since $\Phi$ never flows back, changing the observer changes only "the homomorphism acting on the same word," not the word, not the carrier, so production/profiling/memory agree bit for bit (restating Claim 9.2); the report `RuntimeReport` is one such $\Phi$.

Chapter 9 closes here. The runtime is a pure loop, emitting a deterministic string of events, watched by read-only observers; the reports and outputs are all products of observers. With this, the whole pipeline stands firm: case → model → state → lowered operator → stepper → loop → events → observers. What remains is to make clear why we believe all this is correct — Chapter 10, validation with GENEX as the production audit oracle.
