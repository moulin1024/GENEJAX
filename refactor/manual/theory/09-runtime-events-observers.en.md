# Chapter 9 · Runtime, Events, Observers: Catamorphism and Monoid Homomorphism

> Mirror: [User §9](../user/09-runtime-events-observers.en.md)

## 9.1 The Run Loop

A run is a catamorphism (a fold) over the step index: the carrier is the state, and the algebra is the step $\Phi_{\mathrm{d}t}$ (Chapter 8). The state is rebound all the way through (the purity of Chapter 8).

> **Definition 9.1 (The run).** $\texttt{run\_steps}(\text{plan},y_0,N,\Phi_{\mathrm{d}t},\text{observers})$ is the fold over $[0,N)$ with $\Phi_{\mathrm{d}t}$ as algebra and the state as carrier, returning $(y_N,\ \text{the step results},\ \text{the event word})$. Each step emits `step_started`/`step_finished`; the ends emit `run_started`/`run_finished`.

> **Theorem 9.1 (Claim 9.2: one path).** The carrier recursion of the fold is parametric in the observers — it is identical whatever observers are attached. Production, profiling, and memory differ only in the observer, not in the carrier recursion. Error: exact (structural). Guarded by `test_runtime_execution`.

> **Remark (Claim 9.3: the workflow entry resolves the legacy run path).** The thin entry (`RunRequest`, `run_case`) is the configuration layer that resolves the legacy run path into the same products — case, mesh, state, runtime — its defaults matching the legacy genejax run path, and producing genejax-style outputs. The contract level is guarded by `test_run_workflow`; the production numerical audit is the GENEX fixture milestone in Chapter 10, while live GeneJAX comparisons are migration-regression checks.

## 9.2 The Event Stream

> **Definition 9.2 (Event stream).** The events form the free monoid $\mathrm{Event}^\ast$ on the event alphabet; a run emits the word
> $$\texttt{run\_started}\cdot(\texttt{step\_started}\cdot\texttt{step\_finished})^{N}\cdot\texttt{run\_finished}.$$
> `ObserverSet.emit` broadcasts each letter, in order, to all observers. $\mathrm{RuntimeEvent}(\text{name},\text{step},\text{payload})$, JSON-serializable.

> **Remark.** The free monoid is the initial object among monoids on this alphabet: it imposes no interpretation, only order and concatenation. The run is therefore a pure producer of a word, with all interpretation deferred to the observers (§9.3) — the homomorphisms out of it.

## 9.3 Observers Only Read

> **Definition 9.3 (Observer).** An observer is a monoid homomorphism $\Phi:\mathrm{Event}^\ast\to M$ into a monoid $M$, with $\Phi(e_1 e_2)=\Phi(e_1)\star\Phi(e_2)$ and $\Phi(\varepsilon)=$ the identity. `EventCounter` takes $M=(\mathbb{N}^{\text{names}},+)\times(\text{the right-dominant monoid})$ (per-name counts, plus the last step/time); `EventRecorder` takes $M=\mathrm{Event}^\ast$ (the identity homomorphism). `ObserverSet` is a tuple of observers, broadcasting.

> **Theorem 9.2 (Claim 9.1: observers do not feed back).** Observers are homomorphisms **out of** $\mathrm{Event}^\ast$; there is no map from $M$ back into the carrier (the state) of the run. Hence observers cannot influence the computation. Error: exact (structural). Guarded by `test_runtime_observers_contract`.

> **Remark (the side-effect boundary).** The carrier recursion (the state, §8 and §9.1) is pure; $\Phi$ may carry side effects (I/O, accumulation), but it is terminal — downstream of the fold, never feeding back. This is the boundary the book has pointed to since the discussion of purity: the computation pure, the effects confined to the observer homomorphisms.

> **Remark (one path, restated).** Since $\Phi$ never feeds back, changing the set of observers changes only the homomorphism applied to the same word — neither the word nor the carrier. Hence production, profiling, and memory compute bit-for-bit identically (Claim 9.2); the report `RuntimeReport` is one such $\Phi$ (the `EventSummary` homomorphism).

The runtime is thus a pure fold, emitting a word of the free monoid, read by homomorphic observers. The whole pipeline now stands — case → model → state → lowered operator → stepper → loop → events → observers. Chapter 10 establishes its correctness against the GENEX oracle.
