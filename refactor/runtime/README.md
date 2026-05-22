# Refactor Runtime

This package defines the JAX-native functional solver skeleton.  GENEX/PARALLAX
reference data is used only through audit adapters; it does not own the runtime
architecture.

The intended data flow is:

```text
RunConfig + EquilibriumMeshProducts
        |
        v
StaticContext
        |
        v
SimulationState
        |
        v
rhs(state, context)
        |
        v
step(state, context)
```

The normal one-step entry now defaults to the parallel JAX-first backend:

```python
next_state, diagnostics = step(state, context)
```

The previous host pipeline remains available for audit and debugging with
`step(..., backend="host")` or `rk4_step(..., backend="host")`.

Current scope:

- `types.py`: immutable config, context, and state dataclasses.
- `config.py`: lightweight parser for the GENEX namelist subset used by the
  runtime skeleton.
- `context.py`: builds `StaticContext` from `refactor/audit_ref`.
- `grids/velocity.py`: GENEX-compatible `vp`/`mu` velocity-space grids and
  quadrature weights.
- `grids/toroidal.py`: full 8-plane toroidal state wrappers, periodic exchange
  metadata, per-plane field solves, and toroidal RK4 checkpoint audit adapters.
- `state/distribution.py`: profile-based isotropic Maxwellian initialization
  for species distributions, including canonical Maxwellian rho coordinates
  and electron quasineutrality correction.
- `state/moments.py`: first pure kinetic moment layer for density,
  parallel-flow, energy-like, and charge-density moments.
- `state/boundary_conditions.py`: GENEX-compatible runtime boundary-condition
  application.
- `fields/inputs.py`: GENEX-compatible Maxwell-equation input buffers
  (`co_qn`, `b_qn`, `b_amps_law`, `b_bpar`) computed as a pure function of
  state and context.
- `fields/solve.py`: field solver entry points for `phi` and `A_par`. The
  runtime default is the PyAMG/FGMRES iterative path over the same CSR assembly
  used by the field-equation refactor. The deterministic SciPy sparse direct
  solve remains available as `solve_fields_direct()` for audits.
- `fields/ohms_law.py`: deterministic direct-solver surrogate for
  `E_parallel`, using GENEX Ohm-law moments from the current state and
  pre-dynamic RHS.
- `operators/collisions.py`: BGK collision moment and RHS layer for the current
  audit case, including fixed first-call Coulomb-log semantics inside RK4.
- `operators/vlasov_rhs.py`: Vlasov RHS boundary.  It implements the
  structured-grid static operator aligned with `op_rhs_vlasov_eq_static_cpu_s`
  plus the dynamic induction kernel interface.
- `jax_backend/`: JAX-first runtime layer. It stacks planes and species into
  hot-path arrays, builds a `JaxStaticContext` once from the host context, and
  exposes array-in/array-out kernels for static RHS, collisions, Maxwell input
  moments, Ohm-law input moments, canonical kinetic moments, dynamic RHS,
  field-equation CSR assembly and matvec, JAX-native Maxwellian initialization,
  and an RK4 pipeline.  The `jax_direct` solver mode uses
  `jax.experimental.sparse.linalg.spsolve` as a sparse direct surrogate for
  field and Ohm-law solves, keeping assembly, solve, and RHS evaluation on the
  JAX side while a production JAX-native iterative solver is still pending.
- `integrators/pipeline.py`: pure-function initialization, RHS evaluation, and
  GENEX-style RK4 stage flow with boundary condition, Maxwell solve,
  collision, Ohm-law, and dynamic induction calls. The default `rk4_step`
  delegates to `jax_backend`; the host implementation is selected explicitly
  with `backend="host"`.
- `audit/static_context.py`: checks the runtime boundary against fixed GENEX
  references: default checkpoint inputs under `refactor/audit_ref/default`.
  Optional field/moment diagnostics can be supplied with the CLI
  `--diagnostic` mode.
- `audit/stage.py`: replays GENEX RK4 stage dumps and compares state, static
  RHS, Ohm-law, dynamic RHS, and final state artifacts.

Run the first audit:

```bash
python -m refactor.runtime
```

This verifies that the runtime can build a `StaticContext`, create the GENEX
initial Maxwellian state to machine precision, fill `SimulationState.fields`
with audit-mode direct-solved fields, reproduce the equilibrium-derived
products and velocity grid nodes in `refactor/audit_ref/default/mesh.nc`, apply
quasineutrality correction, build finite field-equation input buffers with
GENEX mask semantics, produce a finite nonzero Vlasov RHS, execute a full RK4
one-step runtime update, compare both single-plane and 8-plane toroidal updates
with `default/checkpoints/part_2/checkpoint_1.nc`, and satisfy the first clean
JAX-native moment-layer contracts for zero and unit distributions.

## GENEX audit pitfalls

The runtime audit intentionally follows several GENEX implementation details
that are easy to miss when writing cleaner functional code:

- Use the exact `mesh.nc` map matrices and field-line-length products when
  doing stage-by-stage GENEX comparison. Regenerating them from the refactor
  equilibrium pipeline is useful for the equilibrium audit, but it introduces
  small independent interpolation differences into runtime RHS audits.
- GENEX's velocity-space fourth-order stencils use zero ghost values at the
  `vp` boundary. Do not clamp, mirror, or wrap the two ghost points when
  reproducing `df/dvp` or `hyp_vp`.
- `with_bpar = false` means the runtime `B_parallel` solve output is a zero
  field. The field input buffer `b_bpar` may still be finite, but copying it
  into `SimulationState.fields.bpar` changes the audited dynamics.
- `lambda_ohm` has store-buffer semantics, not pure compute-mask semantics:
  compute rows receive the solved value, target noncompute rows are written as
  `1`, and other noncompute or ghost rows remain `0`.
- The nonlinear-polarization `H2` precompute in
  `op_rhs_vlasov_eq_static_cpu_s` uses second-order centered x/z derivatives
  of `phi`, even though the ordinary field derivatives in the same static RHS
  use the fourth-order x/z stencil. Using fourth-order derivatives for `H2`
  creates a stage-4 `vp_adv` discrepancy around `1e-8` in buffer-zone points.
- RK4 audit checkpoints must replay the full GENEX stage order: stage state,
  boundary condition, field solve, static RHS, collision RHS, Ohm-law input,
  direct Ohm-law solve, dynamic induction RHS, and only then the RK4
  accumulation. Comparing a one-step derivative without the intermediate
  field and Ohm-law updates measures a different algorithm.
- For the current deterministic audit, field and Ohm-law solves use direct
  sparse solves as a surrogate. This removes iterative tolerance and reduction
  ordering from the comparison, while preserving the assembled operator and RHS
  semantics being audited.
- The first production JAX-first backend still uses the host iterative solver
  for field and Ohm-law sparse solves. Use `field_solver="jax_direct"` and
  `ohms_law_backend="jax_direct"` when the goal is to isolate field-solver
  porting and run the complete RK4 sparse-solve path through JAX arrays. A
  fully JAX-native iterative field solver remains a separate follow-up.
