# Refactor Runtime

This package defines the runtime boundary for the math-first JAX solver.
GENEX/PARALLAX reference data is used only through audit adapters; it does not
own the runtime architecture.

The intended data flow is:

```text
RunConfig + EquilibriumMeshProducts
        |
        v
StaticContext
        |
        v
GyrokineticSystem
        |
        v
PlasmaState
        |
        v
gyrokinetic_rhs(state, system)
        |
        v
rk4_step(state, system)
```

The normal one-step entry is still exposed as a runtime adapter:

```python
next_state, diagnostics = step(state, context)
```

There is no NumPy/host runtime backend.  Host-side code is kept only at audit
and file-I/O boundaries where GENEX references are loaded or compared.

The mathematical public layer lives under `refactor/physics`:

```python
system = system_from_static(static)
fields = solve_field_equations(plasma_state, system)
df_dt, rhs_info = gyrokinetic_rhs(plasma_state, system, solve_fields_before_rhs=False)
next_plasma, step_info = rk4_step(plasma_state, system)
```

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
- `fields/`: host audit helpers for comparing assembled field equations
  against GENEX references. These are not runtime execution paths.
- `../physics/state.py`: math-first `PlasmaState` and `ElectromagneticFields`
  pytrees. `PlasmaState` is composed of `KineticDistribution` and
  `PlasmaFields`, exposing `distribution.values`,
  `fields.electrostatic_potential`, `fields.parallel_vector_potential`, and
  `fields.parallel_magnetic_perturbation` instead of backend implementation
  names.
- `../physics/diagnostics.py`: typed equation/RHS/RK4 diagnostics. The physics
  layer returns these dataclasses; runtime and audit adapters convert them to
  dictionaries only at the reporting boundary.
- `../physics/fields.py`: physics-layer `MaxwellSources` names for
  quasineutrality, Ampere, and B_parallel source moments. Backend source buffer
  names are translated at this boundary.
- `../physics/system.py`: reader-facing `GyrokineticSystem` wrapper around the
  executable `JaxStaticContext`, grouped as geometry, velocity space, species,
  and numerics. `VelocitySpace` and `Numerics` expose named fields such as
  `parallel_velocity`, `magnetic_moment`, `timestep`, and `collision_model`
  instead of backend dictionaries. `Geometry.fields` exposes stable field
  factors such as `jacobian`, `magnetic_field_strength`, `curl_unit_b_y`, and
  `compute_mask`.
- `../physics/equations/fields.py`: quasineutrality, Ampere, B_parallel, and
  Ohm-law solves as mathematical field equations.
- `../physics/equations/terms.py`: named gyrokinetic equation terms:
  compatibility exports for the operator facade.
- `../physics/equations/gyrokinetic.py`: the discrete GENEX-compatible
  gyrokinetic equation as a composition of field equations, static+collision
  pre-dynamic RHS, Ohm-law, and inductive dynamic RHS.
- `../physics/operators/`: math-first operator facades for Maxwell source
  moments, quasineutrality/Ampere/Ohm-law field systems, static phase-space
  advection, BGK collision parameters/RHS, pre-inductive gyrokinetic RHS
  composition, Ohm-law source buffers, and inductive parallel acceleration.
- `../physics/time_integration/base.py`: Diffrax-like fixed-step integrator
  interface with `ButcherTableau`, `ExplicitRungeKutta.step(term, y0, ...)`,
  and `StepResult`.
- `../physics/time_integration/rk4.py`: classical RK4 coefficients and a
  GENEX gyrokinetic term wrapper separated from the fixed-step integrator,
  which supplies the field/Ohm-law stage ordering for the gyrokinetic equation.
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
- `../physics/solvers/`: numerical linear-algebra boundary for field
  equations. The current facade routes quasineutrality, Ampere, and Ohm-law
  systems to the JAX direct sparse surrogate, so future solver replacement does
  not change the equation layer.
- `integrators/pipeline.py`: a thin adapter between host `SimulationState`
  objects used by audit/I/O and the math-first `refactor.physics` layer.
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
with JAX sparse-solved fields, reproduce the equilibrium-derived
products and velocity grid nodes in `refactor/audit_ref/default/mesh.nc`, apply
quasineutrality correction, build finite field-equation input buffers with
GENEX mask semantics, produce a finite nonzero Vlasov RHS, execute a full RK4
one-step runtime update, compare both single-plane and 8-plane toroidal updates
with `default/checkpoints/part_2/checkpoint_1.nc`, and satisfy the first clean
JAX-native moment-layer contracts for zero and unit distributions.

Run the facade audit:

```bash
python tools/physics_facade_audit.py
```

This compares the math-first `refactor.physics` facade against the executable
JAX backend for initial fields and one complete RK4 step.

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
- Runtime field and Ohm-law solves use `jax_direct`, a sparse direct surrogate
  built on `jax.experimental.sparse.linalg.spsolve`. This keeps assembly,
  solve, and RHS evaluation in the JAX runtime while a production JAX-native
  iterative field solver remains a separate follow-up.
