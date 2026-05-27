# MMS Audit Patches

This note documents the local patches and runtime hooks used to reproduce the
GENEX MMS audit in GeneJAX.

## Scope

The GENEX, REAX, and PARALLAX sources under `audit/` are treated as fixed
reference checkouts. GeneJAX applies the required audit changes in build
overlays, so the submodules stay clean:

- GENEX/REAX overlay: `audit/cmake/prepare_genex_overlay.cmake`
- PARALLAX overlay: `audit/cmake/use_audit_repositories.cmake`

The CI and local audit build scripts configure GENEX from the overlay source in
the build directory, not from `audit/genex-public` directly.

## GENEX Overlay Patches

`audit/cmake/prepare_genex_overlay.cmake` copies `audit/genex-public` to:

```text
<build-dir>/_genejax_audit_overlays/genex-public
```

It then applies these patches:

- `cmake/genex_parallax_direct_solver.patch`
  - Forces the CPU PARALLAX path used by the audit to use the native direct
    solver instead of the PAccX C++ multigrid solver path.
  - This avoids a PAccX dependency for the CPU reference build.

- `cmake/genex_mms_rk4_trace_env.patch`
  - Adds support for `PARALLAX_TRACE_INTEGRATOR`.
  - The MMS job can run GENEX with PARALLAX RK4 field-line tracing so the
    tracing method matches GeneJAX during comparison.

- `cmake/genex_reax_flags_include.patch`
  - Fixes REAX configuration with the sibling ConfiX by including the Fortran
    compiler flag function when REAX has not already defined it.
  - This resolves the `Unknown CMake command "set_reax_fortran_compiler_flags"`
    failure seen in the audit build.

The overlay script uses patch checksums as a signature. If the source path and
patch checksums are unchanged, the existing overlay is reused.

## PARALLAX Overlay Patch

`audit/cmake/use_audit_repositories.cmake` still prepares a separate PARALLAX
overlay:

```text
<build-dir>/_genejax_audit_overlays/parallax-rk4
```

It applies:

- `cmake/parallax_rk4_trace.patch`
  - Adds RK4 field-line tracing support to PARALLAX for the audit.

The same CMake hook also pins FetchContent sources used by GENEX:

- `FETCHCONTENT_SOURCE_DIR_PARALLAX` points to the PARALLAX RK4 overlay.
- `FETCHCONTENT_SOURCE_DIR_REAX` points to `CMAKE_SOURCE_DIR/reax`, which is the
  REAX checkout inside the GENEX overlay when the audit build scripts are used.

## GeneJAX MMS Runtime Hooks

GeneJAX MMS behavior is gated by `params_time_loop.run_mms`.

When `run_mms = .true.`, GeneJAX:

- evaluates GENEX-generated MMS solution/source formulas,
- initializes exact MMS fields and distribution where required,
- injects MMS Vlasov, Maxwell, and Ohm sources into the RK4 timestep,
- replaces real-space ghost and target cells with the exact distribution,
- reconstructs GENEX-style parallel-velocity ghost values for the `vp` stencil,
- applies exact boundary and ghost RHS values in field and Ohm solves,
- uses exact MMS fields and parallel electric field at the same places as GENEX
  `run_mms`.

The JAX-side implementation lives primarily in:

- `refactor/execution/jax/mms.py`
- `refactor/execution/jax/integrator.py`
- `refactor/execution/jax/stage.py`
- `refactor/physics/equations/gyrokinetic.py`
- `refactor/physics/operators/field_systems.py`
- `refactor/physics/operators/moments.py`
- `refactor/runtime/adapters/jax_execution.py`

## Normal-Run Compatibility

For normal runs with `run_mms = .false.` or with no `run_mms` namelist entry, the
MMS source injection, exact-state replacement, and exact boundary handling are
not active.

The main compatibility caveat is `with_em_flutter`: GeneJAX now defaults it to
`true` when the namelist omits it, matching GENEX defaults used by the MMS
sources. Existing normal audit configs set `with_em_flutter = .true.` explicitly,
so they are unchanged. Older non-MMS configs that omit the option should set it
explicitly if they require the previous behavior.

## Validation Target

The intended grid MMS comparison is GENEX with RK4 PARALLAX field-line tracing
versus GeneJAX using the same generated MMS formulas and mesh masks. GeneJAX
should match GENEX's final MMS table rows for the grid suite with the same
tolerances used by `mms_assert.py`.
