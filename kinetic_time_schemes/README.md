# Kinetic Time Schemes

This package contains reusable Python prototypes for Galerkin-corrected field
reconstruction in kinetic time stepping.  The package root keeps the generic
algorithmic pieces; manufactured-solution problem specifications live under
`mms/`; runnable comparison drivers live under `benchmarks/`.

The current reference problem is a GENE-X-like 1D1V nonlinear manufactured
solution with three coupled fields:

- quasi-neutrality field `phi`
- Ampere field `A_parallel`
- Ohm field `E_parallel`

The core implementation is the Galerkin corrector:

- recycled field/source defect memory
- low-rank minimization of the current stage field-equation residual
- field-operator applications to recycled basis vectors, without a fresh field solve
- regularized small least-squares reconstruction of the stage field correction

The MMS benchmark also keeps ad hoc comparison schemes:

- `full`: full RK4 with field solves at every RK stage
- `cubic`: RK4 with cubic endpoint field extrapolation at stages
- `field-pece`: field-only endpoint predictor/corrector
- `ab4`: explicit Adams-Bashforth 4 on the full kinetic RHS
- `abm-pece`: Adams-Bashforth / Adams-Moulton 4 PECE on the full kinetic RHS
- `galerkin`: residual-minimizing Galerkin corrector
- `feedback`: legacy alias for `galerkin`

## Layout

- `integrators.py`: generic RK4 and endpoint-weight primitives
- `history.py`: generic endpoint-history Lagrange reconstruction
- `galerkin.py`: generic recycled-memory and residual-minimizing Galerkin algebra
- `model.py`: compatibility facade for older scripts
- `error_evolution.py`: compatibility facade for the default benchmark plotter
- `mms/`: namespace for manufactured-solution benchmarks
- `mms/integrators.py`: reusable AB4 / AM4 comparison helpers for MMS benchmarks
- `mms/vlasov_maxwell/problem.py`: Vlasov-Maxwell MMS specification, exact source, field operators, RHS
- `mms/vlasov_maxwell/*.py`: thin compatibility facades only
- `mms/vlasov_poisson/problem.py`: nonlinear 1D1V Vlasov-Poisson MMS specification
- `benchmarks/vlasov_maxwell_mms/types.py`: benchmark configuration and diagnostics
- `benchmarks/vlasov_maxwell_mms/responses.py`: correction/recovery response helpers
- `benchmarks/vlasov_maxwell_mms/schemes.py`: runnable schemes for this MMS
- `benchmarks/vlasov_maxwell_mms/error_evolution.py`: long-time diagnostics and plots
- `benchmarks/vlasov_maxwell_mms/cli.py`: single-run summary and bar-plot CLI
- `benchmarks/vlasov_poisson_mms/`: runnable schemes and plots for the Vlasov-Poisson MMS

## Run

From the repository root:

```bash
python3 -m tools.kinetic_time_schemes \
  --methods galerkin,full,cubic,field-pece,abm-pece \
  --nx 32 \
  --nv 48 \
  --dt 0.006 \
  --tfinal 1.2 \
  --record-every 4 \
  --distribution-model local-maxwellian \
  --burst-amp-scale 0.0 \
  --response-mode recycled-galerkin \
  --ohm-response-mode recycled-galerkin \
  --subspace-rank 8 \
  --ylim-mode auto \
  --output /tmp/genex_three_field_mms_history.json \
  --plot /tmp/genex_three_field_mms_comparison.png
```

The legacy entry points remain available:

```bash
python3 tools/plot_genex_three_field_mms_error_evolution.py ...
python3 tools/prototype_genex_1d1v_three_field_mms.py ...
```

Run the Vlasov-Poisson MMS benchmark:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_mms.cli \
  --methods galerkin,full,cubic,am4 \
  --nx 24 \
  --nv 36 \
  --dt 0.024 \
  --tfinal 0.12 \
  --subspace-rank 4 \
  --plot /tmp/vlasov_poisson_mms.png
```

For Vlasov-Poisson, `galerkin` is the residual-minimizing default:

```text
delta phi = argmin_delta || q_stage - L(phi_pred + delta) ||_x,
delta in recycled field subspace,  L = -d_xx.
```

It uses `L` applied to recycled basis vectors, not a new Poisson solve.

Run the Vlasov-Poisson MMS convergence and long-time diagnostics:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_mms.diagnostics \
  --methods galerkin,full,cubic,am4 \
  --nx 24 \
  --nv 36 \
  --dts 0.1,0.05,0.025,0.0125 \
  --tfinal 0.4 \
  --long-dt 0.025 \
  --long-tfinal 10.0 \
  --record-every 40 \
  --stable-rel-max 1.0e-4 \
  --output /tmp/vlasov_poisson_mms_diagnostics_10s.json \
  --convergence-plot /tmp/vlasov_poisson_mms_convergence_am4.png \
  --long-time-plot /tmp/vlasov_poisson_mms_long_time_10s_am4.png
```

Run a frozen-state matrix-free stability probe for the Vlasov-Poisson MMS:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_mms.stability_probe \
  --methods full,am4,cubic,galerkin \
  --nx 16 \
  --nv 24 \
  --dt 0.025 \
  --snapshot-time 1.0 \
  --power-iters 12 \
  --subspace-rank 4 \
  --output /tmp/vlasov_poisson_frozen_probe.json
```

Assemble the complete dense one-step spectrum on a small grid:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_mms.stability_probe \
  --analysis dense \
  --methods full,am4,cubic,galerkin \
  --nx 10 \
  --nv 14 \
  --dt 0.025 \
  --snapshot-time 1.0 \
  --subspace-rank 4 \
  --output /tmp/vlasov_poisson_dense_spectrum.json \
  --spectrum-plot /tmp/vlasov_poisson_dense_spectrum.png
```

Run a standard linearized Vlasov-Poisson stability scan around a Maxwellian:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_linear.stability \
  --nv 48 \
  --vmax 6 \
  --k-min 0.2 \
  --k-max 2.0 \
  --num-k 32 \
  --dt-min 0.02 \
  --dt-max 0.6 \
  --num-dt 36 \
  --galerkin-alpha 1.0 \
  --output /tmp/vlasov_poisson_linear_maxwellian_stability.json \
  --plot /tmp/vlasov_poisson_linear_maxwellian_stability.png
```

Here `galerkin-alpha=1` means the single Fourier field mode is contained in
the recycled field subspace; for this one-mode linear problem the Galerkin
correction is then exact and matches full RK4.  `galerkin-alpha=0` represents a
missed mode and reduces to the cubic predictor path.

Run a nonlinear Landau frozen-state dense spectrum probe:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.nonlinear_landau.frozen_spectrum \
  --nx 10 \
  --nv 14 \
  --dt 0.04 \
  --snapshot-time 1.0 \
  --alpha 0.3 \
  --subspace-rank 4 \
  --output /tmp/nonlinear_landau_frozen_spectrum_10x14.json \
  --plot /tmp/nonlinear_landau_frozen_spectrum_10x14.png
```

This first generates a full-RK4 nonlinear Landau trajectory, freezes a physical
snapshot and endpoint histories, then assembles the dense finite-difference
one-step Jacobian for full RK4, cubic field prediction, Galerkin correction,
and AM4 PECE.

Run the symmetric two-stream instability comparison.  The initial distribution
is the equally weighted pair of Maxwellians centered at `v = +/-2.4`, seeded by
`1 + 1e-3 cos(0.2 x)`.  The figure compares full RK4, pure-predictor RK4, and
Galerkin RK4 using the same pseudospectral Vlasov-Poisson discretization:
the cubic predictor and Galerkin methods use full RK4 only for the four-point
history startup, then require one endpoint Poisson solve per step.

```bash
python3 -m kinetic_time_schemes.benchmarks.two_stream.compare_rk4 \
  --nx 64 \
  --nv 128 \
  --dt 0.05 \
  --tfinal 20 \
  --output /tmp/two_stream_rk4.json \
  --plot /tmp/two_stream_rk4.png
```

Render an exact-solution GIF for the Vlasov-Poisson MMS:

```bash
python3 -m tools.kinetic_time_schemes.benchmarks.vlasov_poisson_mms.visualize \
  --nx 64 \
  --nv 96 \
  --tfinal 1.2 \
  --frames 80 \
  --fps 16 \
  --output /tmp/vlasov_poisson_mms_exact.gif
```

Plot scalar complex-plane stability regions:

```bash
python3 -m tools.kinetic_time_schemes.stability \
  --output /tmp/kinetic_time_scheme_stability_regions.png
python3 -m tools.kinetic_time_schemes.stability \
  --xmin -1.6 \
  --xmax 0.4 \
  --ymin -1.4 \
  --ymax 1.4 \
  --output /tmp/kinetic_time_scheme_stability_regions_zoom.png
```

Plot the full-coupling stability slice for the multimode field-coupled toy
model.  This compares full RK4, AM4 PECE, predictor-only reconstruction, and
Galerkin rank 4/4 at `g = -mu dt = 1`:

```bash
python3 -m tools.kinetic_time_schemes.stability \
  --mode toy \
  --xmin -4 \
  --xmax 1 \
  --ymin -4 \
  --ymax 4 \
  --field-feedback -1.0 \
  --theta 0.5 \
  --toy-dim 4 \
  --galerkin-rank 4 \
  --response-decay 0.6 \
  --output /tmp/kinetic_time_scheme_full_coupling_rank4_comparison.png
```

Render the coupling-capacity map over the coupling interval `0 <= g <= 1`.
The color is the largest stable coupling strength `g_max` at each
complex-plane point:

```bash
python3 -m tools.kinetic_time_schemes.stability \
  --mode toy-coupling-map \
  --xmin -4 \
  --xmax 1 \
  --ymin -4 \
  --ymax 4 \
  --n 72 \
  --coupling-min 0 \
  --coupling-max 1 \
  --num-coupling 36 \
  --theta 0.5 \
  --toy-dim 4 \
  --galerkin-rank 4 \
  --response-decay 0.6 \
  --output /tmp/kinetic_time_scheme_toy_coupling_capacity_rank4.png
```
