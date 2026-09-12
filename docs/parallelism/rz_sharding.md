# RZ sharding

Branch: `feat/rz-sharding`, based on `feat/vp-sharding` at `85c8bff`.

## Ownership

The bounded FERK4 runtime supports a kinetic mesh `(phi, rz, mu, species)`.
VP stays local in this first implementation. RZ counts must be powers of two;
`phi * mu * species` must divide the global phi count.

Distribution storage is `(phi, species, packed_rz, vp, mu)`. Packed RZ rows
carry explicit original global row IDs and validity masks. Padding is not a
physical boundary. Initialization and deterministic noise use global IDs.

Field sources reduce-scatter phi planes across the mu/species lanes instead
of replicating their solves. Each resulting plane is solved by its RZ team.
Only the resulting local-RZ fields are replicated back across velocity lanes.
Collision moments remain replicated where the kinetic operator needs them.

At `phi=4, rz=16, mu=2, species=2`, all 256 GPUs participate: each of 16
independent plane teams solves two of the 32 phi planes across 16 RZ owners.
This is not 256 redundant full-domain field solves.

## Kinetic halos and memory

Recursive coordinate cuts are chosen using actual stencil/interpolation graph
traffic. This is a deterministic graph-aware coordinate partitioner, not
METIS or an optimal graph partition. Boundary requests are deduplicated and
scheduled in capacity-bucketed pairwise exchanges. Inactive edges transmit
nothing; active edges can contain padding to their static capacity.

Distribution halo buffers hold remote rows only. An owned plane and its
ghosts are assembled while evaluating that plane; no second full owned-phi
distribution is constructed. Existing stage donation and endpoint-RHS
ownership are retained. Field halos contain two dependency rings for nonlinear
polarization. Current combined phi/RZ halos use RZ exchange followed by phi
exchange, not a direct joint-neighbor schedule.

## Distributed field solve

Matrix-free GMG/BiCGSTAB preserves native equations, physical boundaries,
convergence tolerances and preconditioner arithmetic. Iterative vectors are
owned-RZ arrays; matrix products and transfers fetch sparse dependencies.
Krylov dot products reduce within RZ teams only. Global diagnostics reduce
across independent phi/mu/species teams after the RZ norms are computed.

Coarse levels halve their active RZ owner count until they have at least
2,048 rows per owner, or only one owner remains. Transfers redistribute to
those owners; inactive coarse owners do not evaluate stencils or transmit
coarse halo edges. Restriction currently transfers required fine values,
not pre-aggregated local restriction contributions.

Scalar field halos color the complete neighbor graph before choosing message
capacities, reducing latency-bearing rounds. Large kinetic halos retain
capacity bucketing to limit transferred bytes. The distributed smoother honors
the existing `GENEJAX_GMG_SMOOTHER_UNROLL` setting (10 in these benchmarks).
Equal-capacity CSR descriptors spread zero padding across rows instead of
creating one disproportionately long padded row; nonzero entries are unchanged.

**Remaining limitation:** equation/coefficient assembly gathers field-sized
sources once per solve to reuse the validated native hierarchy assembly.
This does not gather distributions and there is no full-RZ gather inside the
iterative solver. Geometry and hierarchy setup are still replicated.

## Supported entry point and safety

Use `RunRequest(..., sharding="phi_species", distributed_backend="jax",
rz_partitions=..., memory_mode="bounded")` with `build_step_context` and
direct stepping. `run_case` output and legacy checkpoints are explicitly
rejected because they do not encode packed row ownership. VP+RZ composition
is explicitly rejected for now rather than silently using wrong stencils.

## Validation and scaling protocol

CPU tests cover sparse halos through 16 RZ partitions; manufactured GMG
solutions with coarse agglomeration through 16 partitions; kinetic moments,
RHS, padding and stage donation; initialization and cached FERK4 with combined
phi/RZ/mu/species ownership. `tests/rz_multihost_worker.py` compares actual
local shards against the native single-GPU implementation without gathering
the distributed distribution.

The full-resolution benchmark uses the unchanged TCV-X21 case:
RZ spacing 0.0022, 83,580 rows, phi32/vp80/mu20/species2, GMG4, dt0.0004,
FP64 CSR maps, cached bounded FERK4, 90% HBM preallocation. The requested
sweep is `phi x RZ x vp x mu x species = 4 x {1,2,4,8,16} x 1 x 2 x 2`,
i.e. 4, 8, 16, 32, 64 GH200 nodes. Each job uses five warmup steps and
20 measured steps. Aggregate each step using the slowest host, then take
the median. Report peak bytes-in-use separately from the reserved HBM pool.

The RZ=1 reference uses the existing native field path; RZ>1 uses the new
distributed field-plane layout. Report speedups against that reference
without claiming the field algorithm/plane ownership is identical.

Launch with `bash tools/submit_rz_scaling.sh CASE_DIR 20`.
Completed performance measurements are recorded in [the scaling report](rz_scaling_20260911.md).

The production deck caps GMG/BiCGSTAB at 15 iterations. The RZ=1 reference
hit that cap in its endpoint Maxwell solve (reported relative residual about
3.3e-6 versus requested 1e-10). Accordingly the GPU equivalence gate uses
rtol=1e-14, atol=1e-16, maxiter=150 for BOTH implementations while retaining
strict array comparisons. Production timing retains the original cap, and
is not evidence of converged field solves or a long-time physics validation.

## First-use GPU collective initialization

On the installed JAX/XLA stack, an already-converged field team must not skip
the first invocation of collectives inside the Krylov loop while other teams
on the same host enter it. Otherwise XLA waits for missing local participants.
Its [collective runtime](https://github.com/openxla/xla/blob/main/xla/backends/gpu/runtime/collective_thunk.cc)
has an explicit first-call rendezvous. Job 1761556 exposed this in the first
64-node timestep after its initial fields had passed numerical checks.

The distributed solver enters the loop at least once (when maxiter > 0),
but existing active masks leave already-converged solutions and iteration
counts unchanged. Subsequent convergence remains independent across plane
teams: there is no added global per-iteration convergence reduction. This
costs one masked iteration for systems that otherwise needed zero iterations.
Cached base-plus-lambda Ohm operators remain compact throughout this path.

`tests/rz_collective_worker.py` deliberately mixes zero and nonzero systems
across four phi GPUs per host. The corrected two-node run 1761601 passed both
parities and checked exact zero iteration counts for inactive teams. Negative
control 1761605, restoring only the old zero-iteration behavior in the test
process, reproduced the same first-call rendezvous timeout.

## Completed correctness checks

The final optimized 64-node/256-GPU gate **1761673 completed successfully on
all 64 hosts**, repeating the earlier successful gate 1761616 after field
halo coloring, CSR padding and smoother unrolling changes. It used the full
83,580-row TCV-X21 spatial mesh with phi32,
vp8/mu4/species2, 16 RZ partitions and the stricter field settings above.
All four timesteps, initial fields, and retained endpoint derivatives were
compared against a native single-GPU reference independently on every host.
No distribution all-gather was used for these checks.

| Quantity | Worst absolute difference over all hosts and steps |
| --- | ---: |
| Distribution | 1.0408340855860843e-17 |
| Phi | 1.1795009413617663e-12 |
| Apar | 2.1407463475509036e-14 |
| Bpar | 0 |
| Epar | 6.036587896218748e-12 |
| Cached endpoint RHS | 2.1647614256714576e-14 |

The final CPU validation comprises 27 RZ tests (12 partition/halo/CSR, ten
dense/compact GMG MMS, five CSR kinetic/FERK4) plus 61 existing
kinetic/velocity/layout regressions. The ten GMG cases also pass with the
production smoother-unroll setting of 10. The production deck's Bpar is zero;
nonzero Bpar and nonlinear
polarization are exercised by the CPU kinetic fixture.
