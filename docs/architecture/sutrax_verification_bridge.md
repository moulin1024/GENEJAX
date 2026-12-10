# Sutrax Verification Bridge: Lean 4 (`formal/`) + `genejax-verify-mcp`

This document describes the formal verification and agentic MCP bridge introduced in **Slice 5**
of the `genejax` architectural refactoring (`refactor/lowering-and-policies`).

## 1. Architecture Alignment (`Phys` → `Lay` → `Exec`)

| Layer | Package | Enforcement |
| :--- | :--- | :--- |
| **Category `Phys`** | `src/genejax/operators/` | `test_operators_layer_boundaries`, `test_operator_public_names_have_no_execution_variants`, `formal/Formal/Lowering.lean` |
| **Policies** | `src/genejax/model/policies.py` | `test_no_direct_env_reads_in_physics_or_kernel_layers`, `test_execution_policies.py` |
| **Category `Lay`** | `src/genejax/sharding/` | `test_sharding_layer_has_no_domain_imports` |
| **Lowering `Pi_Lambda`** | `src/genejax/backend/stage_bundle.py`, `src/genejax/backend/jax/` | `test_backend_lowering_boundaries`, dual JAX 0.4.34 / >= 0.8 `compat.shard_map` |
| **Time Integrators** | `src/genejax/timestep/integrators.py`, `extrapolation.py` | `test_integrators_are_backend_neutral`, `formal/Formal/TimeIntegration.lean` |
| **Observers** | `src/genejax/observers/` | `test_observers_layer_boundaries` |

## 2. Lean 4 Formal Proof Suite (`formal/`)

Pure Lean 4 (`Init` only — zero Mathlib download required, zero `sorry`, zero `axiom`):

- `formal/Formal/Lowering.lean`: Join-semilattice laws for `CommPlan`, Claim 4.1 forbidden execution tokens, Claim 4.2 lax communication support under composition, Claim 7.1 additive lowering, Claim 7.2 layout naturality (`claim_7_2_sharded_matches_global`), and Claim 7.3 support join.
- `formal/Formal/SkewSymmetric.lean`: Weighted skew-symmetrized parallel derivative `2 W D_s = W D - D^T W` antisymmetry (`weightedSkewOp_antisym`) and arbitrary-size `n` discrete `W`-weighted energy conservation (`skew_parallel_energy_conservation`).
- `formal/Formal/TimeIntegration.lean`: Exact 4th-order cubic polynomial reproduction for `FERK4_HALF_STEP_WEIGHTS`, `FERK4_ENDPOINT_WEIGHTS`, and `AB4_WEIGHTS`, plus Lagrange node identities for `ck54_field_weights`.

To machine-verify on any machine with Lean 4 (`elan` / `lake`) installed:

```bash
cd formal && lake build
```

## 3. Verification MCP Server (`tools/genejax_verify_mcp.py`)

Zero-external-dependency JSON-RPC 2.0 stdio MCP server exposing five verification tools:

- `check_architecture`
- `audit_policies`
- `check_operator_and_integrator_contracts`
- `audit_skew_operator_algebra`
- `audit_formal_proofs`

### Local CLI self-test

```bash
python tools/genejax_verify_mcp.py --self-test
```

### Registering in Gemini CLI / Antigravity MCP config

```json
{
  "mcpServers": {
    "genejax-verify": {
      "command": "python",
      "args": ["tools/genejax_verify_mcp.py"]
    }
  }
}
```
