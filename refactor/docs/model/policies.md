# Policies

Policies describe choices without copying algorithms.

## Policy Families

- timestep policy
- solver policy
- sharding policy
- backend lowering policy
- diagnostics policy

## Design Rule

A policy selects behavior along one variation axis. It must not bundle multiple
axes into one mode name.

For example, avoid a mode that means "stage-fused, phi-sharded, GMG, profile
diagnostics" all at once. Those are separate choices.
