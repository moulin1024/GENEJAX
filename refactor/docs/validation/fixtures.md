# Fixtures

Fixtures are the bridge between legacy behavior and the standalone
implementation.

## Fixture Types

- minimal input case
- mesh and equilibrium inputs
- initial state reference
- field input reference
- one-step reference
- runtime event reference

## Design Rule

Fixtures should validate contracts incrementally. They should not require the
entire production runtime before lower-level contracts can be checked.
