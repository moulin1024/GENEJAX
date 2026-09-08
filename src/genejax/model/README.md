# model

Owns backend-neutral physics and numerical records.

Allowed responsibilities:

- immutable geometry, velocity, species, and numerics data
- names and axis metadata used by physics operators
- policy records that do not imply a backend implementation

Forbidden responsibilities:

- JAX arrays, device meshes, or compilation
- file format parsing
- runtime control flow
- importing legacy `genejax`
