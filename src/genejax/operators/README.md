# operators

Owns backend-neutral physics operators.

Allowed responsibilities:

- describe physical operators by mathematical meaning
- define named inputs and outputs
- compose moment and field-source vocabulary

Forbidden responsibilities:

- execution variants in function names such as `sharded`, `spmd`, `window`,
  `chunk`, or backend names
- JAX compilation, partition specs, device meshes, or halo implementation
- runtime event emission
- importing legacy `genejax`
