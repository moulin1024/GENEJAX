# runtime

Owns planning, execution lifecycle, and the runtime event stream.

Allowed responsibilities:

- combine case, model, state, sharding, backend lowering, and timestep policy
- emit lifecycle events
- provide one shared production/profile/memory path

Forbidden responsibilities:

- command-line parsing
- direct output formatting
- memory sampling
- duplicating physics algorithms for diagnostics
- importing legacy `genejax`
