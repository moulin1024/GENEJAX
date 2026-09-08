# case

Owns input intent and path resolution.

Allowed responsibilities:

- identify parameter, mesh, equilibrium, restart, and output paths
- represent user intent independent from command-line parsing
- resolve relative paths consistently

Forbidden responsibilities:

- parsing full physics models
- importing backend execution code
- importing legacy `genejax`
