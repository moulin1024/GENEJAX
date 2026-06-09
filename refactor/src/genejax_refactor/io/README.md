# io

Owns external file formats.

Allowed responsibilities:

- namelist parsing
- mesh and equilibrium file readers
- reference fixture readers
- output file writers once observer contracts are defined

Forbidden responsibilities:

- backend compilation
- runtime stepping
- physics operator implementations
- importing legacy `genejax`
