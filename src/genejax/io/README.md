# io

Owns external file formats.

Allowed responsibilities:

- namelist parsing
- mesh and equilibrium file readers
- reference fixture readers
- pure serialization of runtime events and reports
- output file writers once application-edge policies are defined

Forbidden responsibilities:

- backend compilation
- runtime stepping
- physics operator implementations
- importing legacy `genejax`

Runtime output boundary:

- `io.events` serializes `RuntimeEvent` records
- `io.reports` serializes `RuntimeReport` records
- file writing remains a future application-edge concern
