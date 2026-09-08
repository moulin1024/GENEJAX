# backend

Owns lowering backend-neutral contracts into executable implementations.

Allowed responsibilities:

- map operators, layouts, and policies to executable code
- define backend capability reports
- isolate backend-specific dependencies

Forbidden responsibilities:

- command-line parsing
- external file formats
- changing physics operator meaning
- importing legacy `genejax`
