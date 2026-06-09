# observers

Owns consumers of runtime events.

Allowed responsibilities:

- output observer
- profile observer
- memory observer
- event recording for validation

Forbidden responsibilities:

- driving runtime control flow
- compiling backend code
- implementing physics operators
- importing legacy `genejax`
