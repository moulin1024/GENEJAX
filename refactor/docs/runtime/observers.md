# Observers

Observers consume runtime events.

## Planned Observers

- output observer
- profile observer
- memory observer
- validation observer

## Boundary

Observers can write files and reports. They cannot implement physics operators,
compile backend code, or control the runtime loop.

## Shared Runtime Requirement

Production output, profiling, and memory profiling must observe the same event
stream from the same runtime path.
