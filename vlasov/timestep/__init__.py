"""Time stepping implementations for the Python Vlasov path."""


def __getattr__(name: str):
    if name in {"FieldSolveConfig", "JaxState", "StepDiagnostics", "TimeSteppingConfig", "rk4_step", "run"}:
        from . import timestep

        return getattr(timestep, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FieldSolveConfig",
    "JaxState",
    "StepDiagnostics",
    "TimeSteppingConfig",
    "rk4_step",
    "run",
]
