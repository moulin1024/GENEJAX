"""Informational module size report; dependency guards enforce architecture."""

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "src"
sizes = sorted(
    ((len(path.read_text().splitlines()), path.relative_to(root)) for path in root.rglob("*.py")),
    reverse=True,
)
print("Largest solver modules (lines; review signal, not a correctness gate):")
for count, path in sizes[:15]:
    print(f"{count:5d} {path}")
