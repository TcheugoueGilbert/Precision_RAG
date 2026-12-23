"""Import prompt patterns from a local clone of danielmiessler/fabric.

    git clone --depth 1 https://github.com/danielmiessler/fabric
    python scripts/import_fabric.py fabric/patterns            # (older layouts: fabric/patterns or data/patterns)

Each ``<pattern>/system.md`` is copied to ``data/prompt_library/<pattern>/system.md`` and is
picked up automatically by the router (see ``promptly.library.load_library``)."""
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if not src or not src.is_dir():
    sys.exit("usage: python scripts/import_fabric.py <path-to-fabric-patterns>")
dst = Path(__file__).resolve().parent.parent / "data" / "prompt_library"
n = 0
for d in sorted(p for p in src.iterdir() if (p / "system.md").exists()):
    (dst / d.name).mkdir(exist_ok=True)
    shutil.copy(d / "system.md", dst / d.name / "system.md")
    n += 1
print(f"imported {n} patterns into {dst}")
