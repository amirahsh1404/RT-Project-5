"""Bundle the Phase 1 experiment, source and Colab notebook."""

import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

RESULTS = (
    "environment.json",
    "correctness.csv",
    "timings.csv",
    "quality.csv",
    "profile.csv",
    "baselines.csv",
)
FIGURES = ("01-checks.png", "02-quality.png", "03-costs.png", "04-scaling.png")


def bundle(root):
    artifacts = [root / "Report.pdf"]
    artifacts.extend(root / "Results" / name for name in RESULTS)
    artifacts.extend(root / "Figures" / name for name in FIGURES)
    missing = [path.name for path in artifacts if not path.is_file()]
    if missing:
        raise SystemExit("Missing Phase 1 files: " + ", ".join(missing))
    env = json.loads((root / "Results/environment.json").read_text())
    code = Path(__file__).resolve().parents[1]
    archive = root / f"Project5-Phase1-{env['mode']}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for path in artifacts:
            out.write(path, path.relative_to(root))
        out.write(code / "README.md", "README.md")
        for pattern in (
            "rt_attention/*.py",
            "tests/*.py",
            "Project5.ipynb",
            "requirements.txt",
            "Dockerfile",
            ".dockerignore",
            "README.md",
        ):
            for path in code.glob(pattern):
                out.write(path, Path("Code") / path.relative_to(code))
    print(archive)
    return archive


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
