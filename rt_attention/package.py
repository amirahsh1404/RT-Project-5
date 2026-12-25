"""Bundle a completed two-phase run with the source and Colab notebook."""

import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def bundle(root):
    data = root / "Results"
    env = json.loads((data / "environment.json").read_text())
    if not (data / "strategies.csv").is_file():
        raise SystemExit("Complete Phase 2 before packaging.")
    code = Path(__file__).resolve().parents[1]
    archive = root / f"Project5-{env['mode']}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        out.write(root / "Report.pdf", "Report.pdf")
        for path in [*data.glob("*.csv"), *data.glob("*.json"), *(root / "Figures").glob("*.png")]:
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
