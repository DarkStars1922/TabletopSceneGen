"""Package the organized TabletopSceneGen lab repository into a single clean,
secret-free, self-contained submission archive (`TabletopSceneGen_Complete_Submission.zip`).

Strictly excludes:
- `.env` / API keys
- `__pycache__/` and `.git/`
- `downloads_raw/` and massive 500k-face `assets_highres_hunyuan/` backups
"""

from __future__ import annotations

import zipfile
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = LAB_ROOT.parent / "TabletopSceneGen_Complete_Submission.zip"

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "downloads_raw",
    "assets_highres_hunyuan",
}

EXCLUDE_FILES = {
    ".env",
    ".env.local",
    "TabletopSceneGen_Colab_Results.zip",
    "ShapeR_Eval_Results.zip",
    "TabletopSceneGen_Complete_Submission.zip",
    "TabletopSceneGen_Colab_Bundle.zip",
}


def should_include(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    if path.name in EXCLUDE_FILES or path.suffix.lower() in {".pyc", ".tmp"}:
        return False
    return True


def build_submission_zip() -> Path:
    file_count = 0
    total_raw = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(LAB_ROOT.rglob("*")):
            if not p.is_file():
                continue
            if not should_include(p, LAB_ROOT):
                continue
            arc = Path("TabletopSceneGen") / p.relative_to(LAB_ROOT)
            zf.write(p, arcname=arc.as_posix())
            file_count += 1
            total_raw += p.stat().st_size

    # Security sanity assertion: guarantee .env is NEVER inside the archive
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith("/.env") or n == ".env" for n in names), "SECURITY ERROR: .env found in zip!"

    print(
        f"Packed {file_count} files ({total_raw / 1048576:.2f} MB uncompressed) -> "
        f"{OUT_ZIP} ({OUT_ZIP.stat().st_size / 1048576:.2f} MB compressed)"
    )
    return OUT_ZIP


if __name__ == "__main__":
    build_submission_zip()
