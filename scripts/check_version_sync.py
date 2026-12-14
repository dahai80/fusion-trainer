#!/usr/bin/env python3
# Version-sync CI guard (M3 hygiene): the release version lives in
# fusion_trainer/_version.py (pyproject derives from it via attr); the README
# frontmatter carries a human-facing copy that historically drifted (rc23 vs
# rc2 vs 0.1.12 in the same file). This script fails CI on drift.
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_RE = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)
FRONTMATTER_RE = re.compile(r"^version:\s*(\S+)", re.MULTILINE)


def main() -> int:
    version_py = (ROOT / "fusion_trainer" / "_version.py").read_text(encoding="utf-8")
    match = VERSION_RE.search(version_py)
    if not match:
        print("check_version_sync: no __version__ in fusion_trainer/_version.py")
        return 1
    version = match.group(1)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if not readme.startswith("---"):
        print("check_version_sync: README.md has no frontmatter block")
        return 1
    frontmatter = readme.split("---", 2)[1]
    fm_match = FRONTMATTER_RE.search(frontmatter)
    if not fm_match:
        print("check_version_sync: README frontmatter has no version: field")
        return 1
    doc_version = fm_match.group(1)

    if doc_version != version:
        print(
            f"check_version_sync: version drift — fusion_trainer/_version.py "
            f"={version} vs README frontmatter version={doc_version}"
        )
        print("Bump the README frontmatter version in the release commit.")
        return 1
    print(f"check_version_sync: OK ({version})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
