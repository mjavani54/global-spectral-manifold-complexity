#!/usr/bin/env python3
"""Apply the Journal of Optics repository update to a verified local clone."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
OVERLAY_ROOT = PACKAGE_ROOT / "repository_files"
DELETE_LIST = PACKAGE_ROOT / "DELETE_THESE_FILES.txt"
REPOSITORY_MARKER = "global-spectral-manifold-complexity"


def validate_target(target: Path) -> None:
    if not target.is_dir():
        raise SystemExit(f"Target directory does not exist: {target}")
    if not (target / ".git").is_dir():
        raise SystemExit("Target must be a local Git clone containing a .git directory.")
    readme = target / "README.md"
    if not readme.is_file() or REPOSITORY_MARKER not in readme.read_text(
        encoding="utf-8", errors="replace"
    ).lower().replace(" ", "-"):
        raise SystemExit("Target does not appear to be the expected repository.")


def load_deletions() -> list[Path]:
    paths: list[Path] = []
    for raw in DELETE_LIST.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        relative = Path(line)
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit(f"Unsafe deletion entry: {line}")
        paths.append(relative)
    return paths


def apply(target: Path) -> tuple[int, int]:
    copied = 0
    for source in sorted(OVERLAY_ROOT.rglob("*")):
        if not source.is_file():
            continue
        destination = target / source.relative_to(OVERLAY_ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1

    deleted = 0
    for relative in load_deletions():
        destination = target / relative
        if destination.is_file():
            destination.unlink()
            deleted += 1
    return copied, deleted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="Path to the local repository clone")
    args = parser.parse_args()
    target = args.repository.expanduser().resolve()
    validate_target(target)
    copied, deleted = apply(target)
    print(f"Applied {copied} files and removed {deleted} obsolete files.")
    print("Next run:")
    print(f"  cd {target}")
    print("  python3 scripts/validate_release.py")
    print("  python3 -m unittest discover -s tests -v")
    print("  git status")


if __name__ == "__main__":
    main()
