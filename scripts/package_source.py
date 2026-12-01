"""Bundle the program source for software registration (한국저작권위원회 프로그램 등록).

  python scripts/package_source.py [--output artifacts/sw_registration] [--version 1.0.0]

Takes only git-tracked files of the program itself (src/person_searcher, pyproject.toml,
README.md, THIRD_PARTY.md) - no data, crops, databases, model weights or research
scripts.  Writes
  <output>/LLMPersonSearcher-<version>-source.zip   source files as they are
  <output>/LLMPersonSearcher-<version>-source.txt   one listing with a header per file
  <output>/size.json                                 file count, lines, bytes (for "규모")
"""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

INCLUDE = ("src/person_searcher/", "pyproject.toml", "README.md", "THIRD_PARTY.md")
SUFFIXES = {".py", ".html", ".toml", ".md"}


def tracked_files() -> list:
    names = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True).stdout.decode("utf-8")
    return sorted(Path(n) for n in names.split("\0")
                  if n and n.startswith(INCLUDE) and Path(n).suffix in SUFFIXES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("artifacts/sw_registration"))
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()

    files = tracked_files()
    if not files:
        raise SystemExit("no tracked source files found; run from the repository root")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"LLMPersonSearcher-{args.version}-source"
    lines = size = 0
    code_lines = code_bytes = 0
    with zipfile.ZipFile(args.output / f"{stem}.zip", "w", zipfile.ZIP_DEFLATED) as archive, \
            open(args.output / f"{stem}.txt", "w", encoding="utf-8", newline="\n") as listing:
        for path in files:
            data = path.read_bytes()
            text = data.decode("utf-8")
            archive.writestr(path.as_posix(), data)
            listing.write(f"{'=' * 78}\n# {path.as_posix()}\n{'=' * 78}\n{text}\n")
            count = text.count("\n") + (0 if text.endswith("\n") else 1)
            lines, size = lines + count, size + len(data)
            if path.as_posix().startswith("src/"):
                code_lines, code_bytes = code_lines + count, code_bytes + len(data)
    summary = {"version": args.version, "files": len(files), "lines": lines, "bytes": size,
               "program_lines (src)": code_lines, "program_bytes (src)": code_bytes,
               "file_list": [p.as_posix() for p in files]}
    (args.output / "size.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(files)} files, {lines} lines, {size / 1024:.0f} KB "
          f"(src only: {code_lines} lines, {code_bytes / 1024:.0f} KB) -> {args.output}")


if __name__ == "__main__":
    main()
