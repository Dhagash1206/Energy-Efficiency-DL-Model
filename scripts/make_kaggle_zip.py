"""Build kaggle_code.zip: the committed tree at HEAD plus the first T4 job's results.

    python scripts/make_kaggle_zip.py --results D:/SEM5/kaggle_bundle/results_t4 \
        --output D:/SEM5/kaggle_bundle/kaggle_code.zip

The results land in hardware_aware_selective_feedback/results/review/t4/ inside the
zip, where scripts/kaggle_k2k3.sh expects them. A COMMIT file records the HEAD hash.
Refuses to build from a dirty tree, so the zip always matches a commit.
"""

import argparse
import io
import subprocess
import zipfile
from pathlib import Path

T4 = "hardware_aware_selective_feedback/results/review/t4/"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if git("status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit("Commit your changes first: the zip must match a commit.")
    head = git("rev-parse", "HEAD").decode().strip()
    tree = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", "HEAD")))
    if not (args.results / "p4_sweep.json").exists():
        raise SystemExit(f"{args.results / 'p4_sweep.json'} not found")

    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as out:
        for item in tree.infolist():
            if not item.filename.startswith(T4):
                out.writestr(item, tree.read(item))
        for path in sorted(args.results.rglob("*")):
            if path.is_file():
                out.write(path, T4 + path.relative_to(args.results).as_posix())
        out.writestr("COMMIT", head + "\n")
    print(f"{args.output} built from {head} with {sum(1 for p in args.results.rglob('*') if p.is_file())} result files")


if __name__ == "__main__":
    main()
