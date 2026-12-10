"""Restore the pre-cleanup repository for historical commands, without network."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def restore(destination):
    archive = Path(__file__).resolve().parent
    root = archive.parents[1]
    destination = Path(destination).resolve()
    if destination.exists() or destination == root or root in destination.parents:
        raise ValueError("Choose a new destination outside this repository")
    manifest = json.loads((archive / "manifest.json").read_text())
    for original, item in manifest["files"].items():
        if hashlib.sha256((root / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Archived source changed: " + original)
    # The base is an ancestor of main, so a normal clone retains it. A shallow
    # clone must fetch this commit explicitly; this tool never contacts GitHub.
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary) / "source.tar"
        subprocess.run(["git", "archive", "--format=tar", "--output", str(bundle),
                        manifest["base_commit"]], cwd=root, check=True)
        destination.mkdir(parents=True)
        subprocess.run(["tar", "-xf", str(bundle), "-C", str(destination)], check=True)
    for original, item in manifest["files"].items():
        if hashlib.sha256((destination / original).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Restored source mismatch: " + original)
    print("Restored", manifest["base_commit"], "to", destination)
    print("No Git metadata or external assets copied. Use git worktree for commands requiring an execution SHA.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True)
    restore(parser.parse_args().destination)
