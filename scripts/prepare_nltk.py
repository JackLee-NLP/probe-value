"""Provision the NLTK resources required by the vendored IFBench scorer."""

import os
from pathlib import Path

import nltk


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NLTK_DATA", Path.home() / "nltk_data")).expanduser()
RESOURCES = (
    "punkt",
    "punkt_tab",
    "stopwords",
    "averaged_perceptron_tagger_eng",
)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    refresh_resources = False
    for current, directories, files in os.walk(DATA_DIR):
        for name in directories + files:
            path = Path(current) / name
            if path.is_symlink():
                continue
            mode = path.stat().st_mode
            if mode & 0o022:
                refresh_resources = True
                path.chmod(mode & ~0o022)
    DATA_DIR.chmod(0o700)
    for resource in RESOURCES:
        if not nltk.download(
            resource,
            download_dir=str(DATA_DIR),
            quiet=False,
            force=refresh_resources,
        ):
            raise RuntimeError(f"Failed to download NLTK resource: {resource}")
    print(f"IFBench NLTK resources ready: {DATA_DIR}")


if __name__ == "__main__":
    main()
