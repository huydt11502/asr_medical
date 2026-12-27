"""Download pinned VietMed or VietMed-NER data to a local external directory."""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
VIETMED_REVISION = "3cec171fa8653db0549783a47268f8680014df84"
NER_REVISION = "e3d0393c733858402a7c04228f45d351d2ce6d8f"
NER_FILES = {
    "README.md": (1906, "9312dd510e66ab71dbc98814059b5114189036c416dd547ba8e89b3b6faa3180"),
    "data/train-00000-of-00001.parquet": (441918947, "5d04692de75257c5392ad7a1b4cc4fbdd078f4b454719dbae46b89d284452a3c"),
    "data/validation-00000-of-00001.parquet": (111116959, "bf1caebca2d49d6f2fb91bfb7297d32b083be87a31fb64cadf05b6eadcbd80ed"),
    "data/test-00000-of-00001.parquet": (340472951, "fd9c5e5778ded8d01512e1acf19c4e75a788c861d43299683e16d13a2b05228a"),
}


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def download_ner(out):
    destination = (out / NER_REVISION).resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Store VietMed-NER outside the Git repository")
    files = {}
    for name, (size, expected) in NER_FILES.items():
        path = destination / name
        if not path.exists():
            downloaded = hf_hub_download(
                repo_id="leduckhai/VietMed-NER", repo_type="dataset",
                revision=NER_REVISION, filename=name, local_dir=str(destination),
            )
            if Path(downloaded).resolve() != path.resolve():
                raise ValueError("Unexpected download path")
        if path.stat().st_size != size or sha256(path) != expected:
            raise ValueError(f"Size or SHA-256 mismatch: {name}")
        files[name] = {"size_bytes": size, "sha256": expected, "lfs_sha256_verified": name.endswith(".parquet")}
    manifest = {"dataset": "leduckhai/VietMed-NER", "revision": NER_REVISION, "files": files}
    manifest_path = destination / "download_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if previous != manifest:
            raise ValueError("Existing manifest differs; preserve it and investigate")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Local data directory outside the repository")
    parser.add_argument("--dataset", choices=("vietmed", "ner"), default="vietmed")
    args = parser.parse_args()
    if args.dataset == "ner":
        print("VietMed-NER:", download_ner(args.out))
    else:
        dataset = load_dataset("leduckhai/VietMed", revision=VIETMED_REVISION, cache_dir=str(args.out))
        print(dataset)


if __name__ == "__main__":
    main()
