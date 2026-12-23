"""Download the ViMD snapshot to an external cache; review CC BY-NC-ND first.

Usage: python data/download_vimd.py --out /content/data/vimd
"""
import argparse
from huggingface_hub import snapshot_download

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    snapshot = snapshot_download(
        "nguyendv02/ViMD_Dataset", repo_type="dataset",
        revision="3a5b30157034e7eadd5c75fae1a820c6f9383398", cache_dir=args.out,
    )
    print("Snapshot:", snapshot)

if __name__ == "__main__":
    main()
