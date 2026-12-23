"""Download VietMed to an external cache; review its license before use.

Usage: python data/download_vietmed.py --out /content/data/vietmed
"""
import argparse
from datasets import load_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = load_dataset("leduckhai/VietMed", revision="3cec171fa8653db0549783a47268f8680014df84", cache_dir=args.out)
    print(ds)

if __name__ == "__main__":
    main()
