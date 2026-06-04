"""Download/cache the default tiny Hugging Face model for local experiments."""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model id to download. Defaults to {DEFAULT_MODEL!r}.",
    )
    parser.add_argument(
        "--cache-dir",
        default="models/hf",
        help="Local Hugging Face cache directory. Defaults to models/hf.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_path = snapshot_download(
        repo_id=args.model,
        cache_dir=args.cache_dir,
    )

    print(f"model: {args.model}")
    print(f"cache dir: {args.cache_dir}")
    print(f"local model path: {local_path}")


if __name__ == "__main__":
    main()
