"""Prepare external checkpoint descriptors, then explicitly freeze lab pins."""

import argparse
import json
from pathlib import Path

from gsp_lab_libero import models
from gsp_lab_libero.adapter import write_pins
from guided_streaming_policy.lab import adapters


def prepare_checkpoint(name: str, path: Path) -> Path:
    """Hash a local checkpoint; HF models must use the pinned snapshot directory."""
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"Missing checkpoint directory {path}")
    document = {"path": str(path), "sha256": adapters.path_checksum(path)}
    key = models.ASSETS[name][0]
    if key in models.REVISIONS:
        (repo, revision) = models.REVISIONS[key]
        if path.name != revision or path.parent.name != "snapshots":
            raise ValueError("Use the HF snapshot downloaded at the pinned immutable revision")
        document.update(repo_id=repo, revision=revision)
    destination = models.manifest_path(name)
    adapters.write_report_file(destination, json.dumps(document, indent=2))
    return Path(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=tuple(models.ASSETS))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Download the pinned HF snapshot")
    parser.add_argument(
        "--write-pins", action="store_true", help="Freeze descriptors after preparing assets"
    )
    args = parser.parse_args()
    if args.policy:
        path = args.checkpoint_dir
        if args.download:
            from huggingface_hub import snapshot_download

            key = models.ASSETS[args.policy][0]
            if key not in models.REVISIONS:
                parser.error(
                    "Native openpi checkpoints must be obtained using upstream instructions"
                )
            (repo, revision) = models.REVISIONS[key]
            path = Path(snapshot_download(repo, revision=revision))
        if path is None:
            parser.error("Supply --checkpoint-dir or --download")
        prepare_checkpoint(args.policy, path)
    elif not args.write_pins:
        parser.error("Supply --policy or --write-pins")
    if args.write_pins:
        write_pins()


if __name__ == "__main__":
    main()
