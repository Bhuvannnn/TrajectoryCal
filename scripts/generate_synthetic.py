"""Generate synthetic labeled trajectories into data/synthetic/."""

from __future__ import annotations

import argparse
from pathlib import Path

from trajectorycal.features.synthetic import write_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic trajectory dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic"),
        help="Output directory (gitignored)",
    )
    parser.add_argument("--count", type=int, default=100, help="Number of trajectories")
    parser.add_argument("--seed-offset", type=int, default=0, help="Seed offset for trace ids")
    args = parser.parse_args()
    paths = write_synthetic_dataset(args.output, args.count, seed_offset=args.seed_offset)
    print(f"Wrote {len(paths)} trajectories to {args.output.resolve()}")


if __name__ == "__main__":
    main()
