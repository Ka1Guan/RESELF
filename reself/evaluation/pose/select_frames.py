import argparse
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a deterministic EE4D frame-selection file for geometry and motion evaluation."
    )
    parser.add_argument("--root", type=Path, required=True, help="EE4D split root.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=80)
    parser.add_argument("--step-max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def list_numeric_pngs(rgb_dir):
    indexed = []
    for path in rgb_dir.glob("*.png"):
        try:
            frame_id = int(path.stem)
        except ValueError:
            continue
        indexed.append((frame_id, path.name))
    return [name for _, name in sorted(indexed)]


def select_frame_names(names, frame_count, step_max, rng):
    if len(names) <= frame_count:
        return names
    max_step = max(1, min(step_max, (len(names) - 1) // max(1, frame_count - 1)))
    step = rng.randint(1, max_step)
    max_start = len(names) - 1 - (frame_count - 1) * step
    start = rng.randint(0, max_start)
    return [names[start + index * step] for index in range(frame_count)]


def main():
    args = parse_args()
    if args.frame_count < 1:
        raise ValueError("--frame-count must be positive")
    if args.step_max < 1:
        raise ValueError("--step-max must be positive")
    if not args.root.is_dir():
        raise FileNotFoundError(f"EE4D split root not found: {args.root}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output}. Use --overwrite to replace it.")

    rng = random.Random(args.seed)
    rows = []
    for sequence_dir in sorted(path for path in args.root.iterdir() if path.is_dir()):
        names = list_numeric_pngs(sequence_dir / "rgb")
        if not names:
            continue
        selected = select_frame_names(names, args.frame_count, args.step_max, rng)
        rows.append(f"{sequence_dir.name}\t{','.join(selected)}")

    if not rows:
        raise RuntimeError(f"No numeric PNG frames found under {args.root}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} sequences to {args.output}")


if __name__ == "__main__":
    main()
