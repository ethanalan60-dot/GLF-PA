"""Generate plant patch preannotations for one species and support budget."""
import argparse
from pathlib import Path
from glf_worker import run_batch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--species", required=True)
    parser.add_argument("--budget", choices=(4, 8, 16), default=16, type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--valid", type=Path, help="Optional validity mask for a single image")
    parser.add_argument("--output", type=Path, required=True, help="New batch directory")
    args = parser.parse_args()
    if args.valid and len(args.images) != 1:
        parser.error("--valid requires exactly one image")
    records = [{"image": str(p.resolve())} for p in args.images]
    if args.valid:
        records[0]["valid"] = str(args.valid.resolve())
    request = dict(images=records, species=args.species, budget=args.budget,
                   destination=str(args.output.resolve()), device=args.device)
    run_batch(request, ROOT / "models", args.output.with_suffix(".cancel"))


if __name__ == "__main__":
    main()
