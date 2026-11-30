import argparse
import sys
from pathlib import Path

from src.ingestion import run_ingestion


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean and validate Malayalam movie reviews."
    )
    parser.add_argument(
        "--input",
        default="data/raw/malayalam_movie_reviews_raw.csv",
        help="Path to the raw review CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directory for the clean CSV and audit log.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    input_path = project_root / args.input
    output_dir = project_root / args.output_dir

    clean, rejected, total = run_ingestion(str(input_path), str(output_dir))
    if not input_path.is_file():
        return 1

    print("\nPIPELINE SUMMARY")
    print(f"  Total records: {total}")
    print(f"  Clean records: {len(clean)}")
    print(f"  Rejected:      {len(rejected)}")
    print(f"  Clean CSV:     {output_dir / 'clean_malayalam_movies.csv'}")
    print(f"  Audit log:     {output_dir / 'movie_reviews_audit.log'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
