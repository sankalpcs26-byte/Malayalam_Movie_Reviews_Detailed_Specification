"""
Standalone Production CLI Entrypoint for Malayalam Movie Review Pipeline.

Orchestrates end-to-end execution across:
    1. src.ingestion  (Q1-Q2): Defensive line-by-line parsing & audit log
    2. src.analyzer   (Q3-Q9): MovieReviewSentimentClassifier & NumPy/Pandas analytics
    3. src.visualizer (Q10-Q12): Matplotlib/Seaborn figures & interactive Plotly HTML
    4. src.web_app    (optional --serve): Live interactive Studio UI & RAG explorer
"""

import argparse
import sys
from pathlib import Path

from src.analyzer import MovieReviewSentimentClassifier
from src.ingestion import run_ingestion
from src.visualizer import (
    build_interactive_dashboard,
    plot_primary_envelope,
    plot_seaborn_statistics,
    plot_top_opinion_words,
)


def parse_args():
    """Parse command-line arguments for the standalone review pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Malayalam Movie Review Sentiment & Morphological Pipeline."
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
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory for generated figures and interactive HTML dashboard.",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=1.0,
        help="Laplace smoothing alpha (> 0) for Multinomial Naive Bayes.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive Malayalam Review Studio & RAG web UI after pipeline completion.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for the Studio web server when --serve is enabled.",
    )
    return parser.parse_args()


def _resolve_path(project_root, raw_arg):
    """Resolve relative paths against the project root while preserving absolute paths."""
    candidate = Path(raw_arg)
    return candidate if candidate.is_absolute() else (project_root / candidate)


def main():
    """Execute the full ingestion, analysis, and visualization pipeline."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    input_path = _resolve_path(project_root, args.input)
    output_dir = _resolve_path(project_root, args.output_dir)
    report_dir = _resolve_path(project_root, args.report_dir)
    figures_dir = report_dir / "figures"

    if not input_path.is_file():
        print(f"[ERROR] Raw input file not found: {input_path}", file=sys.stderr)
        return 1

    print("[1/3] Running Defensive Data Ingestion & Audit (Q1-Q2)...")
    clean, rejected, total = run_ingestion(str(input_path), str(output_dir))
    clean_csv_path = output_dir / "clean_malayalam_movies.csv"
    audit_log_path = output_dir / "movie_reviews_audit.log"

    print("\n[2/3] Running MovieReviewSentimentClassifier & NumPy/Pandas Analytics (Q3-Q9)...")
    classifier = MovieReviewSentimentClassifier(clean_csv_path)
    classifier.load_from_csv()
    summary = classifier.run_full_analysis(smoothing=args.smoothing)
    df_enriched = classifier.get_dataframe()

    nb = summary["naive_bayes"]
    ols = summary["ols_regression"]
    hc = summary["high_confidence_masking"]
    morph = summary["morphology_verification"]
    oov = summary["class_balance_and_oov"]

    print(f"  allclose() verified:     {morph['allclose_verified']}")
    print(f"  Feature matrix shape:    {morph['feature_matrix_shape']} ({morph['feature_matrix_nbytes']} bytes)")
    print(f"  NB Hold-out Accuracy:    {nb['test_accuracy']*100:.2f}% (F1={nb['test_f1']:.3f})")
    print(f"  High-Confidence (>0.90): {hc['high_conf_total_count']} ({hc['high_conf_pct']:.1f}%)")
    print(f"  OLS Intensity R^2:       {ols['r2_score']:.4f} (RMSE={ols['rmse']:.3f})")
    print(
        f"  OOV Rate (Pos / Neg):    "
        f"{oov['oov_by_class']['Positive']['oov_rate_pct']:.2f}% / "
        f"{oov['oov_by_class']['Negative']['oov_rate_pct']:.2f}%"
    )

    print("\n[3/3] Generating Publication Figures & Interactive HTML Dashboard (Q10-Q12)...")
    opinion_figs = plot_top_opinion_words(classifier.get_opinion_log_odds(), figures_dir)
    envelope_fig = plot_primary_envelope(df_enriched, ols, figures_dir)
    seaborn_figs = plot_seaborn_statistics(
        df_enriched, nb["test_confusion_matrix"], figures_dir
    )
    dashboard_path = build_interactive_dashboard(
        df_enriched,
        summary,
        classifier.get_vocab_weights(),
        report_dir / "interactive_dashboard.html",
        audit_summary={"total": total, "accepted": len(clean), "rejected": len(rejected)},
    )

    print("\nPIPELINE SUMMARY")
    print(f"  Total records:       {total}")
    print(f"  Clean records:       {len(clean)}")
    print(f"  Rejected records:    {len(rejected)}")
    print(f"  Clean CSV:           {clean_csv_path}")
    print(f"  Audit log:           {audit_log_path}")
    print(f"  Figures generated:   {len(opinion_figs) + 1 + len(seaborn_figs)} PNGs in {figures_dir}")
    print(f"  Primary envelope:    {envelope_fig}")
    print(f"  Interactive HTML:    {dashboard_path}")

    if args.serve:
        from src.web_app import serve_studio

        serve_studio(clean_csv_path, report_dir, port=args.port)

    return 0


if __name__ == "__main__":
    sys.exit(main())
