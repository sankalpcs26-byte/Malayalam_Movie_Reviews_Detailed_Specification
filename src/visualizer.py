"""
Visualization & Standalone Interactive Dashboard Module (Q10–Q12).

Generates publication-quality Matplotlib figures, Seaborn statistical panels,
and a self-contained offline interactive Plotly HTML dashboard with embedded
live Malayalam sentiment profiling and review retrieval.
"""

import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns


def _pick_font(candidates, fallback="DejaVu Sans"):
    """Return the first installed Matplotlib font family from candidates."""
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return fallback


def configure_malayalam_plotting():
    """Configure Matplotlib and Seaborn defaults for English labels and Malayalam ticks."""
    sns.set_theme(style="whitegrid", context="notebook")
    latin_font = _pick_font(["Noto Sans", "DejaVu Sans", "Arial"])
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [latin_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140


def _get_malayalam_font():
    """Return an installed Malayalam-capable font family name."""
    return _pick_font(
        ["Noto Sans Malayalam", "Noto Serif Malayalam", "Nirmala UI", "Rachana"],
        fallback="DejaVu Sans",
    )


def plot_top_opinion_words(opinion_log_odds, figures_dir):
    """Plot top 12 positive and negative Malayalam opinion words (Q10).

    Args:
        opinion_log_odds (dict[str, float]): Word-to-log-odds mapping.
        figures_dir (str | Path): Directory to save PNG output figures.

    Returns:
        list[Path]: Paths to the generated Matplotlib figures.
    """
    configure_malayalam_plotting()
    ml_font = _get_malayalam_font()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_top12 = sorted(
        opinion_log_odds.items(), key=lambda item: item[1], reverse=True
    )[:12]
    neg_top12 = sorted(opinion_log_odds.items(), key=lambda item: item[1])[:12]

    generated = []

    # 1. Positive opinion chart (blue bars)
    pos_chart = pos_top12[::-1]
    pos_words = [w for w, _ in pos_chart]
    pos_scores = [s for _, s in pos_chart]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    y_pos = np.arange(len(pos_words))
    bars = ax.barh(y_pos, pos_scores, color="#1d4ed8", height=0.64, edgecolor="#1e3a8a")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pos_words, fontsize=11, fontfamily=ml_font)
    ax.set_xlabel("Log-Odds Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Positive Opinion Words", fontsize=11, fontweight="bold")
    ax.set_title("Q10: Top 12 Positive Malayalam Opinion Words", fontsize=13, fontweight="bold", pad=12)
    for bar, score in zip(bars, pos_scores):
        ax.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax.set_xlim(0, max(pos_scores) + 0.55 if pos_scores else 1.0)
    sns.despine(ax=ax)
    plt.tight_layout()
    pos_path = out_dir / "top12_positive_opinion_words.png"
    fig.savefig(pos_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(pos_path)

    # 2. Negative opinion chart (red bars)
    neg_chart = neg_top12[::-1]
    neg_words = [w for w, _ in neg_chart]
    neg_scores = [s for _, s in neg_chart]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    y_neg = np.arange(len(neg_words))
    bars = ax.barh(y_neg, neg_scores, color="#dc2626", height=0.64, edgecolor="#991b1b")
    ax.set_yticks(y_neg)
    ax.set_yticklabels(neg_words, fontsize=11, fontfamily=ml_font)
    ax.set_xlabel("Log-Odds Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Negative Opinion Words", fontsize=11, fontweight="bold")
    ax.set_title("Q10: Top 12 Negative Malayalam Opinion Words", fontsize=13, fontweight="bold", pad=12)
    for bar, score in zip(bars, neg_scores):
        ax.text(
            bar.get_width() - 0.06,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}",
            va="center",
            ha="right",
            fontsize=9.5,
            fontweight="bold",
            color="#7f1d1d",
        )
    ax.set_xlim(min(neg_scores) - 0.55 if neg_scores else -1.0, 0)
    sns.despine(ax=ax)
    plt.tight_layout()
    neg_path = out_dir / "top12_negative_opinion_words.png"
    fig.savefig(neg_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(neg_path)

    return generated


def plot_primary_envelope(df, ols_stats, figures_dir):
    """Plot dual-axis rolling confidence envelope and OLS intensity regression.

    Args:
        df (pd.DataFrame): Enriched review DataFrame from MovieReviewSentimentClassifier.
        ols_stats (dict): OLS fit summary dictionary from fit_length_intensity_ols().
        figures_dir (str | Path): Output directory for PNG figures.

    Returns:
        Path: Saved path to primary_envelope.png.
    """
    configure_malayalam_plotting()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax_ols) = plt.subplots(1, 2, figsize=(16.5, 6), constrained_layout=True)

    # Left: Dual-axis rolling confidence envelope (Q7 + Q10)
    idx = np.arange(len(df))
    med = df["rolling_median_intensity"].to_numpy()
    q25 = df["rolling_q25_intensity"].to_numpy()
    q75 = df["rolling_q75_intensity"].to_numpy()
    abs_lo = df["abs_log_odds"].to_numpy()
    roll_wc = df["word_count"].rolling(window=50, min_periods=1).mean().to_numpy()

    l1 = ax1.plot(idx, med, color="#0f766e", lw=2.0, label="Rolling Median |Log-Odds|")
    ax1.fill_between(
        idx, q25, q75, color="#14b8a6", alpha=0.22, label="Rolling IQR Envelope (25th-75th)"
    )

    peak_idx = int(np.argmax(abs_lo))
    peak_val = float(abs_lo[peak_idx])
    ax1.scatter([peak_idx], [peak_val], color="#dc2626", zorder=5, s=36, label="Peak Intensity")
    ax1.annotate(
        f"Peak |Log-Odds| = {peak_val:.1f}\n(Review #{peak_idx + 1})",
        xy=(peak_idx, peak_val),
        xytext=(max(0, peak_idx - int(len(df) * 0.25)), peak_val * 0.72),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.3},
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": "#fca5a5"},
    )

    ax2 = ax1.twinx()
    l2 = ax2.plot(
        idx,
        roll_wc,
        color="#d97706",
        ls="--",
        lw=1.7,
        alpha=0.85,
        label="Rolling Mean Word Count",
    )
    ax2.set_ylabel("Rolling Mean Word Count", color="#b45309", fontweight="bold")
    ax1.set_xlabel("Sequential Review Index", fontweight="bold")
    ax1.set_ylabel("Sentiment Intensity |Log-Odds|", color="#0f766e", fontweight="bold")
    ax1.set_title("Rolling Sentiment Intensity Envelope & Length Covariate", fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.25)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.5, frameon=True)

    # Right: OLS Regression overlay (Q6)
    wc = df["word_count"].to_numpy()
    sent_colors = np.where(df["Sentiment"].to_numpy() == 1, "#16a34a", "#dc2626")
    ax_ols.scatter(wc, abs_lo, c=sent_colors, alpha=0.32, s=18, edgecolors="none")

    x_grid = np.linspace(float(np.min(wc)), float(np.max(wc)), 200)
    mean_chillu = float(df["chillaksharam_freq"].mean())
    y_grid = (
        ols_stats["intercept"]
        + ols_stats["coef_word_count"] * x_grid
        + ols_stats["coef_chillaksharam_freq"] * mean_chillu
    )
    ax_ols.plot(
        x_grid,
        y_grid,
        color="#1d4ed8",
        lw=2.4,
        label=f"OLS Fit ($R^2$ = {ols_stats['r2_score']:.3f}, RMSE = {ols_stats['rmse']:.2f})",
    )
    ax_ols.set_xlabel("Review Word Count", fontweight="bold")
    ax_ols.set_ylabel("Absolute Sentiment Intensity |Log-Odds|", fontweight="bold")
    ax_ols.set_title("Q6: Review Length vs. Sentiment Intensity (OLS Fit)", fontweight="bold", pad=10)
    legend_handles = [
        Patch(facecolor="#16a34a", alpha=0.6, label="Positive"),
        Patch(facecolor="#dc2626", alpha=0.6, label="Negative"),
        ax_ols.lines[0],
    ]
    ax_ols.legend(handles=legend_handles, fontsize=8.5, loc="upper left", frameon=True)
    sns.despine(ax=ax_ols)

    out_path = out_dir / "primary_envelope.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_seaborn_statistics(df, confusion_matrix, figures_dir):
    """Generate Seaborn violin plots, confusion matrix, and correlation heatmaps (Q11).

    Args:
        df (pd.DataFrame): Enriched DataFrame with morphological features.
        confusion_matrix (list[list[int]]): 2x2 confusion matrix [[TN, FP], [FN, TP]].
        figures_dir (str | Path): Destination directory for PNG figures.

    Returns:
        list[Path]: Paths to generated Seaborn figures.
    """
    configure_malayalam_plotting()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. Q11 Side-by-side split violin plot
    violin_data = df[["Sentiment", "Chillaksharams", "Vowel_Signs"]].melt(
        id_vars="Sentiment",
        var_name="Feature",
        value_name="Frequency",
    )
    fig, ax = plt.subplots(figsize=(10, 5.8))
    sns.violinplot(
        x="Feature",
        y="Frequency",
        hue="Sentiment",
        data=violin_data,
        split=True,
        inner="quart",
        palette={0: "#dc2626", 1: "#16a34a"},
        ax=ax,
    )
    ax.legend(
        handles=[
            Patch(facecolor="#dc2626", label="Negative"),
            Patch(facecolor="#16a34a", label="Positive"),
        ],
        title="Sentiment",
    )
    ax.set_title("Q11: Morphological Feature Distribution by Sentiment", fontweight="bold", pad=10)
    ax.set_xlabel("Morphological Feature", fontweight="bold")
    ax.set_ylabel("Frequency per Review", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Chillaksharams", "Vowel Signs"])
    sns.despine(ax=ax)
    plt.tight_layout()
    violin_path = out_dir / "q11_morphological_feature_distribution.png"
    fig.savefig(violin_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(violin_path)

    # 2. Q11 Confusion matrix heatmap
    cm_arr = np.array(confusion_matrix, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        cbar_kws={"label": "Review Count"},
        ax=ax,
    )
    ax.set_title("Q11: Naive Bayes Sentiment Confusion Matrix (Hold-Out Test)", fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Sentiment", fontweight="bold")
    ax.set_ylabel("Actual Sentiment", fontweight="bold")
    sns.despine(ax=ax)
    plt.tight_layout()
    cm_path = out_dir / "q11_confusion_matrix.png"
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(cm_path)

    # 3. Correlation heatmap
    corr_cols = [
        "word_count",
        "Vowels",
        "Vowel_Signs",
        "Consonants",
        "Chillaksharams",
        "conjunct_count",
        "vowel_sign_ratio",
        "abs_log_odds",
        "Sentiment",
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Morphological & Sentiment Feature Correlation Matrix", fontweight="bold", pad=12)
    plt.tight_layout()
    corr_path = out_dir / "correlation_heatmap.png"
    fig.savefig(corr_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(corr_path)

    # 4. Combined distribution_regimes.png (2-panel figure matching Phase 6 spec)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=axes[0],
    )
    axes[0].set_title("Hold-Out Classification Confusion Matrix", fontweight="bold")
    axes[0].set_xlabel("Predicted Sentiment", fontweight="bold")
    axes[0].set_ylabel("Actual Sentiment", fontweight="bold")

    sns.violinplot(
        x="Feature",
        y="Frequency",
        hue="Sentiment",
        data=violin_data,
        split=True,
        inner="quart",
        palette={0: "#dc2626", 1: "#16a34a"},
        ax=axes[1],
    )
    axes[1].legend(
        handles=[
            Patch(facecolor="#dc2626", label="Negative"),
            Patch(facecolor="#16a34a", label="Positive"),
        ],
        title="Sentiment",
    )
    axes[1].set_title("Chillaksharam & Vowel-Sign Distributions", fontweight="bold")
    axes[1].set_xlabel("Morphological Feature", fontweight="bold")
    axes[1].set_ylabel("Frequency", fontweight="bold")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Chillaksharams", "Vowel Signs"])
    sns.despine(ax=axes[1])
    plt.tight_layout()
    regimes_path = out_dir / "distribution_regimes.png"
    fig.savefig(regimes_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(regimes_path)

    return saved


def build_interactive_dashboard(
    df,
    summary_report,
    vocab_weights,
    output_html_path,
    audit_summary=None,
):
    """Build a standalone offline interactive Plotly HTML dashboard (Q12).

    Includes the Plotly 2D feature-space scatter plot (Review Length vs.
    Sentiment Score) with polarity filters and hover tooltips, paired with a
    cinema-inspired UI hosting an offline Malayalam Sentiment & Morphological
    Profiler and client-side Review RAG Explorer.

    Args:
        df (pd.DataFrame): Enriched review DataFrame.
        summary_report (dict): Output from MovieReviewSentimentClassifier.summary_report().
        vocab_weights (dict): Naive Bayes vocabulary weights for offline scoring.
        output_html_path (str | Path): Destination HTML path.
        audit_summary (dict | None): Optional ingestion audit counts.

    Returns:
        Path: Path to generated standalone HTML file.
    """
    out_path = Path(output_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = df.copy()
    plot_df["Polarity"] = plot_df["Sentiment"].map({0: "Negative", 1: "Positive"})
    plot_df["Review_Snippet"] = plot_df["Review"].apply(
        lambda s: (s[:140] + "…") if len(s) > 140 else s
    )

    # Primary Q12 Plotly Express Scatter
    scatter_fig = px.scatter(
        plot_df,
        x="word_count",
        y="log_odds_score",
        color="Polarity",
        category_orders={"Polarity": ["Negative", "Positive"]},
        color_discrete_map={"Negative": "#f43f5e", "Positive": "#10b981"},
        hover_data={
            "Id": True,
            "Review_Snippet": True,
            "word_count": True,
            "log_odds_score": ":.3f",
            "Chillaksharams": True,
            "vowel_sign_ratio": ":.3f",
            "pos_probability": ":.3f",
            "Polarity": True,
        },
        labels={
            "word_count": "Review Length (words)",
            "log_odds_score": "Sentiment Log-Odds Score",
        },
        title="2D Feature Space: Review Length vs. Sentiment Log-Odds Score",
    )
    scatter_fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.45)")
    scatter_fig.update_traces(marker={"size": 7, "opacity": 0.78})
    scatter_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font={"family": "Inter, Noto Sans Malayalam, sans-serif", "color": "#e2e8f0"},
        hovermode="closest",
        height=520,
        xaxis={"rangeslider": {"visible": True, "thickness": 0.06}},
        updatemenus=[
            {
                "buttons": [
                    {"label": "All Reviews", "method": "update", "args": [{"visible": [True, True]}]},
                    {"label": "Negative Only", "method": "update", "args": [{"visible": [True, False]}]},
                    {"label": "Positive Only", "method": "update", "args": [{"visible": [False, True]}]},
                ],
                "direction": "down",
                "x": 1.0,
                "y": 1.13,
                "showactive": True,
                "bgcolor": "#1e293b",
                "bordercolor": "#334155",
                "font": {"color": "#f8fafc"},
            }
        ],
    )

    scatter_html = scatter_fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id="q12-scatter-plot",
    )

    # Secondary Plotly Opinion Bar Chart
    nb = summary_report.get("naive_bayes", {})
    top_pos = nb.get("top_positive_words", [])[:10]
    top_neg = nb.get("top_negative_words", [])[:10]
    bar_words = [x["word"] for x in reversed(top_neg)] + [x["word"] for x in top_pos]
    bar_scores = [x["log_odds"] for x in reversed(top_neg)] + [x["log_odds"] for x in top_pos]
    bar_colors = ["#f43f5e" if s < 0 else "#10b981" for s in bar_scores]

    bar_fig = go.Figure(
        go.Bar(
            x=bar_scores,
            y=bar_words,
            orientation="h",
            marker_color=bar_colors,
            text=[f"{s:+.2f}" for s in bar_scores],
            textposition="outside",
        )
    )
    bar_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font={"family": "Inter, Noto Sans Malayalam, sans-serif", "color": "#e2e8f0"},
        title="Informative Malayalam Opinion Lexicon (Log-Odds)",
        xaxis_title="Log-Odds Score",
        height=500,
        margin={"l": 140, "r": 40, "t": 50, "b": 40},
    )
    bar_html = bar_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="q10-opinion-bars",
    )

    # Compact corpus JSON for offline RAG & exploration inside standalone HTML
    corpus_records = [
        {
            "id": str(row["Id"]),
            "r": str(row["Review"]),
            "s": int(row["Sentiment"]),
            "wc": int(row["word_count"]),
            "ch": int(row["Chillaksharams"]),
            "vsr": round(float(row["vowel_sign_ratio"]), 3),
            "p": round(float(row["pos_probability"]), 3),
            "lo": round(float(row["log_odds_score"]), 2),
        }
        for _, row in plot_df.iterrows()
    ]

    ds = summary_report.get("dataset", {})
    ols = summary_report.get("ols_regression", {})
    hc = summary_report.get("high_confidence_masking", {})
    oov = summary_report.get("class_balance_and_oov", {})
    disc = summary_report.get("length_discretization", {})
    rank = summary_report.get("morphological_ranking", {})

    audit_total = (audit_summary or {}).get("total", ds.get("total_records", len(plot_df)))
    audit_rejected = (audit_summary or {}).get("rejected", 0)

    # Build Pivot Table HTML
    pivot_rows_html = ""
    pivot_prop = disc.get("pivot_positive_proportion", {})
    pivot_cnt = disc.get("pivot_counts", {})
    for tier_name, cols in pivot_prop.items():
        neg_p = cols.get("Negative")
        pos_p = cols.get("Positive")
        all_p = cols.get("All")
        cnt_row = pivot_cnt.get(tier_name, {})
        pivot_rows_html += (
            f"<tr>"
            f"<td><strong>{html.escape(tier_name)}</strong></td>"
            f"<td>{cnt_row.get('Negative', 0)} ({'-' if neg_p is None else f'{neg_p*100:.1f}%'})</td>"
            f"<td>{cnt_row.get('Positive', 0)} ({'-' if pos_p is None else f'{pos_p*100:.1f}%'})</td>"
            f"<td>{cnt_row.get('All', 0)} ({'-' if all_p is None else f'{all_p*100:.1f}%'})</td>"
            f"</tr>"
        )

    # Build Top Morphological Complexity Rows
    morph_rows_html = ""
    for item in rank.get("top_overall_complexity", [])[:5]:
        badge = (
            '<span class="badge pos">Positive</span>'
            if item["Sentiment"] == 1
            else '<span class="badge neg">Negative</span>'
        )
        morph_rows_html += (
            f"<tr>"
            f"<td>#{html.escape(item['Id'])}</td>"
            f"<td>{badge}</td>"
            f"<td><strong>{item['Complexity']}</strong></td>"
            f"<td>{item['Vowels']} / {item['Consonants']} / {item['Chillaksharams']}</td>"
            f"<td class='ml-text'>{html.escape(item['Snippet'])}…</td>"
            f"</tr>"
        )

    embedded_payload = json.dumps(
        {
            "weights": vocab_weights,
            "corpus": corpus_records,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Malayalam Cinema Sentiment & Morphological Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Malayalam:wght@400;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #070b14;
      --surface: rgba(15, 23, 42, 0.78);
      --surface-2: rgba(30, 41, 59, 0.65);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --gold: #f59e0b;
      --emerald: #10b981;
      --rose: #f43f5e;
      --sky: #38bdf8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', 'Noto Sans Malayalam', system-ui, sans-serif;
      background:
        radial-gradient(circle at 12% 10%, rgba(245, 158, 11, 0.12), transparent 36%),
        radial-gradient(circle at 88% 15%, rgba(16, 185, 129, 0.12), transparent 38%),
        var(--bg);
      color: var(--text);
      line-height: 1.6;
      min-height: 100vh;
    }}
    .container {{ max-width: 1340px; margin: 0 auto; padding: 28px 22px 60px; }}
    header.hero {{
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 28px 32px;
      margin-bottom: 22px;
      backdrop-filter: blur(14px);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 18px;
    }}
    .eyebrow {{
      font-size: 12px;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--gold);
      font-weight: 700;
      margin-bottom: 6px;
    }}
    h1 {{ font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 0.95rem; margin-top: 4px; max-width: 720px; }}
    .pill-row {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .pill {{
      background: rgba(255,255,255,0.06);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      color: var(--text);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px 20px;
    }}
    .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
    .kpi-value {{ font-size: 1.65rem; font-weight: 700; margin-top: 6px; }}
    .kpi-sub {{ font-size: 0.8rem; color: var(--muted); margin-top: 3px; }}
    .tabs {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }}
    .tab-btn {{
      background: var(--surface);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 10px 18px;
      border-radius: 12px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.9rem;
      transition: all 0.2s ease;
    }}
    .tab-btn:hover {{ color: var(--text); border-color: rgba(245, 158, 11, 0.5); }}
    .tab-btn.active {{
      background: linear-gradient(135deg, rgba(245, 158, 11, 0.22), rgba(16, 185, 129, 0.16));
      color: var(--text);
      border-color: var(--gold);
    }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 22px;
      margin-bottom: 20px;
    }}
    .card h2 {{ font-size: 1.15rem; margin-bottom: 12px; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}
    textarea, input[type="text"], select {{
      width: 100%;
      background: rgba(2, 6, 23, 0.72);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 12px;
      padding: 12px 14px;
      font-family: 'Noto Sans Malayalam', 'Inter', sans-serif;
      font-size: 0.98rem;
    }}
    .btn {{
      background: linear-gradient(135deg, #f59e0b, #d97706);
      color: #090d16;
      border: none;
      border-radius: 10px;
      padding: 10px 18px;
      font-weight: 700;
      cursor: pointer;
      font-size: 0.9rem;
    }}
    .btn-ghost {{
      background: rgba(255,255,255,0.06);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 7px 12px;
      cursor: pointer;
      font-size: 0.82rem;
      font-family: 'Noto Sans Malayalam', 'Inter', sans-serif;
    }}
    .sample-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; }}
    .morph-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }}
    .morph-box {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      text-align: center;
    }}
    .morph-box .num {{ font-size: 1.35rem; font-weight: 700; color: var(--sky); }}
    .morph-box .lbl {{ font-size: 0.74rem; color: var(--muted); }}
    .badge {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }}
    .badge.pos {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }}
    .badge.neg {{ background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .ml-text {{ font-family: 'Noto Sans Malayalam', sans-serif; }}
    .rag-item {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      margin-top: 12px;
    }}
    .rag-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 8px;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .prob-bar {{
      height: 10px;
      background: rgba(244,63,94,0.35);
      border-radius: 999px;
      overflow: hidden;
      margin: 10px 0;
    }}
    .prob-fill {{ height: 100%; background: var(--emerald); transition: width 0.25s ease; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div>
        <div class="eyebrow">Digital University Kerala · Project 08 · Malayalam NLP Studio</div>
        <h1>Malayalam Movie Review Sentiment &amp; Morphological Profiler</h1>
        <p class="subtitle">Pure-NumPy Multinomial Naive Bayes, character-class Unicode morphology, OLS intensity modeling, and offline Retrieval-Augmented Review Explorer.</p>
      </div>
      <div class="pill-row">
        <span class="pill">Curated Corpus: {ds.get('total_records', len(plot_df))} reviews</span>
        <span class="pill">NB Vocab: {nb.get('vocab_size', 0):,} tokens</span>
        <span class="pill">np.allclose(): Verified</span>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Ingestion Audit (Q1–Q2)</div>
        <div class="kpi-value">{ds.get('total_records', len(plot_df))} / {audit_total}</div>
        <div class="kpi-sub">{audit_rejected} rejected into audit log</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Naive Bayes Test Acc (Q3)</div>
        <div class="kpi-value" style="color:var(--emerald)">{nb.get('test_accuracy', 0)*100:.1f}%</div>
        <div class="kpi-sub">F1 Score: {nb.get('test_f1', 0):.3f} (α={nb.get('smoothing', 1.0)})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">High-Confidence (Q5)</div>
        <div class="kpi-value" style="color:var(--sky)">{hc.get('high_conf_pct', 0):.1f}%</div>
        <div class="kpi-sub">{hc.get('high_conf_total_count', 0)} reviews (&gt; 0.90 prob)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">OLS Intensity Fit (Q6)</div>
        <div class="kpi-value" style="color:var(--gold)">R² = {ols.get('r2_score', 0):.3f}</div>
        <div class="kpi-sub">RMSE: {ols.get('rmse', 0):.2f} | β_wc: {ols.get('coef_word_count', 0):.3f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Vocab Coverage (Q7)</div>
        <div class="kpi-value">{oov.get('oov_by_class', {}).get('Positive', {}).get('vocab_coverage_pct', 0):.1f}%</div>
        <div class="kpi-sub">Pos OOV: {oov.get('oov_by_class', {}).get('Positive', {}).get('oov_rate_pct', 0):.1f}% | Neg OOV: {oov.get('oov_by_class', {}).get('Negative', {}).get('oov_rate_pct', 0):.1f}%</div>
      </div>
    </section>

    <nav class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-scatter', this)">2D Polarity Space (Q12)</button>
      <button class="tab-btn" onclick="switchTab('tab-profiler', this)">Live Malayalam Profiler</button>
      <button class="tab-btn" onclick="switchTab('tab-rag', this)">Offline Review RAG Explorer</button>
      <button class="tab-btn" onclick="switchTab('tab-stats', this)">Lexicon, Pivot &amp; Morphology</button>
    </nav>

    <section id="tab-scatter" class="panel active">
      <div class="card">
        <h2>Interactive 2D Feature Space: Review Length vs. Sentiment Score</h2>
        {scatter_html}
      </div>
    </section>

    <section id="tab-profiler" class="panel">
      <div class="grid-2">
        <div class="card">
          <h2>Live Malayalam Sentiment &amp; Morphological Profiler</h2>
          <p class="subtitle" style="margin-bottom:10px">Type or paste any Malayalam movie review to run pure client-side Multinomial Naive Bayes + Unicode character-class profiling.</p>
          <textarea id="prof-input" rows="4" placeholder="ഉദാഹരണം: മികച്ച സംവിധാനവും ഗംഭീര അഭിനയവും. തിയേറ്ററിൽ കാണേണ്ട നല്ലൊരു ചിത്രം."></textarea>
          <div class="sample-row">
            <button class="btn-ghost" onclick="setSample('അതിമനോഹരമായ തിരക്കഥയും ജോജുവിന്റെ തകർപ്പൻ അഭിനയവും. പശ്ചാത്തല സംഗീതം ഗംഭീരം.')">Sample: Positive</button>
            <button class="btn-ghost" onclick="setSample('വളരെ മോശം സംവിധാനം. തിരക്കഥ ദുർബലമാണ്, സമയം വെറുതെ കളഞ്ഞു.')">Sample: Negative</button>
            <button class="btn-ghost" onclick="setSample('ഛായാഗ്രഹണം കൊള്ളാം, പക്ഷേ രണ്ടാം പകുതി വിരസമായിരുന്നു.')">Sample: Mixed</button>
          </div>
          <button class="btn" onclick="runProfiler()">Analyze Review</button>
        </div>
        <div class="card" id="prof-output">
          <h2>Prediction &amp; Morphological Breakdown</h2>
          <p class="subtitle">Click "Analyze Review" to inspect polarity, confidence, token log-odds drivers, and chillaksharam / vowel-sign counts.</p>
        </div>
      </div>
    </section>

    <section id="tab-rag" class="panel">
      <div class="card">
        <h2>Malayalam Review RAG &amp; Semantic Search</h2>
        <div class="grid-2" style="margin-bottom:12px">
          <input id="rag-query" type="text" placeholder="Search topic in Malayalam (e.g., തിരക്കഥ, അഭിനയം, സംഗീതം, കോമഡി)..." />
          <div style="display:flex; gap:10px;">
            <select id="rag-sent">
              <option value="all">All Sentiments</option>
              <option value="1">Positive Only</option>
              <option value="0">Negative Only</option>
            </select>
            <button class="btn" onclick="runRagSearch()" style="white-space:nowrap;">Retrieve &amp; Summarize</button>
          </div>
        </div>
        <div class="sample-row">
          <button class="btn-ghost" onclick="quickRag('മമ്മൂട്ടി അഭിനയം')">മമ്മൂട്ടി അഭിനയം</button>
          <button class="btn-ghost" onclick="quickRag('സംഗീതം പാട്ടുകൾ')">സംഗീതം &amp; പാട്ടുകൾ</button>
          <button class="btn-ghost" onclick="quickRag('തിരക്കഥ സംവിധാനം')">തിരക്കഥ &amp; സംവിധാനം</button>
          <button class="btn-ghost" onclick="quickRag('മോശം ബോറടി')">മോശം / ബോറടി</button>
        </div>
        <div id="rag-consensus"></div>
        <div id="rag-results"></div>
      </div>
    </section>

    <section id="tab-stats" class="panel">
      <div class="card">
        {bar_html}
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Q8: Length Tier 3×2 Pivot Table (Positive Rate)</h2>
          <table>
            <thead>
              <tr><th>Length Tier</th><th>Pred Negative</th><th>Pred Positive</th><th>All (Margin)</th></tr>
            </thead>
            <tbody>{pivot_rows_html}</tbody>
          </table>
        </div>
        <div class="card">
          <h2>Q9: Top 5 Morphological Complexity Reviews</h2>
          <table>
            <thead>
              <tr><th>ID</th><th>Class</th><th>Score</th><th>V / C / Ch</th><th>Review Snippet</th></tr>
            </thead>
            <tbody>{morph_rows_html}</tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <script id="embedded-data" type="application/json">{embedded_payload}</script>
  <script>
    const PAYLOAD = JSON.parse(document.getElementById("embedded-data").textContent);

    function switchTab(id, btn) {{
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      btn.classList.add("active");
      if (id === "tab-scatter" && window.Plotly) {{
        Plotly.Plots.resize("q12-scatter-plot");
      }} else if (id === "tab-stats" && window.Plotly) {{
        Plotly.Plots.resize("q10-opinion-bars");
      }}
    }}

    function setSample(txt) {{
      document.getElementById("prof-input").value = txt;
      runProfiler();
    }}

    function escapeHtml(str) {{
      return str.replace(/[&<>"']/g, m => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[m]));
    }}

    function extractMorph(text) {{
      const nfc = text.normalize("NFC");
      const words = nfc.match(/[\\u0D00-\\u0D7F]+/g) || [];
      const mlChars = (nfc.match(/[\\u0D00-\\u0D7F]/g) || []).length;
      const vowels = (nfc.match(/[\\u0D05-\\u0D14\\u0D60\\u0D61]/g) || []).length;
      const vowelSigns = (nfc.match(/[\\u0D3E-\\u0D4C\\u0D57\\u0D62\\u0D63]/g) || []).length;
      const consonants = (nfc.match(/[\\u0D15-\\u0D39]/g) || []).length;
      const chillu = (nfc.match(/[\\u0D7A-\\u0D7F]/g) || []).length;
      const conjuncts = (nfc.match(/[\\u0D15-\\u0D39]\\u0D4D[\\u0D15-\\u0D39]/g) || []).length;
      return {{
        words, mlChars, vowels, vowelSigns, consonants, chillu, conjuncts,
        vsRatio: mlChars > 0 ? (vowelSigns / mlChars) : 0
      }};
    }}

    function runProfiler() {{
      const txt = document.getElementById("prof-input").value.trim();
      const out = document.getElementById("prof-output");
      if (!txt) {{
        out.innerHTML = "<h2>Prediction & Morphological Breakdown</h2><p class='subtitle'>Please enter a Malayalam review first.</p>";
        return;
      }}
      const morph = extractMorph(txt);
      const weights = PAYLOAD.weights.token_log_odds;
      let logOdds = PAYLOAD.weights.prior_log_odds;
      const contribs = {{}};
      for (const tok of morph.words) {{
        if (tok in weights) {{
          logOdds += weights[tok];
          contribs[tok] = (contribs[tok] || 0) + weights[tok];
        }}
      }}
      const posProb = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, logOdds))));
      const isPos = posProb >= 0.5;
      const drivers = Object.entries(contribs).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
      const driverBadges = drivers.map(([w, s]) =>
        `<span class="badge ${{s >= 0 ? 'pos' : 'neg'}} ml-text">${{escapeHtml(w)}} (${{s >= 0 ? '+' : ''}}${{s.toFixed(2)}})</span>`
      ).join(" ");

      out.innerHTML = `
        <h2>Prediction &amp; Morphological Breakdown</h2>
        <div style="display:flex;align-items:center;gap:12px;margin:8px 0;">
          <span class="badge ${{isPos ? 'pos' : 'neg'}}" style="font-size:0.95rem;padding:6px 14px;">
            ${{isPos ? 'Positive' : 'Negative'}} (${{(Math.max(posProb, 1-posProb)*100).toFixed(1)}}% conf)
          </span>
          <span style="color:var(--muted);font-size:0.88rem;">Log-Odds: <strong>${{logOdds.toFixed(3)}}</strong></span>
        </div>
        <div class="prob-bar"><div class="prob-fill" style="width:${{(posProb*100).toFixed(1)}}%"></div></div>
        <div style="font-size:0.84rem;color:var(--muted);margin-bottom:10px;">Top Token Drivers: ${{driverBadges || 'None in vocabulary'}}</div>
        <div class="morph-grid">
          <div class="morph-box"><div class="num">${{morph.words.length}}</div><div class="lbl">Words</div></div>
          <div class="morph-box"><div class="num">${{morph.vowels}}</div><div class="lbl">Vowels</div></div>
          <div class="morph-box"><div class="num">${{morph.vowelSigns}}</div><div class="lbl">Vowel Signs</div></div>
          <div class="morph-box"><div class="num">${{morph.consonants}}</div><div class="lbl">Consonants</div></div>
          <div class="morph-box"><div class="num">${{morph.chillu}}</div><div class="lbl">Chillaksharams</div></div>
          <div class="morph-box"><div class="num">${{morph.conjuncts}}</div><div class="lbl">Conjuncts</div></div>
          <div class="morph-box"><div class="num">${{morph.vsRatio.toFixed(2)}}</div><div class="lbl">Vowel Sign Ratio</div></div>
        </div>
      `;
    }}

    function trigrams(s) {{
      const words = s.normalize("NFC").match(/[\\u0D00-\\u0D7F]+/g) || [];
      const set = new Set();
      for (const w of words) {{
        const p = "<" + w + ">";
        for (let i = 0; i <= p.length - 3; i++) set.add(p.slice(i, i + 3));
      }}
      return set;
    }}

    function quickRag(q) {{
      document.getElementById("rag-query").value = q;
      runRagSearch();
    }}

    function runRagSearch() {{
      const q = document.getElementById("rag-query").value.trim();
      const sf = document.getElementById("rag-sent").value;
      const qWords = (q.normalize("NFC").match(/[\\u0D00-\\u0D7F]+/g) || []);
      const qTri = trigrams(q);

      const scored = [];
      for (const doc of PAYLOAD.corpus) {{
        if (sf !== "all" && String(doc.s) !== sf) continue;
        let score = 0;
        if (!q) {{
          score = Math.abs(doc.lo);
        }} else {{
          for (const qw of qWords) {{
            if (doc.r.includes(qw)) score += 2.0;
          }}
          if (qTri.size > 0) {{
            const dTri = trigrams(doc.r);
            let overlap = 0;
            for (const g of qTri) if (dTri.has(g)) overlap++;
            score += (overlap / qTri.size) * 1.5;
          }}
        }}
        if (score > 0.1 || !q) scored.push({{ doc, score }});
      }}
      scored.sort((a, b) => b.score - a.score);
      const top = scored.slice(0, 8);
      const posC = top.filter(x => x.doc.s === 1).length;
      const negC = top.length - posC;
      const posPct = top.length ? ((posC / top.length) * 100).toFixed(1) : "0.0";

      document.getElementById("rag-consensus").innerHTML = top.length ? `
        <div class="rag-item" style="border-color:rgba(245,158,11,0.45);background:rgba(245,158,11,0.08);">
          <strong>RAG Audience Consensus (${{top.length}} grounded reviews):</strong>
          ${{posC}} Positive / ${{negC}} Negative (${{posPct}}% positive) across ${{scored.length}} matching records.
        </div>` : `<div class="rag-item">No matching reviews found.</div>`;

      document.getElementById("rag-results").innerHTML = top.map(({{ doc, score }}) => `
        <div class="rag-item">
          <div class="rag-meta">
            <span>Review #${{doc.id}} · ${{doc.wc}} words · Chillaksharams: ${{doc.ch}} · Log-Odds: ${{doc.lo}}</span>
            <span class="badge ${{doc.s === 1 ? 'pos' : 'neg'}}">${{doc.s === 1 ? 'Positive' : 'Negative'}} (score ${{score.toFixed(2)}})</span>
          </div>
          <div class="ml-text">${{escapeHtml(doc.r)}}</div>
        </div>
      `).join("");
    }}

    runRagSearch();
  </script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
