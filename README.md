# Project 08: Malayalam Movie Review Sentiment Polarity & Morphological Profiler

[![Course](https://img.shields.io/badge/Course-Programming%20in%20Python-blue.svg)](https://duk.ac.in)
[![Python](https://img.shields.io/badge/Python-3.11%2B-brightgreen.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 1. Project Overview & Domain Context

- **Institution:** Digital University Kerala (MTech AI / MSc AI)
- **Course:** M4010104 / M4020104 — Programming in Python | **Instructor:** Dr. Sunil TT
- **Dataset:** Malayalam Movie Review Sentiment Dataset on Kaggle (https://www.kaggle.com/datasets/abhijith7711/malayalam-movie-review-dataset)

## 2. System Architecture & Pipeline Design

```mermaid
flowchart LR
    A["Raw CSV<br/>(1,800 Malayalam Reviews)"] --> B["src/ingestion.py<br/>(Q1–Q2 Bounds & Unicode Audit)"]
    B --> C["data/processed/clean_malayalam_movies.csv<br/>(1,732 Validated Reviews)"]
    B --> D["data/processed/movie_reviews_audit.log<br/>(68 Rejected + Reasons)"]
    C --> E["src/analyzer.py<br/>MovieReviewSentimentClassifier (Q3–Q9)"]
    E --> F["src/visualizer.py<br/>(Q10–Q12 Figures & HTML)"]
    E --> G["src/rag.py + src/web_app.py<br/>(Hybrid BM25/Trigram RAG Studio UI)"]
    F --> H["reports/figures/*.png<br/>reports/interactive_dashboard.html"]
```

## 3. Installation & Environment Setup

```bash
git clone https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification.git
cd Malayalam_Movie_Reviews_Detailed_Specification
python -m venv .venv
source .venv/bin/activate # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Execution Instructions

### A. Running the Standalone Application

```bash
python run_pipeline.py --input data/raw/malayalam_movie_reviews_raw.csv --output-dir data/processed --report-dir reports
```

To also launch the interactive **Malayalam Review Studio & RAG Web UI** (`http://127.0.0.1:8765`):

```bash
python run_pipeline.py --input data/raw/malayalam_movie_reviews_raw.csv --output-dir data/processed --report-dir reports --serve
```

### B. Running the Development Notebook

```bash
jupyter notebook notebooks/development_cycle.ipynb
```

## 5. Key Analytical & Statistical Findings (Q1–Q12 Summary)

| Investigation | Metric / Method | Key Verified Finding |
| :--- | :--- | :--- |
| **Q1–Q2: Ingestion & Audit** | Line-by-line Unicode & length (`>= 15`) filter | **1,800** raw → **1,732** clean (**96.2%**), **68** rejected (duplicates & short reviews) logged to `movie_reviews_audit.log` |
| **Q3: OOP Naive Bayes** | Pure-NumPy Multinomial NB (`smoothing=1.0`) | **81.21%** hold-out accuracy (**F1 = 0.813**, vocab = **11,803** tokens); `smoothing <= 0` raises `ValueError` |
| **Q4: Morphological Arrays** | Vectorized Unicode regex + `np.allclose()` | Matrix `(1732, 6)` (`83,136` bytes), `np.allclose()` verified; mean **5.35** chillaksharams & **0.237** vowel-sign ratio |
| **Q5: High-Confidence Masking** | NumPy boolean masks (`> 0.90` prob, `|Z| > 3.0`) | **1,587 (91.6%)** high-confidence reviews; **0** class overlap; Pos conjunct mean **28.15** vs. Neg **22.98** |
| **Q6: OLS Intensity Fit** | `np.linalg.lstsq` on `|log_odds|` | `R² = 0.6877`, `RMSE = 6.536`, slope `word_count = 0.4948`, slope `chillu_freq = 3.6537` |
| **Q7: Balance, OOV & Rolling** | `.value_counts()`, OOV audit, `rolling(50)` | **50.87%** Pos / **49.13%** Neg, **0** nulls; OOV rate **19.59%** (Pos) / **16.88%** (Neg); **89** intensity spikes |
| **Q8: Length Discretization** | `pd.cut()` + `3×2` `pivot_table(margins=True)` | Short (`<10w`): **47.3%** Pos (`226`); Medium (`10-30w`): **46.8%** Pos (`1,035`); Long (`>30w`): **61.6%** Pos (`471`) |
| **Q9: Tidy Reshaping** | `pd.melt()` + `.groupby().nlargest(5)` | Peak morphological complexity review `#975` (**1,220** total chars: `42` vowels, `680` consonants, `34` chillaksharams) |
| **Q10–Q12: Visuals & Studio** | Matplotlib, Seaborn, Plotly HTML + RAG Studio | 7 publication PNGs (`300 DPI`), offline `interactive_dashboard.html`, and live BM25+trigram RAG Web Studio |

## 6. Standalone Interactive Visualizations & RAG Studio

The standalone interactive Plotly dashboard is generated locally as an offline HTML artifact (with embedded client-side Naive Bayes profiler & review search):

- File Location: `reports/interactive_dashboard.html` (viewable directly in any standard web browser without a server)
- Static Figures: `reports/figures/` (`primary_envelope.png`, `correlation_heatmap.png`, `distribution_regimes.png`, `top12_positive_opinion_words.png`, `top12_negative_opinion_words.png`, `q11_morphological_feature_distribution.png`, `q11_confusion_matrix.png`)
- Live Web Studio + Hybrid RAG Explorer: run `python run_pipeline.py --serve` and open `http://127.0.0.1:8765`

## 7. Contributor Git Commit & Pull Request Log Table

<!-- CONTRIBUTOR-LOG:START -->

| Contributor Name | GitHub Handle | Assigned Module / Tasks | Verified Commit Hash Range | Merged Pull Request |
| :--------------- | :------------ | :---------------------- | :------------------------- | :------------------ |
| Chetan Krishna | `@chetancs26` | readme done chetan26 — `README.md` | [`6963464`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/6963464da16b3e962bcbcd559bb4873b29d1bf2d) | [#1](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/1) |
| sankalpcs26-byte | `@sankalpcs26-byte` | envirnment setup by team lead — `data/processed/clean_malayalam_movies.csv`, `data/processed/movie_reviews_audit.log`, `data/raw/malayalam_movie_reviews_raw.csv`, `notebooks/development_cycle.ipynb`, `src/ingestion.py` | [`3058de9`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/3058de9e8e0d595b729d3b35912d6442fc24d977) | [#2](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/2) |
| sankalpcs26-byte | `@sankalpcs26-byte` | WIP: add ingestion validation, reader, clean CSV export and audit log — `.gitignore`, `notebooks/development_cycle.ipynb`, `requirements.txt`, `src/__init__.py`, `src/ingestion.py` | [`61662e5`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/61662e5ecc7d7dced9f6d7e98b6c3598ee4c0993) | [#4](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/4) |
| aloksajithcs26 | `@aloksajithcs26` | Feature/visualization — `interactive_movie_review_dashboard.html`, `q11_confusion_matrix.png`, `q11_morphological_feature_distribution.png`, `src/visualizer.py`, `top12_negative_opinion_words.png`, `top12_positive_opinion_words.png` | [`43c0734`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/43c0734acd534250af9e5d2001a9dc7587da68b4)...[`5e7db53`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/5e7db53cbcbc69ed6e0110aec71b41acc2282d9a) | [#3](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/3) |
| aloksajithcs26 | `@aloksajithcs26` | cleanup — `__pycache__/run_pipeline.cpython-314.pyc`, `scripts/__pycache__/update_contributors.cpython-314.pyc`, `src/__pycache__/__init__.cpython-314.pyc`, `src/__pycache__/ingestion.cpython-314.pyc`, `src/__pycache__/visualizer.cpython-314.pyc` | [`7053c3e`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/7053c3ed2137ef4f904cdbec4a1c4ce802b755ec) | [#5](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/5) |
| sankalpcs26-byte | `@sankalpcs26-byte` | "feat:run_pypeline.py and audit log genrated" — `data/processed/clean_malayalam_movies.csv`, `data/processed/movie_reviews_audit.log`, `reports/figured/q11_confusion_matrix.png`, `reports/figured/q11_morphological_feature_distribution.png`, `reports/figured/top12_negative_opinion_words.png`, `reports/figured/top12_positive_opinion_words.png`, `reports/interactive_movie_review_dashboard.html`, `run_pipeline.py`, `src/ingestion.py`, `src/test_ingestion.py` | [`9c92fa8`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/9c92fa8f9816732c911057c98e00157038c4092c) | [#6](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/6) |
| sankalpcs26-byte | `@sankalpcs26-byte` | Feature/complete pipeline — `README.md`, `data/processed/clean_malayalam_movies.csv`, `data/processed/movie_reviews_audit.log`, `notebooks/development_cycle.ipynb`, `reports/figures/correlation_heatmap.png`, `reports/figures/distribution_regimes.png`, `reports/figures/primary_envelope.png`, `reports/figures/q11_confusion_matrix.png`, `reports/figures/q11_morphological_feature_distribution.png`, `reports/figures/top12_negative_opinion_words.png`, `reports/figures/top12_positive_opinion_words.png`, `reports/interactive_dashboard.html`, `run_pipeline.py`, `src/__init__.py`, `src/analyzer.py`, `src/ingestion.py`, `src/rag.py`, `src/test_ingestion.py`, `src/visualizer.py`, `src/web_app.py`, `tests/test_pipeline.py` | [`c587700`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/c587700f0dee236483e43497c460a13a065d7a05)...[`dd1fdc3`](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/commit/dd1fdc3fea9a6645a5645ef324fcaae6ca3ba778) | [#7](https://github.com/sankalpcs26-byte/Malayalam_Movie_Reviews_Detailed_Specification/pull/7) |

<!-- CONTRIBUTOR-LOG:END -->
