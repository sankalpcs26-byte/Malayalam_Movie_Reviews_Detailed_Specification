"""
Pure-NumPy Hybrid Retrieval-Augmented Explorer (RAG) for Malayalam Movie Reviews.

Combines word-level BM25 scoring with character n-gram TF-IDF cosine similarity
to handle Malayalam agglutinative inflections (e.g., case suffixes and sandhi)
and synthesize grounded audience consensus summaries from retrieved reviews.
"""

import math
import re
import unicodedata
from collections import Counter

import numpy as np

from src.analyzer import MALAYALAM_STOPWORDS, tokenize_malayalam

MALAYALAM_CHAR_SEQ_RE = re.compile(r"[\u0D00-\u0D7F]+")


def _char_ngrams(text, n=3):
    """Generate Malayalam character n-grams to capture morphological inflections."""
    normalized = unicodedata.normalize("NFC", str(text))
    words = MALAYALAM_CHAR_SEQ_RE.findall(normalized)
    grams = []
    for word in words:
        padded = f"<{word}>"
        if len(padded) <= n:
            grams.append(padded)
        else:
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


class MalayalamReviewRAG:
    """Hybrid BM25 + Character-N-Gram TF-IDF retriever and consensus synthesizer."""

    def __init__(self, df):
        """Index curated Malayalam movie reviews for fast semantic retrieval.

        Args:
            df (pd.DataFrame): Enriched review DataFrame containing Id, Review,
                Sentiment, and optional predicted/morphological columns.

        Raises:
            ValueError: If DataFrame is empty or lacks Id/Review/Sentiment.
        """
        required = {"Id", "Review", "Sentiment"}
        if df is None or df.empty or not required.issubset(df.columns):
            raise ValueError("DataFrame must be non-empty with Id, Review, Sentiment.")

        self.__df = df.reset_index(drop=True).copy()
        self.__n_docs = len(self.__df)
        self.__reviews = self.__df["Review"].astype(str).tolist()

        # Build word index (BM25) + char trigram index (TF-IDF cosine)
        self.__doc_word_freqs = []
        self.__doc_lengths = np.zeros(self.__n_docs, dtype=np.float64)
        word_df = Counter()

        self.__doc_ngram_freqs = []
        ngram_df = Counter()

        for i, text in enumerate(self.__reviews):
            w_tokens = tokenize_malayalam(text, remove_stopwords=True)
            if not w_tokens:
                w_tokens = tokenize_malayalam(text, remove_stopwords=False)
            wf = Counter(w_tokens)
            self.__doc_word_freqs.append(wf)
            self.__doc_lengths[i] = max(len(w_tokens), 1)
            for w in wf:
                word_df[w] += 1

            ng = Counter(_char_ngrams(text, n=3))
            self.__doc_ngram_freqs.append(ng)
            for g in ng:
                ngram_df[g] += 1

        self.__avg_dl = float(np.mean(self.__doc_lengths))
        self.__word_idf = {
            w: math.log((self.__n_docs - df_val + 0.5) / (df_val + 0.5) + 1.0)
            for w, df_val in word_df.items()
        }

        self.__ngram_vocab = {g: idx for idx, g in enumerate(ngram_df.keys())}
        self.__ngram_idf = np.zeros(len(self.__ngram_vocab), dtype=np.float64)
        for g, idx in self.__ngram_vocab.items():
            self.__ngram_idf[idx] = math.log((self.__n_docs + 1.0) / (ngram_df[g] + 1.0)) + 1.0

        # Build normalized TF-IDF matrix for char trigrams
        self.__ngram_matrix = np.zeros(
            (self.__n_docs, len(self.__ngram_vocab)), dtype=np.float32
        )
        for i, ng_counts in enumerate(self.__doc_ngram_freqs):
            if not ng_counts:
                continue
            for g, cnt in ng_counts.items():
                col = self.__ngram_vocab[g]
                self.__ngram_matrix[i, col] = (1.0 + math.log(cnt)) * self.__ngram_idf[col]
        norms = np.linalg.norm(self.__ngram_matrix, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        self.__ngram_matrix = self.__ngram_matrix / norms

    def retrieve(self, query, top_k=6, sentiment_filter="all", length_filter="all"):
        """Retrieve top-k relevant reviews and synthesize a grounded RAG summary.

        Args:
            query (str): Malayalam or keyword query string.
            top_k (int): Maximum number of matching reviews to return.
            sentiment_filter (str): 'all', 'positive', or 'negative'.
            length_filter (str): 'all', 'short', 'medium', or 'long'.

        Returns:
            dict: Retrieved evidence cards, hybrid scores, and consensus synthesis.
        """
        query = str(query).strip()
        mask = np.ones(self.__n_docs, dtype=bool)
        sent_arr = self.__df["Sentiment"].to_numpy()
        if sentiment_filter.lower() == "positive":
            mask &= sent_arr == 1
        elif sentiment_filter.lower() == "negative":
            mask &= sent_arr == 0

        if "word_count" in self.__df.columns and length_filter.lower() != "all":
            wc = self.__df["word_count"].to_numpy()
            lf = length_filter.lower()
            if lf == "short":
                mask &= wc < 10
            elif lf == "medium":
                mask &= (wc >= 10) & (wc <= 30)
            elif lf == "long":
                mask &= wc > 30

        eligible_indices = np.where(mask)[0]
        if len(eligible_indices) == 0:
            return {
                "query": query,
                "total_matches": 0,
                "results": [],
                "consensus": {
                    "summary": "No reviews match the selected filters.",
                    "positive_count": 0,
                    "negative_count": 0,
                    "positive_pct": 0.0,
                    "top_themes": [],
                },
            }

        if not query:
            # Return top representative high-confidence reviews when query is empty
            if "abs_log_odds" in self.__df.columns:
                order = eligible_indices[
                    np.argsort(-self.__df["abs_log_odds"].to_numpy()[eligible_indices])
                ][:top_k]
            else:
                order = eligible_indices[:top_k]
            scores = np.ones(len(order), dtype=np.float64)
            q_words = []
        else:
            q_words = tokenize_malayalam(query, remove_stopwords=True)
            if not q_words:
                q_words = tokenize_malayalam(query, remove_stopwords=False)

            # BM25 score across eligible docs
            k1 = 1.5
            b = 0.75
            bm25 = np.zeros(self.__n_docs, dtype=np.float64)
            for qw in q_words:
                idf = self.__word_idf.get(qw, 0.0)
                if idf <= 0:
                    continue
                for idx in eligible_indices:
                    tf = self.__doc_word_freqs[idx].get(qw, 0)
                    if tf > 0:
                        dl = self.__doc_lengths[idx]
                        denom = tf + k1 * (1.0 - b + b * (dl / max(self.__avg_dl, 1.0)))
                        bm25[idx] += idf * ((tf * (k1 + 1.0)) / denom)

            if np.max(bm25) > 0:
                bm25 = bm25 / np.max(bm25)

            # Character trigram cosine similarity
            q_grams = Counter(_char_ngrams(query, n=3))
            q_vec = np.zeros(len(self.__ngram_vocab), dtype=np.float32)
            for g, cnt in q_grams.items():
                if g in self.__ngram_vocab:
                    col = self.__ngram_vocab[g]
                    q_vec[col] = (1.0 + math.log(cnt)) * self.__ngram_idf[col]
            q_norm = float(np.linalg.norm(q_vec))
            cos_sim = np.zeros(self.__n_docs, dtype=np.float64)
            if q_norm > 0:
                q_vec = q_vec / q_norm
                cos_sim[eligible_indices] = (
                    self.__ngram_matrix[eligible_indices] @ q_vec
                ).astype(np.float64)

            hybrid = 0.55 * bm25 + 0.45 * np.maximum(cos_sim, 0.0)
            ranked_sub = eligible_indices[np.argsort(-hybrid[eligible_indices])]
            non_zero = [int(i) for i in ranked_sub if hybrid[i] > 0.02]
            if not non_zero:
                non_zero = [int(i) for i in ranked_sub[:top_k]]
            order = non_zero[:top_k]
            scores = hybrid[order]

        results = []
        theme_counter = Counter()
        pos_hits = 0
        neg_hits = 0
        q_word_set = set(q_words)

        for idx, sc in zip(order, scores):
            row = self.__df.iloc[int(idx)]
            sent_val = int(row["Sentiment"])
            if sent_val == 1:
                pos_hits += 1
            else:
                neg_hits += 1

            doc_tokens = tokenize_malayalam(row["Review"], remove_stopwords=True)
            matched = sorted(
                {tok for tok in doc_tokens if any(qw in tok or tok in qw for qw in q_word_set)}
            ) if q_word_set else []
            for tok in doc_tokens:
                if tok not in q_word_set and tok not in MALAYALAM_STOPWORDS:
                    theme_counter[tok] += 1

            results.append({
                "id": str(row["Id"]),
                "review": str(row["Review"]),
                "sentiment": sent_val,
                "sentiment_label": "Positive" if sent_val == 1 else "Negative",
                "relevance": round(float(sc), 4),
                "word_count": int(row.get("word_count", len(doc_tokens))),
                "chillaksharams": int(row.get("Chillaksharams", 0)),
                "vowel_sign_ratio": round(float(row.get("vowel_sign_ratio", 0.0)), 3),
                "pos_probability": round(float(row.get("pos_probability", sent_val)), 4),
                "log_odds_score": round(float(row.get("log_odds_score", 0.0)), 3),
                "matched_tokens": matched[:8],
            })

        n_ret = len(results)
        pos_pct = round(100.0 * pos_hits / max(n_ret, 1), 1)
        top_themes = [w for w, _ in theme_counter.most_common(8)]
        if pos_pct >= 65:
            stance = "strongly positive"
        elif pos_pct <= 35:
            stance = "predominantly critical / negative"
        else:
            stance = "mixed / polarized"

        avg_chillu = round(
            sum(r["chillaksharams"] for r in results) / max(n_ret, 1), 2
        )
        summary_text = (
            f"Retrieved {n_ret} grounded Malayalam reviews"
            + (f" matching '{query}'" if query else "")
            + f": sentiment is {stance} ({pos_hits} Positive, {neg_hits} Negative; {pos_pct}% positive). "
            + f"Average chillaksharam density is {avg_chillu} per review."
        )

        return {
            "query": query,
            "total_matches": n_ret,
            "results": results,
            "consensus": {
                "summary": summary_text,
                "stance": stance,
                "positive_count": pos_hits,
                "negative_count": neg_hits,
                "positive_pct": pos_pct,
                "avg_chillaksharams": avg_chillu,
                "top_themes": top_themes,
            },
        }
