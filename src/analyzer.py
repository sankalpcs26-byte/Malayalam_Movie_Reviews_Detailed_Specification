"""
Malayalam Movie Review Sentiment Polarity & Morphological Analysis Engine.

Implements the encapsulated ``MovieReviewSentimentClassifier`` OOP class (Q3),
vectorized NumPy morphological feature extraction (Q4), high-confidence boolean
masking & outlier checks (Q5), first-principles OLS regression (Q6), Pandas
class balance / OOV / rolling baseline tracking (Q7), length discretization &
pivot tables (Q8), and tidy wide-to-long morphological ranking (Q9).
"""

import copy
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MALAYALAM_WORD_RE = re.compile(r"[\u0D00-\u0D7F]+")
VOWEL_RE = re.compile(r"[\u0D05-\u0D14\u0D60\u0D61]")
VOWEL_SIGN_RE = re.compile(r"[\u0D3E-\u0D4C\u0D57\u0D62\u0D63]")
CONSONANT_RE = re.compile(r"[\u0D15-\u0D39]")
CHILLAKSHARAM_RE = re.compile(r"[\u0D7A-\u0D7F]")
VIRAMA_RE = re.compile(r"\u0D4D")
CONJUNCT_RE = re.compile(r"[\u0D15-\u0D39]\u0D4D[\u0D15-\u0D39]")

MALAYALAM_STOPWORDS = frozenset({
    "ഒരു", "ഈ", "എന്ന", "ആണ്", "തന്നെ", "ഞാൻ", "അത്", "ഇത്",
    "ആയിരുന്നു", "എല്ലാം", "എനിക്ക്", "ഉം", "ആയി", "ഉള്ള", "മാത്രം",
})

NOISE_PHRASE = (
    "പാട്ടുകൾ എല്ലാം തന്നെ വളരെ മോശമായാണ് തോന്നിയത്. "
    "കേൾക്കാൻ ഇമ്പമില്ലാത്ത സംഗീതമായിരുന്നു."
)


def tokenize_malayalam(text, remove_stopwords=False):
    """Extract normalized Malayalam word tokens from review text.

    Args:
        text (str): Input review text.
        remove_stopwords (bool): Whether to filter common Malayalam stopwords.

    Returns:
        list[str]: Sequence of Malayalam Unicode tokens.
    """
    normalized = unicodedata.normalize("NFC", str(text))
    tokens = MALAYALAM_WORD_RE.findall(normalized)
    if remove_stopwords:
        return [tok for tok in tokens if tok not in MALAYALAM_STOPWORDS]
    return tokens


def extract_review_morphology(text):
    """Compute character-level Malayalam morphological counts for a single review.

    Args:
        text (str): Raw or cleaned review string.

    Returns:
        dict[str, int | float]: Character, word, vowel, vowel sign, consonant,
            chillaksharam, virama, conjunct counts and vowel-sign ratio.
    """
    normalized = unicodedata.normalize("NFC", str(text))
    char_count = len(normalized)
    words = MALAYALAM_WORD_RE.findall(normalized)
    word_count = len(words)
    vowels = len(VOWEL_RE.findall(normalized))
    vowel_signs = len(VOWEL_SIGN_RE.findall(normalized))
    consonants = len(CONSONANT_RE.findall(normalized))
    chillaksharams = len(CHILLAKSHARAM_RE.findall(normalized))
    viramas = len(VIRAMA_RE.findall(normalized))
    conjuncts = len(CONJUNCT_RE.findall(normalized))
    ml_chars = len(re.findall(r"[\u0D00-\u0D7F]", normalized))
    vowel_sign_ratio = float(vowel_signs / ml_chars) if ml_chars > 0 else 0.0
    chillaksharam_freq = float(chillaksharams / word_count) if word_count > 0 else 0.0
    return {
        "char_count": char_count,
        "word_count": word_count,
        "malayalam_char_count": ml_chars,
        "Vowels": vowels,
        "Vowel_Signs": vowel_signs,
        "Consonants": consonants,
        "Chillaksharams": chillaksharams,
        "virama_count": viramas,
        "conjunct_count": conjuncts,
        "vowel_sign_ratio": vowel_sign_ratio,
        "chillaksharam_freq": chillaksharam_freq,
    }


class MovieReviewSentimentClassifier:
    """Encapsulated pure-NumPy Malayalam sentiment classifier and morphological profiler.

    Attributes:
        data_path (Path | None): Optional default path to the cleaned CSV dataset.
    """

    def __init__(self, data_path=None):
        """Initialize private classifier state and analytics containers.

        Args:
            data_path (str | Path | None): Optional path to clean Malayalam CSV.
        """
        self.__data_path = Path(data_path) if data_path else None
        self.__df = pd.DataFrame()
        self.__reviews = []
        self.__labels = np.array([], dtype=np.int64)
        self.__is_loaded = False
        self.__is_trained = False
        self.__smoothing = 1.0
        self.__vocab = {}
        self.__idx_to_token = []
        self.__class_log_prior = np.zeros(2, dtype=np.float64)
        self.__feature_log_prob = np.zeros((2, 0), dtype=np.float64)
        self.__opinion_log_odds = {}
        self.__morph_arrays = {}
        self.__split_info = {}
        self.__results = {
            "dataset": {},
            "naive_bayes": {},
            "morphology_verification": {},
            "high_confidence_masking": {},
            "ols_regression": {},
            "class_balance_and_oov": {},
            "length_discretization": {},
            "morphological_ranking": {},
        }

    def _ensure_loaded(self):
        """Verify that review data has been loaded into memory.

        Raises:
            RuntimeError: If load_from_csv() has not been called successfully.
        """
        if not self.__is_loaded or self.__df.empty:
            raise RuntimeError(
                "Dataset is not loaded. Call load_from_csv() before running analysis."
            )

    def _ensure_trained(self):
        """Verify that the Multinomial Naive Bayes model has been trained.

        Raises:
            RuntimeError: If train_naive_bayes() has not been executed yet.
        """
        self._ensure_loaded()
        if not self.__is_trained:
            raise RuntimeError(
                "Classifier is not trained. Call train_naive_bayes() first."
            )

    def load_from_csv(self, csv_path=None):
        """Load curated Malayalam movie reviews from CSV into private state.

        Args:
            csv_path (str | Path | None): Path to clean CSV file. Falls back to
                data_path supplied during initialization if omitted.

        Returns:
            int: Number of validated records loaded.

        Raises:
            ValueError: If no path is provided, required columns are missing, or
                the CSV contains zero records.
            FileNotFoundError: If the target CSV file does not exist.
        """
        target = Path(csv_path) if csv_path is not None else self.__data_path
        if target is None:
            raise ValueError("A valid CSV file path must be provided.")
        if not target.is_file():
            raise FileNotFoundError(f"Clean CSV not found at '{target}'.")

        df = pd.read_csv(target, encoding="utf-8-sig")
        required_cols = {"Id", "Review", "Sentiment"}
        if not required_cols.issubset(df.columns):
            missing = sorted(required_cols - set(df.columns))
            raise ValueError(f"CSV is missing required columns: {missing}")
        if df.empty:
            raise ValueError("Loaded CSV contains zero review records.")

        df = df.copy()
        df["Id"] = df["Id"].astype(str)
        df["Review"] = df["Review"].fillna("").astype(str)
        df["Sentiment"] = df["Sentiment"].astype(np.int64)

        self.__data_path = target
        self.__df = df.reset_index(drop=True)
        self.__reviews = self.__df["Review"].tolist()
        self.__labels = self.__df["Sentiment"].to_numpy(dtype=np.int64)
        self.__is_loaded = True
        self.__is_trained = False

        self.__results["dataset"] = {
            "source_path": str(target),
            "total_records": int(len(self.__df)),
            "positive_records": int(np.sum(self.__labels == 1)),
            "negative_records": int(np.sum(self.__labels == 0)),
        }
        return len(self.__df)

    def extract_morphological_features(self):
        """Extract character-class morphological features using NumPy arrays (Q4).

        Computes vowel, vowel-sign, consonant, chillaksharam, virama, and
        conjunct counts alongside vectorized density ratios, verifying array
        arithmetic against element-wise reference calculations via np.allclose().

        Returns:
            dict[str, np.ndarray]: Defensive copies of extracted 1D NumPy arrays.

        Raises:
            RuntimeError: If dataset has not been loaded.
            AssertionError: If vectorized calculations deviate from reference values.
        """
        self._ensure_loaded()
        normalized_reviews = [
            unicodedata.normalize("NFC", text) for text in self.__reviews
        ]

        char_counts = np.array([len(t) for t in normalized_reviews], dtype=np.int64)
        word_counts = np.array(
            [len(MALAYALAM_WORD_RE.findall(t)) for t in normalized_reviews],
            dtype=np.int64,
        )
        ml_char_counts = np.array(
            [len(re.findall(r"[\u0D00-\u0D7F]", t)) for t in normalized_reviews],
            dtype=np.int64,
        )
        vowels = np.array(
            [len(VOWEL_RE.findall(t)) for t in normalized_reviews], dtype=np.int64
        )
        vowel_signs = np.array(
            [len(VOWEL_SIGN_RE.findall(t)) for t in normalized_reviews], dtype=np.int64
        )
        consonants = np.array(
            [len(CONSONANT_RE.findall(t)) for t in normalized_reviews], dtype=np.int64
        )
        chillaksharams = np.array(
            [len(CHILLAKSHARAM_RE.findall(t)) for t in normalized_reviews],
            dtype=np.int64,
        )
        viramas = np.array(
            [len(VIRAMA_RE.findall(t)) for t in normalized_reviews], dtype=np.int64
        )
        conjuncts = np.array(
            [len(CONJUNCT_RE.findall(t)) for t in normalized_reviews], dtype=np.int64
        )

        # Pure vectorized ratios
        vowel_sign_ratio = np.where(
            ml_char_counts > 0,
            vowel_signs.astype(np.float64) / np.maximum(ml_char_counts, 1),
            0.0,
        )
        chillaksharam_freq = np.where(
            word_counts > 0,
            chillaksharams.astype(np.float64) / np.maximum(word_counts, 1),
            0.0,
        )
        conjunct_density = np.where(
            ml_char_counts > 0,
            conjuncts.astype(np.float64) / np.maximum(ml_char_counts, 1),
            0.0,
        )

        # Benchmark verification via np.allclose()
        ref_vowel_ratio = np.array(
            [
                (vs / mc) if mc > 0 else 0.0
                for vs, mc in zip(vowel_signs.tolist(), ml_char_counts.tolist())
            ],
            dtype=np.float64,
        )
        ref_chillu_freq = np.array(
            [
                (ch / wc) if wc > 0 else 0.0
                for ch, wc in zip(chillaksharams.tolist(), word_counts.tolist())
            ],
            dtype=np.float64,
        )
        assert np.allclose(vowel_sign_ratio, ref_vowel_ratio, rtol=1e-9, atol=1e-12)
        assert np.allclose(chillaksharam_freq, ref_chillu_freq, rtol=1e-9, atol=1e-12)

        feature_matrix = np.column_stack(
            [vowels, vowel_signs, consonants, chillaksharams, viramas, conjuncts]
        )

        self.__morph_arrays = {
            "char_count": char_counts,
            "word_count": word_counts,
            "malayalam_char_count": ml_char_counts,
            "Vowels": vowels,
            "Vowel_Signs": vowel_signs,
            "Consonants": consonants,
            "Chillaksharams": chillaksharams,
            "virama_count": viramas,
            "conjunct_count": conjuncts,
            "vowel_sign_ratio": vowel_sign_ratio,
            "chillaksharam_freq": chillaksharam_freq,
            "conjunct_density": conjunct_density,
        }

        for col, arr in self.__morph_arrays.items():
            self.__df[col] = arr
        self.__df["chillaksharam_count"] = chillaksharams
        self.__df["vowel_sign_count"] = vowel_signs
        self.__df["morphological_complexity"] = (
            vowels + vowel_signs + consonants + chillaksharams + conjuncts
        )

        self.__results["morphology_verification"] = {
            "allclose_verified": True,
            "feature_matrix_shape": tuple(feature_matrix.shape),
            "feature_matrix_nbytes": int(feature_matrix.nbytes),
            "mean_char_count": float(np.mean(char_counts)),
            "mean_word_count": float(np.mean(word_counts)),
            "mean_chillaksharam_count": float(np.mean(chillaksharams)),
            "mean_vowel_sign_count": float(np.mean(vowel_signs)),
            "mean_vowel_sign_ratio": float(np.mean(vowel_sign_ratio)),
            "mean_conjunct_count": float(np.mean(conjuncts)),
            "total_chillaksharams": int(np.sum(chillaksharams)),
            "total_conjuncts": int(np.sum(conjuncts)),
        }
        return {k: v.copy() for k, v in self.__morph_arrays.items()}

    def _fit_nb_parameters(self, token_lists, labels, smoothing):
        """Fit Multinomial Naive Bayes log-priors and log-likelihoods in pure NumPy.

        Args:
            token_lists (list[list[str]]): Tokenized Malayalam documents.
            labels (np.ndarray): Binary class labels (0 or 1).
            smoothing (float): Positive Laplace smoothing parameter.

        Returns:
            tuple: (vocab, idx_to_token, class_log_prior, feature_log_prob)
        """
        vocab = {}
        idx_to_token = []
        for tokens in token_lists:
            for tok in tokens:
                if tok not in vocab:
                    vocab[tok] = len(idx_to_token)
                    idx_to_token.append(tok)

        vocab_size = len(idx_to_token)
        class_counts = np.array(
            [np.sum(labels == 0), np.sum(labels == 1)], dtype=np.float64
        )
        class_log_prior = np.log(class_counts / np.sum(class_counts))

        word_counts = np.zeros((2, vocab_size), dtype=np.float64)
        for tokens, label in zip(token_lists, labels):
            if not tokens:
                continue
            indices = np.array([vocab[t] for t in tokens], dtype=np.int64)
            np.add.at(word_counts[int(label)], indices, 1.0)

        class_token_totals = np.sum(word_counts, axis=1, keepdims=True)
        smoothed_num = word_counts + smoothing
        smoothed_den = class_token_totals + smoothing * vocab_size
        feature_log_prob = np.log(smoothed_num / smoothed_den)
        return vocab, idx_to_token, class_log_prior, feature_log_prob

    def _score_documents(self, token_lists, vocab, class_log_prior, feature_log_prob):
        """Score documents via vectorized log-likelihood summation and softmax.

        Args:
            token_lists (list[list[str]]): Tokenized documents.
            vocab (dict[str, int]): Token-to-column index map.
            class_log_prior (np.ndarray): Log prior probabilities shape (2,).
            feature_log_prob (np.ndarray): Log likelihoods shape (2, V).

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Predicted classes,
                posterior probabilities shape (N, 2), and log-odds scores.
        """
        n_docs = len(token_lists)
        joint_ll = np.tile(class_log_prior, (n_docs, 1))
        for i, tokens in enumerate(token_lists):
            idxs = [vocab[t] for t in tokens if t in vocab]
            if idxs:
                col_idx = np.array(idxs, dtype=np.int64)
                joint_ll[i] += np.sum(feature_log_prob[:, col_idx], axis=1)

        log_odds = joint_ll[:, 1] - joint_ll[:, 0]
        max_ll = np.max(joint_ll, axis=1, keepdims=True)
        exp_ll = np.exp(joint_ll - max_ll)
        probs = exp_ll / np.sum(exp_ll, axis=1, keepdims=True)
        preds = np.argmax(joint_ll, axis=1).astype(np.int64)
        return preds, probs, log_odds

    @staticmethod
    def _compute_confusion_and_metrics(y_true, y_pred):
        """Compute 2x2 confusion matrix and binary classification metrics in NumPy."""
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        total = max(len(y_true), 1)
        accuracy = (tp + tn) / total
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        }

    def train_naive_bayes(self, smoothing=1.0, test_size=0.2, random_state=42):
        """Train pure-NumPy Multinomial Naive Bayes classifier (Q3).

        Performs both an 80/20 stratified hold-out validation (recording unbiased
        confusion matrix and OOV rates) and fits the final production vocabulary
        parameters across the corpus for inference and log-odds inspection.

        Args:
            smoothing (float): Positive Laplace smoothing alpha (> 0).
            test_size (float): Fraction of records reserved for hold-out testing.
            random_state (int): Seed for reproducible stratified split.

        Returns:
            dict: Training, validation, and opinion log-odds summary metrics.

        Raises:
            RuntimeError: If dataset has not been loaded.
            ValueError: If smoothing <= 0 or test_size is not in (0, 1).
        """
        self._ensure_loaded()
        if smoothing <= 0:
            raise ValueError(
                f"Smoothing parameter must be > 0, received {smoothing}."
            )
        if not (0.0 < test_size < 1.0):
            raise ValueError(f"test_size must be in (0, 1), received {test_size}.")

        if not self.__morph_arrays:
            self.extract_morphological_features()

        all_tokens = [
            tokenize_malayalam(text.replace(NOISE_PHRASE, ""), remove_stopwords=False)
            for text in self.__reviews
        ]

        # Stratified train/test split using NumPy
        rng = np.random.default_rng(random_state)
        neg_idx = np.where(self.__labels == 0)[0]
        pos_idx = np.where(self.__labels == 1)[0]
        rng.shuffle(neg_idx)
        rng.shuffle(pos_idx)

        n_neg_test = max(1, int(round(len(neg_idx) * test_size)))
        n_pos_test = max(1, int(round(len(pos_idx) * test_size)))

        test_idx = np.concatenate([neg_idx[:n_neg_test], pos_idx[:n_pos_test]])
        train_idx = np.concatenate([neg_idx[n_neg_test:], pos_idx[n_pos_test:]])
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)

        train_tokens = [all_tokens[i] for i in train_idx]
        test_tokens = [all_tokens[i] for i in test_idx]
        y_train = self.__labels[train_idx]
        y_test = self.__labels[test_idx]

        # Hold-out evaluation
        cv_vocab, _, cv_prior, cv_log_prob = self._fit_nb_parameters(
            train_tokens, y_train, float(smoothing)
        )
        y_test_pred, test_probs, test_log_odds = self._score_documents(
            test_tokens, cv_vocab, cv_prior, cv_log_prob
        )
        test_metrics = self._compute_confusion_and_metrics(y_test, y_test_pred)

        # Store split token info for Q7 OOV audit
        self.__split_info = {
            "train_vocab": set(cv_vocab.keys()),
            "test_tokens": test_tokens,
            "y_test": y_test,
            "y_test_pred": y_test_pred,
            "test_idx": test_idx,
        }

        # Fit final production Naive Bayes on full corpus for scoring & live profiler
        vocab, idx_to_token, class_log_prior, feature_log_prob = self._fit_nb_parameters(
            all_tokens, self.__labels, float(smoothing)
        )
        full_preds, full_probs, full_log_odds = self._score_documents(
            all_tokens, vocab, class_log_prior, feature_log_prob
        )
        full_metrics = self._compute_confusion_and_metrics(self.__labels, full_preds)

        # Informative log-odds for opinion words (min freq >= 10, stopwords excluded)
        pos_counts = Counter()
        neg_counts = Counter()
        for text, label in zip(self.__reviews, self.__labels):
            words = tokenize_malayalam(
                text.replace(NOISE_PHRASE, ""), remove_stopwords=True
            )
            if int(label) == 1:
                pos_counts.update(words)
            else:
                neg_counts.update(words)

        tot_pos = sum(pos_counts.values())
        tot_neg = sum(neg_counts.values())
        opinion_log_odds = {}
        for word in set(pos_counts) | set(neg_counts):
            pc = pos_counts[word]
            nc = neg_counts[word]
            if pc + nc >= 10:
                pos_odds = (pc + 0.5) / max(tot_pos - pc + 0.5, 0.5)
                neg_odds = (nc + 0.5) / max(tot_neg - nc + 0.5, 0.5)
                opinion_log_odds[word] = float(math.log(pos_odds) - math.log(neg_odds))

        self.__smoothing = float(smoothing)
        self.__vocab = vocab
        self.__idx_to_token = idx_to_token
        self.__class_log_prior = class_log_prior
        self.__feature_log_prob = feature_log_prob
        self.__opinion_log_odds = opinion_log_odds
        self.__is_trained = True

        self.__df["predicted_class"] = full_preds
        self.__df["pos_probability"] = full_probs[:, 1]
        self.__df["neg_probability"] = full_probs[:, 0]
        self.__df["log_odds_score"] = full_log_odds
        self.__df["abs_log_odds"] = np.abs(full_log_odds)

        top_pos = sorted(
            opinion_log_odds.items(), key=lambda item: item[1], reverse=True
        )[:12]
        top_neg = sorted(opinion_log_odds.items(), key=lambda item: item[1])[:12]

        self.__results["naive_bayes"] = {
            "smoothing": float(smoothing),
            "vocab_size": len(vocab),
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1_score"],
            "test_confusion_matrix": test_metrics["confusion_matrix"],
            "full_accuracy": full_metrics["accuracy"],
            "top_positive_words": [
                {
                    "word": w,
                    "log_odds": round(s, 4),
                    "pos_count": int(pos_counts[w]),
                    "neg_count": int(neg_counts[w]),
                }
                for w, s in top_pos
            ],
            "top_negative_words": [
                {
                    "word": w,
                    "log_odds": round(s, 4),
                    "pos_count": int(pos_counts[w]),
                    "neg_count": int(neg_counts[w]),
                }
                for w, s in top_neg
            ],
        }
        return copy.deepcopy(self.__results["naive_bayes"])

    def predict_review(self, text):
        """Predict sentiment polarity, token drivers, and morphology for a review.

        Args:
            text (str): Raw Malayalam review text to profile.

        Returns:
            dict: Predicted class, label, probabilities, log-odds score,
                morphological profile, and top contributing tokens.

        Raises:
            RuntimeError: If classifier has not been trained.
        """
        self._ensure_trained()
        tokens = tokenize_malayalam(text, remove_stopwords=False)
        preds, probs, log_odds = self._score_documents(
            [tokens],
            self.__vocab,
            self.__class_log_prior,
            self.__feature_log_prob,
        )
        pred_cls = int(preds[0])
        pos_prob = float(probs[0, 1])
        neg_prob = float(probs[0, 0])
        score = float(log_odds[0])

        token_contributions = []
        seen = set()
        for tok in tokens:
            if tok in self.__vocab and tok not in seen:
                seen.add(tok)
                idx = self.__vocab[tok]
                delta = float(
                    self.__feature_log_prob[1, idx] - self.__feature_log_prob[0, idx]
                )
                count = tokens.count(tok)
                token_contributions.append({
                    "token": tok,
                    "count": count,
                    "log_odds_weight": round(delta, 4),
                    "total_contribution": round(delta * count, 4),
                })
        token_contributions.sort(
            key=lambda x: abs(x["total_contribution"]), reverse=True
        )

        morphology = extract_review_morphology(text)
        return {
            "predicted_class": pred_cls,
            "predicted_label": "Positive" if pred_cls == 1 else "Negative",
            "pos_probability": pos_prob,
            "neg_probability": neg_prob,
            "confidence": max(pos_prob, neg_prob),
            "log_odds_score": score,
            "token_count": len(tokens),
            "oov_tokens": [t for t in tokens if t not in self.__vocab],
            "top_token_drivers": token_contributions[:10],
            "morphology": morphology,
        }

    def analyze_high_confidence_masking(self, threshold=0.90):
        """Flag high-confidence reviews and morphological outliers via NumPy masks (Q5).

        Args:
            threshold (float): Posterior probability cutoff for high confidence.

        Returns:
            dict: Counts, percentages, conjunct comparison, and set overlaps.
        """
        self._ensure_trained()
        pos_prob = self.__df["pos_probability"].to_numpy(dtype=np.float64)
        neg_prob = self.__df["neg_probability"].to_numpy(dtype=np.float64)
        conjuncts = self.__df["conjunct_count"].to_numpy(dtype=np.float64)
        chillu = self.__df["Chillaksharams"].to_numpy(dtype=np.float64)
        ids = self.__df["Id"].tolist()

        high_pos_mask = pos_prob > threshold
        high_neg_mask = neg_prob > threshold
        high_conf_mask = high_pos_mask | high_neg_mask

        conj_mean = float(np.mean(conjuncts))
        conj_std = float(np.std(conjuncts))
        chillu_mean = float(np.mean(chillu))
        chillu_std = float(np.std(chillu))

        z_conj = (conjuncts - conj_mean) / max(conj_std, 1e-9)
        z_chillu = (chillu - chillu_mean) / max(chillu_std, 1e-9)
        outlier_mask = (np.abs(z_conj) > 3.0) | (np.abs(z_chillu) > 3.0)
        high_conf_outlier_mask = high_conf_mask & outlier_mask

        high_pos_ids = {ids[i] for i in np.where(high_pos_mask)[0]}
        high_neg_ids = {ids[i] for i in np.where(high_neg_mask)[0]}
        outlier_ids = {ids[i] for i in np.where(outlier_mask)[0]}
        high_conf_ids = high_pos_ids | high_neg_ids

        pos_conj = conjuncts[high_pos_mask]
        neg_conj = conjuncts[high_neg_mask]

        self.__df["is_high_confidence"] = high_conf_mask
        self.__df["is_morph_outlier"] = outlier_mask

        result = {
            "confidence_threshold": float(threshold),
            "total_reviews": int(len(pos_prob)),
            "high_conf_positive_count": int(np.sum(high_pos_mask)),
            "high_conf_negative_count": int(np.sum(high_neg_mask)),
            "high_conf_total_count": int(np.sum(high_conf_mask)),
            "high_conf_pct": float(100.0 * np.mean(high_conf_mask)),
            "morph_outlier_count": int(np.sum(outlier_mask)),
            "high_conf_and_outlier_count": int(np.sum(high_conf_outlier_mask)),
            "class_id_overlap_count": len(high_pos_ids & high_neg_ids),
            "high_conf_outlier_set_overlap": len(high_conf_ids & outlier_ids),
            "high_pos_conjunct_mean": float(np.mean(pos_conj)) if len(pos_conj) else 0.0,
            "high_pos_conjunct_std": float(np.std(pos_conj)) if len(pos_conj) else 0.0,
            "high_neg_conjunct_mean": float(np.mean(neg_conj)) if len(neg_conj) else 0.0,
            "high_neg_conjunct_std": float(np.std(neg_conj)) if len(neg_conj) else 0.0,
        }
        self.__results["high_confidence_masking"] = result
        return copy.deepcopy(result)

    def fit_length_intensity_ols(self):
        """Fit OLS regression relating |log-odds| to word count and chillaksharam freq (Q6).

        Uses ``np.column_stack()``, ``np.linalg.lstsq()``, and matrix product ``@``.

        Returns:
            dict: Regression coefficients, RSS, TSS, RMSE, and R^2.
        """
        self._ensure_trained()
        y = self.__df["abs_log_odds"].to_numpy(dtype=np.float64)
        word_count = self.__df["word_count"].to_numpy(dtype=np.float64)
        chillu_freq = self.__df["chillaksharam_freq"].to_numpy(dtype=np.float64)

        X = np.column_stack([np.ones(len(y), dtype=np.float64), word_count, chillu_freq])
        beta, _, rank, singular_values = np.linalg.lstsq(X, y, rcond=None)
        y_pred = X @ beta
        residuals = y - y_pred

        rss = float(np.sum(residuals ** 2))
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - (rss / tss)) if tss > 0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        self.__df["ols_predicted_intensity"] = y_pred
        self.__df["ols_residual"] = residuals

        result = {
            "intercept": float(beta[0]),
            "coef_word_count": float(beta[1]),
            "coef_chillaksharam_freq": float(beta[2]),
            "rss": rss,
            "tss": tss,
            "r2_score": r2,
            "rmse": rmse,
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals)),
            "matrix_rank": int(rank),
            "singular_values": [float(s) for s in singular_values],
        }
        self.__results["ols_regression"] = result
        return copy.deepcopy(result)

    def analyze_class_balance_and_oov(self, rolling_window=50):
        """Audit class balance, missing values, OOV rates, and rolling envelopes (Q7).

        Args:
            rolling_window (int): Window size for rolling median/IQR envelope.

        Returns:
            dict: Class proportions, missing token counts, per-class OOV rates,
                and rolling baseline spike statistics.
        """
        self._ensure_trained()
        class_counts = self.__df["Sentiment"].value_counts().to_dict()
        class_props = self.__df["Sentiment"].value_counts(normalize=True).to_dict()
        na_counts = self.__df[["Id", "Review", "Sentiment"]].isna().sum().to_dict()

        train_vocab = self.__split_info["train_vocab"]
        test_tokens = self.__split_info["test_tokens"]
        y_test = self.__split_info["y_test"]

        oov_stats = {}
        for label_val, label_name in [(0, "Negative"), (1, "Positive")]:
            cls_tokens = [
                tok
                for toks, lbl in zip(test_tokens, y_test)
                if int(lbl) == label_val
                for tok in toks
            ]
            total_toks = len(cls_tokens)
            oov_toks = sum(1 for tok in cls_tokens if tok not in train_vocab)
            coverage = 1.0 - (oov_toks / total_toks) if total_toks > 0 else 1.0
            oov_rate = (oov_toks / total_toks) if total_toks > 0 else 0.0
            oov_stats[label_name] = {
                "total_test_tokens": int(total_toks),
                "oov_tokens": int(oov_toks),
                "vocab_coverage_pct": float(100.0 * coverage),
                "oov_rate_pct": float(100.0 * oov_rate),
            }

        intensity = self.__df["abs_log_odds"]
        roll_med = intensity.rolling(window=rolling_window, min_periods=1).median()
        roll_q25 = intensity.rolling(window=rolling_window, min_periods=1).quantile(0.25)
        roll_q75 = intensity.rolling(window=rolling_window, min_periods=1).quantile(0.75)
        roll_iqr = roll_q75 - roll_q25
        upper_bound = roll_q75 + 1.5 * roll_iqr
        spike_flags = intensity > upper_bound

        self.__df["rolling_median_intensity"] = roll_med
        self.__df["rolling_q25_intensity"] = roll_q25
        self.__df["rolling_q75_intensity"] = roll_q75
        self.__df["rolling_upper_bound"] = upper_bound
        self.__df["is_intensity_spike"] = spike_flags

        result = {
            "class_counts": {int(k): int(v) for k, v in class_counts.items()},
            "class_proportions": {int(k): float(v) for k, v in class_props.items()},
            "missing_values": {str(k): int(v) for k, v in na_counts.items()},
            "oov_by_class": oov_stats,
            "rolling_window": int(rolling_window),
            "intensity_spikes_detected": int(spike_flags.sum()),
        }
        self.__results["class_balance_and_oov"] = result
        return copy.deepcopy(result)

    def analyze_length_discretization(self):
        """Discretize review length into tiers and build 3x2 pivot table (Q8).

        Tiers: Short (< 10 words), Medium (10-30 words), Long (> 30 words).

        Returns:
            dict: Groupby summary and 3x2 pivot table with margins.
        """
        self._ensure_trained()
        tier_labels = ["Short (< 10 words)", "Medium (10-30 words)", "Long (> 30 words)"]
        self.__df["length_tier"] = pd.cut(
            self.__df["word_count"],
            bins=[-1, 9, 30, np.inf],
            labels=tier_labels,
        )
        self.__df["Actual_Polarity"] = self.__df["Sentiment"].map(
            {0: "Negative", 1: "Positive"}
        )
        self.__df["Predicted_Polarity"] = self.__df["predicted_class"].map(
            {0: "Negative", 1: "Positive"}
        )

        tier_summary = (
            self.__df.groupby("length_tier", observed=False)
            .agg(
                review_count=("Id", "count"),
                positive_rate=("Sentiment", "mean"),
                mean_word_count=("word_count", "mean"),
                mean_chillaksharams=("Chillaksharams", "mean"),
                mean_vowel_sign_ratio=("vowel_sign_ratio", "mean"),
            )
            .reset_index()
        )

        # 3x2 pivot table (Length Tier x Predicted Polarity) showing positive sentiment proportions
        pivot = self.__df.pivot_table(
            values="Sentiment",
            index="length_tier",
            columns="Predicted_Polarity",
            aggfunc="mean",
            margins=True,
            margins_name="All",
            observed=False,
        )
        pivot_counts = self.__df.pivot_table(
            values="Id",
            index="length_tier",
            columns="Predicted_Polarity",
            aggfunc="count",
            margins=True,
            margins_name="All",
            observed=False,
        )

        result = {
            "tier_summary": tier_summary.to_dict(orient="records"),
            "pivot_positive_proportion": {
                str(idx): {
                    str(col): (None if pd.isna(val) else round(float(val), 4))
                    for col, val in row.items()
                }
                for idx, row in pivot.iterrows()
            },
            "pivot_counts": {
                str(idx): {
                    str(col): (0 if pd.isna(val) else int(val))
                    for col, val in row.items()
                }
                for idx, row in pivot_counts.iterrows()
            },
        }
        self.__results["length_discretization"] = result
        return copy.deepcopy(result)

    def rank_morphological_complexity(self, top_n=5):
        """Melt morphological counts to tidy long format and rank top-N reviews (Q9).

        Args:
            top_n (int): Top reviews to extract per morphological feature type.

        Returns:
            dict: Top-N records per Feature_Type and overall complexity leaders.
        """
        self._ensure_loaded()
        if not self.__morph_arrays:
            self.extract_morphological_features()

        melted = pd.melt(
            self.__df,
            id_vars=["Id", "Sentiment"],
            value_vars=["Vowels", "Consonants", "Chillaksharams"],
            var_name="Feature_Type",
            value_name="Feature_Count",
        )
        top_grouped = melted.groupby("Feature_Type", observed=False)[
            "Feature_Count"
        ].nlargest(top_n)
        top_indices = top_grouped.index.get_level_values(1)
        top_rows = melted.loc[top_indices].merge(
            self.__df[["Id", "Review"]], on="Id", how="left"
        )

        per_feature = {}
        for ftype, grp in top_rows.groupby("Feature_Type"):
            per_feature[str(ftype)] = [
                {
                    "Id": str(r["Id"]),
                    "Sentiment": int(r["Sentiment"]),
                    "Feature_Count": int(r["Feature_Count"]),
                    "Snippet": str(r["Review"])[:90],
                }
                for _, r in grp.sort_values("Feature_Count", ascending=False).iterrows()
            ]

        overall_top = self.__df.nlargest(top_n, "morphological_complexity")
        overall_list = [
            {
                "Id": str(r["Id"]),
                "Sentiment": int(r["Sentiment"]),
                "Complexity": int(r["morphological_complexity"]),
                "Vowels": int(r["Vowels"]),
                "Consonants": int(r["Consonants"]),
                "Chillaksharams": int(r["Chillaksharams"]),
                "Snippet": str(r["Review"])[:90],
            }
            for _, r in overall_top.iterrows()
        ]

        result = {
            "top_n": int(top_n),
            "top_by_feature": per_feature,
            "top_overall_complexity": overall_list,
        }
        self.__results["morphological_ranking"] = result
        return copy.deepcopy(result)

    def run_full_analysis(self, smoothing=1.0):
        """Execute all analytical tasks (Q3–Q9) sequentially and return summary.

        Args:
            smoothing (float): Positive Laplace smoothing parameter (> 0).

        Returns:
            dict: Complete Q3–Q9 analytics report.
        """
        self._ensure_loaded()
        self.extract_morphological_features()
        self.train_naive_bayes(smoothing=smoothing)
        self.analyze_high_confidence_masking(threshold=0.90)
        self.fit_length_intensity_ols()
        self.analyze_class_balance_and_oov(rolling_window=50)
        self.analyze_length_discretization()
        self.rank_morphological_complexity(top_n=5)
        return self.summary_report()

    def summary_report(self):
        """Return a defensive copy of all computed analytics and model metrics.

        Returns:
            dict: Structured report covering dataset, Naive Bayes, morphology,
                masking, OLS regression, OOV, discretization, and ranking.
        """
        return copy.deepcopy(self.__results)

    def get_dataframe(self):
        """Return a defensive copy of the enriched review DataFrame.

        Returns:
            pd.DataFrame: Copy of internal review DataFrame with engineered columns.

        Raises:
            RuntimeError: If dataset has not been loaded.
        """
        self._ensure_loaded()
        return self.__df.copy()

    def get_opinion_log_odds(self):
        """Return a copy of informative Malayalam opinion-word log-odds scores.

        Returns:
            dict[str, float]: Mapping of Malayalam word to log-odds score.
        """
        self._ensure_trained()
        return dict(self.__opinion_log_odds)

    def get_vocab_weights(self):
        """Export lightweight Naive Bayes vocabulary log-odds for client-side scoring.

        Returns:
            dict: Prior log-odds and per-token log-odds weights.
        """
        self._ensure_trained()
        prior_log_odds = float(
            self.__class_log_prior[1] - self.__class_log_prior[0]
        )
        token_weights = {
            tok: round(
                float(self.__feature_log_prob[1, idx] - self.__feature_log_prob[0, idx]),
                5,
            )
            for tok, idx in self.__vocab.items()
        }
        return {
            "prior_log_odds": round(prior_log_odds, 6),
            "token_log_odds": token_weights,
        }
