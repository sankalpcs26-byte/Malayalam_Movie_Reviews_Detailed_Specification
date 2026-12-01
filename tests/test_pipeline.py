"""Unit and integration tests for Malayalam Movie Review Sentiment & RAG Pipeline."""

import csv
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from src.analyzer import MovieReviewSentimentClassifier
from src.ingestion import parse_row, run_ingestion, validate_review
from src.rag import MalayalamReviewRAG
from src.web_app import create_studio_handler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "clean_malayalam_movies.csv"
REPORT_DIR = PROJECT_ROOT / "reports"


class TestIngestionAndClassifier(unittest.TestCase):
    """Verify Q1-Q9 ingestion, OOP guards, NumPy checks, and RAG retrieval."""

    def test_min_review_length_threshold_is_15(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            validate_review("നല്ല കഥയാണ്")  # 12 chars < 15

    def test_duplicate_tracking_rejects_multiple_copies(self):
        valid = "ഇത് വളരെ നല്ല മലയാളം സിനിമയാണ്"
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            with raw.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Id", "Review", "Sentiment"])
                w.writerow(["1", valid, "1"])
                w.writerow(["2", valid, "1"])
                w.writerow(["3", valid, "1"])
            clean, rejected, total = run_ingestion(str(raw), tmp)
            self.assertEqual(total, 3)
            self.assertEqual(len(clean), 1)
            self.assertEqual(len(rejected), 2)

    def test_parse_row_rejects_invalid_label(self):
        with self.assertRaises(ValueError):
            parse_row(["1", "ഇത് വളരെ നല്ല മലയാളം സിനിമയാണ്", "5"])

    def test_classifier_guards_and_smoothing_validation(self):
        clf = MovieReviewSentimentClassifier(CLEAN_CSV)
        with self.assertRaises(RuntimeError):
            clf.train_naive_bayes(smoothing=1.0)
        clf.load_from_csv()
        with self.assertRaises(ValueError):
            clf.train_naive_bayes(smoothing=0.0)
        with self.assertRaises(ValueError):
            clf.train_naive_bayes(smoothing=-1.0)

    def test_full_analytics_and_rag_end_to_end(self):
        clf = MovieReviewSentimentClassifier(CLEAN_CSV)
        clf.load_from_csv()
        report = clf.run_full_analysis(smoothing=1.0)
        self.assertTrue(report["morphology_verification"]["allclose_verified"])
        self.assertGreater(report["naive_bayes"]["test_accuracy"], 0.75)
        self.assertGreater(report["ols_regression"]["r2_score"], 0.5)

        pred = clf.predict_review("മികച്ച തിരക്കഥയും ഗംഭീര അഭിനയവും.")
        self.assertIn(pred["predicted_class"], (0, 1))
        self.assertGreater(pred["morphology"]["word_count"], 0)

        rag = MalayalamReviewRAG(clf.get_dataframe())
        rag_res = rag.retrieve("അഭിനയം തിരക്കഥ", top_k=4)
        self.assertEqual(len(rag_res["results"]), 4)
        self.assertIn("consensus", rag_res)

    def test_studio_http_endpoints(self):
        from http.server import ThreadingHTTPServer

        clf = MovieReviewSentimentClassifier(CLEAN_CSV)
        clf.load_from_csv()
        clf.run_full_analysis(smoothing=1.0)
        rag = MalayalamReviewRAG(clf.get_dataframe())

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            create_studio_handler(clf, rag, REPORT_DIR),
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("Malayalam", resp.read().decode("utf-8"))

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/summary", timeout=5) as resp:
                summary = json.loads(resp.read().decode("utf-8"))
                self.assertIn("naive_bayes", summary)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict",
                data=json.dumps({"text": "അതിമനോഹരമായ സിനിമയും മികച്ച അഭിനയവും."}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                pred = json.loads(resp.read().decode("utf-8"))
                self.assertIn("predicted_label", pred)

            req_rag = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rag",
                data=json.dumps({"query": "സംഗീതം", "top_k": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_rag, timeout=5) as resp:
                rag_out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(rag_out["results"]), 3)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
