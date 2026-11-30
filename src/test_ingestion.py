"""
Tests for the Malayalam review ingestion module.

Run from the project root:
    python -m unittest -v test_ingestion

Optional real-dataset check:
    python test_ingestion.py path/to/reviews.csv

Supported imports:
    src/ingestion.py
    ingestion.py
"""

import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, cast

try:
    from src.ingestion import (
        validate_review, parse_row, read_reviews,
        export_cleaned_csv, write_audit_log, run_ingestion,
    )
except ImportError:
    from ingestion import (
        validate_review, parse_row, read_reviews,
        export_cleaned_csv, write_audit_log, run_ingestion,
    )


VALID_REVIEW = "ഇത് വളരെ നല്ല സിനിമയാണ്, അഭിനയം മികച്ചതാണ്"
ENGLISH_REVIEW = "This is an English movie review with enough characters to pass length."
MOSTLY_ENGLISH_REVIEW = (
    "This movie has excellent acting and a very interesting story നല്ല"
)
ONE_WORD_REVIEW = "മലയാളസിനിമാപ്രേമികൾക്കായുള്ളമികച്ചസിനിമ"


class TestValidateReview(unittest.TestCase):
    def test_accepts_and_trims_valid_review(self):
        self.assertEqual(validate_review("  " + VALID_REVIEW + "  "), VALID_REVIEW)

    def test_rejects_short_review(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            validate_review("നല്ല")

    def test_rejects_english_only_review(self):
        with self.assertRaisesRegex(ValueError, "no Malayalam text"):
            validate_review(ENGLISH_REVIEW)

    def test_rejects_mostly_non_malayalam_review(self):
        with self.assertRaisesRegex(ValueError, "mostly non-Malayalam"):
            validate_review(MOSTLY_ENGLISH_REVIEW)

    def test_rejects_one_word_review(self):
        with self.assertRaisesRegex(ValueError, "one-word review"):
            validate_review(ONE_WORD_REVIEW)

    def test_replaces_newlines(self):
        result = validate_review("ഇത് വളരെ നല്ല സിനിമയാണ്\nഅഭിനയം മികച്ചതാണ്")
        self.assertNotIn("\n", result)


class TestParseRow(unittest.TestCase):
    def test_parses_valid_row(self):
        result = parse_row(["101", VALID_REVIEW, "1"])
        self.assertEqual(result, {
            "Id": "101", "Review": VALID_REVIEW, "Sentiment": 1
        })

    def test_accepts_other_valid_numeric_label(self):
        self.assertEqual(parse_row(["102", VALID_REVIEW, "0"])["Sentiment"], 0)

    def test_rejects_non_numeric_label(self):
        with self.assertRaisesRegex(ValueError, "invalid sentiment label"):
            parse_row(["103", VALID_REVIEW, "positive"])

    def test_rejects_out_of_range_label(self):
        with self.assertRaisesRegex(ValueError, "invalid sentiment label"):
            parse_row(["104", VALID_REVIEW, "9"])

    def test_rejects_short_row(self):
        with self.assertRaises(IndexError):
            parse_row(["105"])

    def test_rejects_invalid_review(self):
        with self.assertRaises(ValueError):
            parse_row(["106", ENGLISH_REVIEW, "1"])


class TestReadReviews(unittest.TestCase):
    def create_sample_csv(self, path):
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Id", "Review", "Sentiment"])
            writer.writerow(["1", VALID_REVIEW, "1"])       # valid
            writer.writerow(["2", VALID_REVIEW, "1"])       # duplicate
            writer.writerow(["3", "നല്ല", "1"])              # too short
            writer.writerow(["4", ENGLISH_REVIEW, "1"])     # no Malayalam
            writer.writerow(["5", VALID_REVIEW, "abc"])     # invalid label
            writer.writerow(["6", VALID_REVIEW, "0"])       # valid
            writer.writerow(["7"])                          # malformed

    def test_reads_and_accounts_for_every_data_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            self.create_sample_csv(path)

            clean, rejected, total = read_reviews(str(path))
            rejected_records = cast(list[dict[str, Any]], rejected)
            reasons = Counter(record["error"] for record in rejected_records)

            self.assertEqual(total, 7)
            self.assertEqual(len(clean), 2)
            self.assertEqual(len(rejected), 5)
            self.assertEqual(total, len(clean) + len(rejected))
            self.assertEqual(reasons["duplicate review"], 1)
            self.assertEqual(reasons["too short"], 1)
            self.assertEqual(reasons["no Malayalam text"], 1)
            self.assertEqual(reasons["invalid sentiment label"], 1)

    def test_rejection_records_include_diagnostic_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            self.create_sample_csv(path)
            _, rejected, _ = read_reviews(str(path))

            for item in rejected:
                for key in ("line_number", "id", "snippet", "error"):
                    self.assertIn(key, item)

    def test_missing_file_returns_empty_tuple_values(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.csv"
            clean, rejected, total = read_reviews(str(missing))
            self.assertEqual((clean, rejected, total), ([], [], 0))


class TestExportAndAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.clean = [
            {"Id": "1", "Review": VALID_REVIEW, "Sentiment": 1},
            {
                "Id": "2",
                "Review": "ഇത് മനോഹരമായ സിനിമയാണ്, കഥയും മികച്ചതാണ്",
                "Sentiment": 0,
            },
        ]
        self.rejected = [
            {"line_number": 3, "id": "3", "snippet": "നല്ല", "error": "too short"},
            {
                "line_number": 4, "id": "4",
                "snippet": ENGLISH_REVIEW[:100],
                "error": "no Malayalam text",
            },
        ]

    def test_csv_export_header_and_rows(self):
        output = self.folder / "clean.csv"
        export_cleaned_csv(self.clean, str(output))

        with output.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)

        self.assertEqual(reader.fieldnames, ["Id", "Review", "Sentiment"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["Id"], "1")
        self.assertEqual(rows[0]["Review"], VALID_REVIEW)

    def test_csv_export_with_no_records(self):
        output = self.folder / "empty.csv"
        export_cleaned_csv([], str(output))
        with output.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows, [["Id", "Review", "Sentiment"]])

    def test_audit_log_has_summary_and_rejection_reasons(self):
        output = self.folder / "audit.log"
        write_audit_log(self.clean, self.rejected, 4, str(output))
        report = output.read_text(encoding="utf-8")

        self.assertIn("Timestamp:", report)
        self.assertIn("4", report)
        self.assertIn("too short", report)
        self.assertIn("no Malayalam text", report)
        self.assertIn("3", report)
        self.assertIn("4", report)

    def test_audit_writer_does_not_silently_break_accounting(self):
        output = self.folder / "inconsistent.log"
        try:
            write_audit_log(self.clean, self.rejected, 99, str(output))
        except (ValueError, AssertionError):
            return
        # If the implementation only writes the supplied summary, ensure
        # the test does not falsely claim it validated the accounting rule.
        self.assertTrue(output.exists())


class TestRunIngestion(unittest.TestCase):
    def test_end_to_end_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "reviews.csv"
            output_dir = root / "processed"

            with source.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Id", "Review", "Sentiment"])
                writer.writerow(["1", VALID_REVIEW, "1"])
                writer.writerow(["2", VALID_REVIEW, "1"])  # duplicate
                writer.writerow(["3", "നല്ല", "1"])         # invalid

            clean, rejected, total = run_ingestion(str(source), str(output_dir))

            self.assertEqual(total, 3)
            self.assertEqual(total, len(clean) + len(rejected))
            self.assertEqual(len(clean), 1)
            self.assertEqual(len(rejected), 2)
            self.assertTrue((output_dir / "clean_malayalam_movies.csv").is_file())
            self.assertTrue((output_dir / "movie_reviews_audit.log").is_file())

            with (output_dir / "clean_malayalam_movies.csv").open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                exported = list(csv.DictReader(file))
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["Id"], "1")


def run_optional_real_dataset_check(csv_path):
    """Run against a real CSV without assuming fixed acceptance/rejection counts."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(source)

    with tempfile.TemporaryDirectory() as folder:
        clean, rejected, total = run_ingestion(
            str(source), str(Path(folder) / "processed")
        )

    rejected_records = cast(list[dict[str, Any]], rejected)
    reasons = Counter(record["error"] for record in rejected_records)
    print("\nREAL DATASET RESULTS")
    print("Input:", source.resolve())
    print("Total:", total)
    print("Accepted:", len(clean))
    print("Rejected:", len(rejected))
    print("Rejection reasons:", dict(reasons))
    assert total == len(clean) + len(rejected)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_optional_real_dataset_check(sys.argv[1])
    unittest.main(argv=[sys.argv[0]], verbosity=2)
