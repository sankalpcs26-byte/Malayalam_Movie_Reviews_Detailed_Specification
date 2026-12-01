import csv
import re
import os
from datetime import datetime
from collections import Counter

MIN_REVIEW_LENGTH = 15
MIN_MALAYALAM_FRACTION = 0.3
MALAYALAM_PATTERN = re.compile(r"[\u0D00-\u0D7F]")
VALID_LABELS = {0, 1}


def validate_review(text):
    """Validate and normalize a raw Malayalam movie review string.

    Args:
        text (str): Raw review text read from the input CSV column.

    Returns:
        str: Whitespace-trimmed, single-line validated Malayalam review.

    Raises:
        ValueError: If text is shorter than MIN_REVIEW_LENGTH, contains no
            Malayalam Unicode characters, has fewer than MIN_MALAYALAM_FRACTION
            Malayalam characters, or consists of only a single word.
    """
    cleaned = text.strip().replace("\n", " ")
    cleaned_text_len = len(cleaned)

    if cleaned_text_len < MIN_REVIEW_LENGTH:
        raise ValueError(f"Review is too short: {cleaned_text_len}")

    malayalam_chars = MALAYALAM_PATTERN.findall(cleaned)
    malayalam_count = len(malayalam_chars)

    if malayalam_count == 0:
        raise ValueError("no Malayalam text")

    fractions = malayalam_count / cleaned_text_len

    if fractions < MIN_MALAYALAM_FRACTION:
        raise ValueError("mostly non-Malayalam")

    word = cleaned.split()

    if len(word) == 1:
        raise ValueError("one-word review")

    return cleaned


def read_reviews(filename):
    """Read raw CSV reviews line-by-line and partition clean vs. rejected records.

    Args:
        filename (str): Path to the raw input CSV file.

    Returns:
        tuple[list[dict], list[dict], int]: Cleaned review dicts, rejected
            record dicts with line numbers and reasons, and total rows read.
    """
    cleaned_reviews = []
    rejected_reviews = []
    seen_review = set()
    total = 0

    try:
        with open(filename, "r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            next(reader, None)

            for ln, row in enumerate(reader, start=2):
                total += 1
                try:
                    record = parse_row(row)
                    review_text = record["Review"]

                    if review_text in seen_review:
                        raise ValueError("duplicate review")

                    seen_review.add(review_text)
                    cleaned_reviews.append(record)
                except (ValueError, IndexError) as e:
                    review_id = row[0] if row else "Unknown"
                    snippet = row[1][:100] if len(row) > 1 else ""

                    rejected_reviews.append({
                        "line_number": ln,
                        "id": review_id,
                        "snippet": snippet,
                        "error": str(e),
                    })
    except FileNotFoundError:
        print(f"Error: Input file '{filename}' not found.")
        return [], [], 0
    except OSError as e:
        print(f"Error reading input file '{filename}': {e}")
        return [], [], 0
    return cleaned_reviews, rejected_reviews, total


def parse_row(row):
    """Parse and validate a single CSV row into a structured review dictionary.

    Args:
        row (list[str]): Raw CSV fields [Id, Review, Sentiment].

    Returns:
        dict: Validated dictionary with keys 'Id', 'Review', and 'Sentiment'.

    Raises:
        IndexError: If the row has fewer than 3 columns.
        ValueError: If Sentiment is not in VALID_LABELS or Review fails validation.
    """
    if len(row) < 3:
        raise IndexError("malformed record")

    review_id = row[0]
    review = row[1]
    try:
        sentiment = int(row[2])
    except (TypeError, ValueError):
        raise ValueError(f"invalid sentiment label: {row[2]}")

    if sentiment not in VALID_LABELS:
        raise ValueError(f"invalid sentiment label: {sentiment}")

    cleaned_review = validate_review(review)

    return {"Id": review_id, "Review": cleaned_review, "Sentiment": sentiment}


def export_cleaned_csv(cleaned_reviews, filename):
    """Export validated reviews into a clean UTF-8 CSV file.

    Args:
        cleaned_reviews (list[dict]): Validated review records.
        filename (str): Destination CSV file path.
    """
    fieldnames = ["Id", "Review", "Sentiment"]
    try:
        with open(filename, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(cleaned_reviews)
        print(f"clean CSV exported: {filename}")
    except OSError as e:
        print(f"Error writing clean CSV: {e}")


def write_audit_log(cleaned, rejected, total, filename):
    """Write a timestamped ingestion audit report detailing accepted and rejected rows.

    Args:
        cleaned (list[dict]): Validated review records.
        rejected (list[dict]): Rejected record details with line numbers and reasons.
        total (int): Total raw records read from input CSV.
        filename (str): Destination audit log file path.
    """
    Accepted = len(cleaned)
    RejectedReviews = len(rejected)

    reason_counts = Counter(
        item["error"] for item in rejected
    )
    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds",
    )
    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write("=" * 45 + "\n")
            file.write("MALAYALAM MOVIE REVIEW INGESTION AUDIT LOG\n")
            file.write("=" * 45 + "\n")
            file.write(f"Timestamp: {timestamp}\n\n")
            file.write(f"Total Records: {total}\n")
            file.write(f"Accepted: {Accepted}\n")
            file.write(f"Rejected: {RejectedReviews}\n")

            file.write("=" * 30 + "\n")
            file.write("REJECTED RECORDS\n")
            file.write("=" * 30 + "\n")

            for reason, count in reason_counts.most_common():
                file.writelines(f"{reason}:{count}\n")

            file.write("\nREJECTED RECORD DETAILS\n")
            file.write("=" * 30 + "\n")

            for items in rejected:
                file.writelines(
                    f"Line: {items['line_number']} | "
                    f"ID: {items['id']} | "
                    f"Reason: {items['error']} | "
                    f"Snippet: {items['snippet']}\n"
                )
            print(f"Audit log created: {filename}")
    except OSError as e:
        print(f"Error writing audit log: {e}")


def run_ingestion(input_path, output_dir):
    """Execute the full ingestion pipeline: read, validate, export CSV and audit log.

    Args:
        input_path (str): Path to the raw Malayalam reviews CSV.
        output_dir (str): Directory to store clean CSV and audit log.

    Returns:
        tuple[list[dict], list[dict], int]: Cleaned records, rejected records, and total count.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as e:
        print(f"Error creating output directory: {e}")
        return [], [], 0
        
    clean_reviews, rejected_reviews, total = read_reviews(input_path)

    assert len(clean_reviews)+len(rejected_reviews) == total
    
    clean_path = os.path.join(
        output_dir,
        "clean_malayalam_movies.csv"
    )
    
    audit_path = os.path.join(
        output_dir,
        "movie_reviews_audit.log"
    )
    
    export_cleaned_csv(clean_reviews, clean_path)
    
    write_audit_log(
        clean_reviews,
        rejected_reviews,
        total,
        audit_path
    )
    
    print("\nINGESTION SUMMARY")
    print("-------------------")
    print("Total: ", total)
    print("Accepted: ", len(clean_reviews))
    print("Rejected: ", len(rejected_reviews))
    
    return clean_reviews, rejected_reviews, total