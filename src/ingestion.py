import csv
import re
import os
from datetime import datetime
from collections import Counter

MIN_REVIEW_LENGTH = 10
MIN_MALAYALAM_FRACTION = 0.3
MALAYALAM_PATTERN = re.compile(r"[\u0D00-\u0D7F]")
VALID_LABELS = {0, 1}


def validate_review(text):
    """Validate Malayalam review text  and return cleaned text"""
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
        raise ValueError("not enough Malayalam text")

    word = cleaned.split()

    if len(word) == 1:
        raise ValueError("one-word review")

    return cleaned


def read_reviews(filename):
    """Read CSV reviews and separate valide and reject records"""
    cleaned_reviews = []
    rejected_reviews = []
    seen_review = set()
    total = 0
    
    try: 
        with open(filename, "r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            

            for ln, row in enumerate(reader, start=2):
                total += 1
                try:
                    record = parse_row(row)
                    review_text = record["Review"]
                    
                    if review_text in seen_review:
                        raise ValueError("duplicate review")
                    
                    seen_review.add(review_text)
                    cleaned_reviews.append(record)
                    
                    cleaned_reviews.append(record)
                except (ValueError, IndexError) as e:
                    review_id = row[0] if row else "Unknown"
                    snippet = row[1][:100] if len(row)>1 else ""
                    
                    rejected_reviews.append({
                        "line_number": ln,
                        "id":review_id,
                        "snippet":snippet,
                        "error":str(e),
                    })
    except FileNotFoundError:
        print(f"Error: Input file '{filename}' not found.")
        return [], [], 0
    except OSError as e:
        print(f"Error reading input file '{filename}': {e}")
        return [], [], 0
    return {
        "cleaned_reviews": cleaned_reviews,
        "rejected_reviews": rejected_reviews,
        "total_records": total,
    }


def parse_row(row):
    review_id = row[0]
    review = row[1]
    try:
        sentiment = int(row[2])
    except ValueError:
        raise ValueError(f"invalid sentiment value: {row[2]}")

    if sentiment not in VALID_LABELS:
        raise ValueError(f"invalid sentiment label: {sentiment}")

    cleaned_review = validate_review(review)

    return {"id": review_id, "review": cleaned_review, "sentiment": sentiment}


def export_cleaned_csv(cleaned_reviews, filename):
    """export validated reviews into a clean CSV file"""

    fieldnames = ["ID", "Review", "Sentiment"]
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
            file.write("="*30+"\n")
            
            for items in rejected:
                file.writelines(
                    f"Line: {items['line_number']} | "
                    f"ID: {items['id']} | "
                    f"Reason: {items['error']} | "
                    f"Snippet: {items["snippet"]}\n"
                )
            print(f"Audit log created: {filename}")
    except OSError as e:
        print(f"Error writing audit log: {e}")

def run_ingestion(input_path, output_dir):
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as e:
        print(f"Error creating output directory: {e}")
        return [], [], 0
        
    clean_reviews, rejected_reviews, total = read_reviews("malayalam_movie_reviews_raw.csv")

    assert len(clean_reviews)+len(rejected_reviews) == total
    
    clean_path = os.path.join(
        output_dir,
        "clean_malayalam_movie_reviews.csv"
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