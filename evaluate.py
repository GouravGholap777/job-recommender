"""Usage: python evaluate.py resume1.pdf resume2.pdf ..."""
import sys
from recommender import load_jobs, build_index, read_pdf, recommend

jobs = load_jobs()
vectorizer, matrix = build_index(jobs)
precisions = []
for path in sys.argv[1:]:
    print(f"\n{path}")
    hits = 0
    for job in recommend(read_pdf(path), jobs, vectorizer, matrix, 5):
        hits += input(f"  Is '{job['title']}' relevant? (y/n) ").strip().lower() == "y"
    precisions.append(hits / 5)
if precisions:
    print(f"\nAverage Precision@5: {sum(precisions) / len(precisions):.2f}")
