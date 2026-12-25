# AI-Based Job Recommendation System
Upload a PDF resume and get matching jobs, plus the skills you have and lack.

**Method:** TF-IDF + cosine similarity; list-based skill extraction.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Real data
`jobs.csv` is a small made-up sample. Replace it with a Kaggle job postings file
that has `title` and `description` columns (`company` or `company_name` optional),
and name it `jobs.csv`. Keep it under 100 MB for GitHub.

## Evaluate
    python evaluate.py resume1.pdf resume2.pdf

## Limitations
Matches words, not meaning, and only detects skills in the `SKILLS` list.
