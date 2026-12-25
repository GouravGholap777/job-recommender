# 🌱 Career Ground: AI-Based Job Recommendation System

Upload your resume and get matching jobs, along with the skills you have and the ones to learn next.

**Live demo:** [career-ground-job-recommender.streamlit.app](https://career-ground-job-recommender.streamlit.app)

## ✨ Features
- 📄 Reads text-based PDF resumes
- 📊 Ranks jobs with a match score
- 🎯 Shows matched and missing skills for every job
- 🎚️ Filters by experience level
- 🚫 Hides volunteer and unpaid roles by default
- ⚖️ Limits any one role type from filling the list when other matches exist

## ⚙️ How it works
1. Text is extracted from the resume with `pdfplumber`.
2. Skills are detected using a predefined skill list.
3. Jobs above the selected experience level are filtered out.
4. The match score combines skill overlap (50%), TF-IDF cosine similarity with the job text (30%) and with the job title (20%). Jobs with fewer than two matched skills are penalised.

## 🛠️ Tech stack
Python, pandas, scikit-learn, pdfplumber, Streamlit

## 📦 Dataset
A random sample from [LinkedIn Job Postings (2023-2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) on Kaggle. To rebuild it, download `postings.csv`, set its path in `prepare_data.py` and run that script.

## 🚀 Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
## 🧪 Evaluation
python evaluate.py resume1.pdf resume2.pdf

You mark each of the top 5 jobs as relevant or not, and the script reports the average Precision@5 (entry level).

## 📁 Project structure
| File | Purpose |
|---|---|
| `app.py` | Web interface |
| `recommender.py` | Skill extraction, filtering and ranking |
| `prepare_data.py` | Creates `jobs.csv` from the Kaggle data |
| `evaluate.py` | Measures Precision@5 |

## ⚠️ Limitations
- Matches words and listed skills, not full meaning.
- Match scores are for ranking, not the chance of being hired.
- Scanned (image-only) resumes are not supported.
- Job postings are from 2023-2024 and may no longer be open.
