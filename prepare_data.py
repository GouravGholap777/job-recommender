import pandas as pd

df = pd.read_csv("LinkedIn Job Postings (2023 - 2024)/postings.csv", usecols=["title", "company_name", "description"])
df = df.dropna(subset=["title", "description"]).drop_duplicates(["title", "description"])
df.sample(5000, random_state=42).to_csv("jobs.csv", index=False)
print("jobs.csv created")