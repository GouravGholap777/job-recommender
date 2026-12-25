import re
from functools import lru_cache
import pandas as pd
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = {name: [name] for name in [
    "python", "java", "c++", "c#", "sql", "html", "css", "git", "docker", "aws", "azure",
    "linux", "django", "flask", "fastapi", "mongodb", "mysql", "machine learning",
    "deep learning", "nlp", "computer vision", "statistics", "pandas", "numpy",
    "tensorflow", "pytorch", "excel", "tableau", "figma", "selenium", "android",
    "kotlin", "angular", "typescript", "php", "ruby", "swift", "salesforce", "sap",
    "cobol", "jcl", "db2", "z/os", "filenet", "sharepoint", "servicenow", "jenkins",
    "terraform", "spring", "oracle", "mainframe", "data visualization"]}
SKILLS.update({
    "javascript": ["javascript"], "react": ["react", "react.js", "reactjs"],
    "vue.js": ["vue", "vue.js", "vuejs"], "node.js": ["node.js", "nodejs"],
    "postgresql": ["postgresql", "postgres"], "kubernetes": ["kubernetes", "k8s"],
    "scikit-learn": ["scikit-learn", "sklearn"], "power bi": ["power bi", "powerbi"],
    "rest api": ["rest api", "rest apis", "restful"], ".net": [".net", "asp.net"],
    "ci/cd": ["ci/cd", "travisci", "travis ci", "github actions"],
    "wordpress": ["wordpress"], "next.js": ["next.js", "nextjs"], "redis": ["redis"],
    "celery": ["celery"], "maven": ["maven"], "matplotlib": ["matplotlib"],
    "google cloud": ["google cloud", "gcp"], "material-ui": ["material-ui", "material ui", "mui"],
    "ocaml": ["ocaml"], "arduino": ["arduino"],
    "financial modeling": ["financial modeling", "financial modelling", "financial model"],
    "financial analysis": ["financial analysis", "finance"],
    "market research": ["market research", "market analysis", "market space"],
    "strategy": ["strategy", "strategies", "strategic"],
    "consulting": ["consulting", "consulted", "consultant"],
    "business analysis": ["business analysis", "business analyst", "business plan", "business plans"],
    "product management": ["product management", "product manager"],
    "microsoft office": ["microsoft office", "ms office"],
    "testing": ["testing", "unit tests", "junit"], "ecm": ["ecm", "enterprise content management"],
    "it support": ["it support", "help desk", "technical support"],
})
PATTERNS = {name: re.compile("|".join(rf"(?<![a-z0-9+#]){re.escape(a)}(?![a-z0-9+#])" for a in words))
            for name, words in SKILLS.items()}
# "C" alone is ambiguous, so count it only next to another language
PATTERNS["c"] = re.compile(r"c/c\+\+|c programming|embedded c\b|\bc(?=, (?:c\+\+|ocaml|java|python))|(?<=java, )c(?![a-z0-9+#])")

# Resume sections that should not decide which job titles match
SKIP = ("leadership", "honors", "awards", "activities", "interests", "extracurricular", "volunteer")
KEEP = ("education", "experience", "professional experience", "work experience", "projects",
        "skills", "technical skills", "skills and interests", "summary")


def core_text(text):
    lines, skipping = [], False
    for line in text.splitlines():
        head = line.strip().lower().rstrip(":")
        if head in KEEP:
            skipping = False
        elif len(head.split()) <= 4 and any(word in head for word in SKIP) and line.strip().isupper():
            skipping = True
        if not skipping:
            lines.append(line)
    return "\n".join(lines)


# A job with one of these in its title is skipped unless the resume has it too
NICHE = ["wordpress", "next.js", "mainframe", "cobol", "filenet", "ecm", "vue.js", "angular", ".net", "c#",
         "salesforce", "sap", "oracle", "sharepoint", "servicenow", "php", "ruby"]

LEVELS = {
    "Entry level / fresher": (2, r"senior|sr|lead|vp|vice president|president|chief|vp|vice president|president|chief|principal|staff|manager|director|architect|head|iii|iv"),
    "Mid level": (5, r"lead|principal|staff|director|architect|head|vp|vice president|president|chief"),
    "Senior": (99, None),
}


# Used to stop one kind of role filling the whole list (first match wins)
FAMILIES = {
    "real estate": r"real estate",
    "sales": r"sales",
    "admin": r"admin|assistant|coordinator",
    "consulting": r"consult",
    "finance": r"financ",
    "analyst": r"analyst",
    "product": r"product",
    "ai/ml": r"machine learning|\bml\b|\bai\b|data scien",
    "full stack": r"full[- ]?stack",
    "frontend": r"front[- ]?end|react|\bui\b|web|next\.js|javascript",
    "backend": r"back[- ]?end|python|java\b|\bapi\b",
    "it support": r"support|help desk|technician",
}


def family(title):
    return next((name for name, p in FAMILIES.items() if re.search(p, title.lower())), "other")


def extract_skills(text):
    text = " ".join(str(text).lower().split())
    # The plain substring check is much faster than a regex, so it goes first
    return {name for name, pattern in PATTERNS.items()
            if (name not in SKILLS or any(a in text for a in SKILLS[name])) and pattern.search(text)}


@lru_cache(maxsize=20000)
def job_skills(text):
    return frozenset(extract_skills(text))


def years_needed(text):
    found = re.findall(r"(\d{1,2})\s*(?:\+|(?:-|to)\s*\d{1,2}\+?)?\s*(?:years?|yrs?)[^.\n]{0,50}?experience",
                       str(text).lower())
    return max((int(n) for n in found if int(n) <= 15), default=0)


def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text(x_tolerance=1.5) or "" for page in pdf.pages)


def load_jobs(path="jobs.csv", limit=20000):
    df = pd.read_csv(path).rename(columns={"company_name": "company"})
    df = df.dropna(subset=["title", "description"])
    df = df.drop_duplicates(subset=["title", "description"])
    if len(df) > limit:
        df = df.sample(limit, random_state=42)
    if "company" not in df:
        df["company"] = ""
    df["company"] = df["company"].fillna("")
    df = df.reset_index(drop=True)
    df["years"] = df["description"].map(years_needed)
    label = (df["title"] + " " + df["company"].astype(str)).str.lower()
    df["unpaid"] = label.str.contains("volunteer|unpaid") | df["description"].str.lower().str.contains(
        r"\bunpaid\b|volunteer (?:position|role|opportunity)")
    return df


def build_index(jobs):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 max_features=30000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(jobs["title"] + " " + jobs["description"])
    vectorizer.title_matrix_ = vectorizer.transform(jobs["title"])  # computed once, not per upload
    return vectorizer, matrix


def recommend(resume_text, jobs, vectorizer, matrix, top_n=5, level="Entry level / fresher",
              volunteer=False):
    max_years, blocked = LEVELS[level]
    allowed = jobs["years"] <= max_years
    if blocked:
        allowed &= ~jobs["title"].str.lower().str.contains(rf"\b(?:{blocked})\b", regex=True)

    if not volunteer:
        allowed &= ~jobs["unpaid"]

    query = vectorizer.transform([core_text(resume_text)])
    text_scores = cosine_similarity(query, matrix)[0]
    title_scores = cosine_similarity(query, vectorizer.title_matrix_)[0]
    mine = extract_skills(resume_text)

    candidates = sorted(jobs.index[allowed], key=lambda i: text_scores[i] + title_scores[i],
                        reverse=True)[:500]
    best_text = max((text_scores[i] for i in candidates), default=0) or 1
    best_title = max((title_scores[i] for i in candidates), default=0) or 1

    results = []
    for i in candidates:
        title_skills = job_skills(jobs.at[i, "title"])
        if any(n in title_skills and n not in mine for n in NICHE):
            continue
        needed = job_skills(jobs.at[i, "description"]) | title_skills
        coverage = len(needed & mine) / (len(needed) + 2)  # +2: one shared skill is weak evidence
        score = (0.5 * coverage + 0.3 * text_scores[i] / best_text
                 + 0.2 * title_scores[i] / best_title)
        if len(needed & mine) < 2:
            score *= 0.6  # one shared skill is not enough evidence
        results.append({
            "title": jobs.at[i, "title"],
            "company": jobs.at[i, "company"],
            "score": float(score),
            "have": sorted(needed & mine),
            "missing": sorted(needed - mine),
        })
    # At most 40% of the list from one role family, then fill any gap with the next best
    ranked = sorted(results, key=lambda r: r["score"], reverse=True)
    cap, counts, picked, spare = max(2, round(top_n * 0.4)), {}, [], []
    for r in ranked:
        f = family(r["title"])
        if f == "other" or counts.get(f, 0) < cap:
            counts[f] = counts.get(f, 0) + 1
            picked.append(r)
        else:
            spare.append(r)
    picked = (picked[:top_n] + spare)[:top_n]
    return sorted(picked, key=lambda r: r["score"], reverse=True)