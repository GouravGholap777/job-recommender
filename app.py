from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st
from recommender import LEVELS, load_jobs, build_index, read_pdf, extract_skills, recommend

st.set_page_config(page_title="Career Ground", page_icon="🌱", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500&family=Manrope:wght@400;600&display=swap');
.stApp {background:radial-gradient(circle at 0% 0%, rgba(47,93,69,.14), transparent 40%), radial-gradient(circle at 100% 40%, rgba(242,193,78,.18), transparent 40%), #f8f7f3; background-attachment:fixed; color:#2a2a28;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1200px; padding-top:3rem;}
.stApp p, .stApp label, .stApp button {font-family:'Manrope',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family:'Cormorant Garamond',serif; color:#2a2a28;}
.hero {display:flex; flex-wrap:wrap; border:1px solid #e3e0d6; margin-bottom:40px;}
.copy {flex:1 1 340px; padding:48px 40px; align-self:center;}
.copy h1 {font-size:clamp(3rem,6vw,5.2rem); line-height:.98; font-weight:500; padding:0;}
.copy em {color:#2f5d45; text-shadow:2px 2px 0 #f1dfa6;}
.copy p {color:#66655f; max-width:340px; margin:20px 0 28px;}
.btn {display:inline-block; padding:12px 22px; margin:0 8px 8px 0; border:1px solid #2a2a28; font-size:.8rem; text-decoration:none !important;}
.dark {background:#2a2a28; color:#fff !important;}
.light {color:#2a2a28 !important;}
.photo {flex:1 1 420px; min-height:520px; position:relative; background:#dfe6da center/cover no-repeat;}
.badge {position:absolute; top:22px; right:22px; width:112px; height:112px; border-radius:50%; background:#f2c14e; color:#1f3d2d; display:flex; align-items:center; justify-content:center; text-align:center; transform:rotate(10deg); font-family:'Cormorant Garamond',serif; font-style:italic; font-weight:600; font-size:1.6rem; line-height:1; box-shadow:0 8px 20px rgba(0,0,0,.25);}
.badge::before {content:""; position:absolute; inset:7px; border:1px dashed #1f3d2d; border-radius:50%;}
.chip {display:inline-block; padding:3px 12px; margin:0 6px 6px 0; border:1px solid #2f5d45; font-size:.82rem;}
.have {background:#e3ece4;}
.miss {border:1px dashed #b7862a; background:#fbf1da;}
.foot {text-align:center; color:#8a887f; margin-top:48px; font-size:.8rem;}
</style>""", unsafe_allow_html=True)


def chips(skills, kind, empty="None"):
    if not skills:
        st.caption(empty)
        return
    st.markdown(" ".join(f'<span class="chip {kind}">{escape(s)}</span>' for s in skills),
                unsafe_allow_html=True)


def photo():
    path = Path(__file__).parent / "hero.jpg"
    if path.exists():
        return f"url(data:image/jpeg;base64,{b64encode(path.read_bytes()).decode()})"
    return "linear-gradient(160deg,#cfdccb,#7f9f86)"


@st.cache_resource
def setup():
    jobs = load_jobs()
    return (jobs, *build_index(jobs))


jobs, vectorizer, matrix = setup()

st.markdown(f"""<div class="hero"><div class="copy">
<h1>Your skills.<br>Your story.<br><em>The right role.</em></h1>
<p>Upload your resume to find matching jobs and see which skills to learn next.</p>
<a class="btn dark" href="#upload" target="_self">Upload your resume ↗</a>
<a class="btn light" href="#how" target="_self">See how it works</a></div>
<div class="photo" style="background-image:{photo()}"><div class="badge">Grow<br>here.</div></div></div>""",
            unsafe_allow_html=True)

st.header("Upload your resume", anchor="upload")
file = st.file_uploader("PDF only", type="pdf")
c1, c2 = st.columns(2)
level = c1.selectbox("Experience level", list(LEVELS))
top_n = c2.slider("Jobs to show", 3, 10, 5)
volunteer = st.checkbox("Include volunteer / unpaid roles")

if not file:
    st.header("How it works", anchor="how")
    steps = [("Upload", "Add your resume as a PDF."),
             ("Match", f"It is compared with {len(jobs):,} job postings."),
             ("Improve", "See the skills each job asks for that you do not list.")]
    for col, (head, body) in zip(st.columns(3), steps):
        with col.container(border=True):
            st.subheader(head)
            st.write(body)
else:
    text = read_pdf(file)
    if not text.strip():
        st.error("No text found. Upload a text-based PDF, not a scanned image.")
        st.stop()
    results = recommend(text, jobs, vectorizer, matrix, top_n, level, volunteer)
    if not results:
        st.warning("No suitable jobs at this experience level.")
        st.stop()
    st.header("Your skills")
    chips(sorted(extract_skills(text)), "")
    st.header("Matching jobs")
    for rank, job in enumerate(results, 1):
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.subheader(f"{rank}. {job['title']}")
            if job["company"]:
                left.caption(str(job["company"]))
            right.metric("Match score", f"{job['score']:.0%}")
            total = len(job["have"]) + len(job["missing"])
            st.caption(f"You match {len(job['have'])} of {total} tracked skills. "
                       "The job title and description also affect the score.")
            have, missing = st.columns(2)
            with have:
                st.write("**You have**")
                chips(job["have"], "have")
            with missing:
                st.write("**To learn**")
                chips(job["missing"], "miss", "No gaps among tracked skills.")

st.markdown('<div class="foot">Career Ground · An AI-based job recommendation project</div>',
            unsafe_allow_html=True)