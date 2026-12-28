"""Streamlit app: tech salary estimate from the notebook's model, with Gemini Q&A."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="Tech salary estimator")


@st.cache_resource
def load_files():
    return joblib.load("best_salary_model.joblib"), joblib.load("model_feature_columns.joblib")


model, COLUMNS = load_files()


def options(prefix):
    """Category names taken from the model's one-hot columns."""
    return [c[len(prefix):] for c in COLUMNS if c.startswith(prefix)]


SIZES = ["Unknown", "1 to 50", "51 to 200", "201 to 500", "501 to 1000",
         "1001 to 5000", "5001 to 10000", "10000+"]
SKILLS = {"python": "Python", "sql": "SQL", "r_lang": "R", "spark": "Spark", "aws": "AWS",
          "excel": "Excel", "tableau": "Tableau", "hadoop": "Hadoop",
          "tensorflow": "TensorFlow", "machine_learning": "Machine learning", "phd": "PhD"}

st.title("Tech salary estimator")
st.caption("Trained on US Glassdoor postings from 2017-18. Typical error is about $22K.")

role = st.selectbox("Role", options("job_"))
level = st.selectbox("Seniority", options("level_"))
state = st.selectbox("State", options("state_"))
sector = st.selectbox("Sector", options("sector_"))
ownership = st.selectbox("Type of ownership", options("own_"))
size = st.selectbox("Company size (employees)", SIZES)
rating = st.slider("Company rating", 1.0, 5.0, 3.7, 0.1)
age = st.number_input("Company age (years)", 0, 300, 25)
competitors = st.number_input("Number of listed competitors", 0, 4, 0)
same_state = st.checkbox("Job is in the same state as headquarters")
skills = st.multiselect("Skills in the job ad", list(SKILLS), format_func=SKILLS.get)
description = st.text_area("Job description (optional)")

if st.button("Estimate salary"):
    row = dict.fromkeys(COLUMNS, 0)
    values = {
        "Rating": rating,
        "company_age": np.log1p(min(age, 133.1)),   # same clip and log as the notebook
        "num_comp": competitors,
        "desc_len": min(len(description), 7666.5) if description else np.nan,
        "size_ord": np.nan if size == "Unknown" else SIZES.index(size) - 1,
        "same_state": int(same_state),
        "skill_count": len(skills),
        **{skill: int(skill in skills) for skill in SKILLS},
        f"job_{role}": 1, f"level_{level}": 1, f"state_{state}": 1,
        f"sector_{sector}": 1, f"own_{ownership}": 1,
    }
    row.update({k: v for k, v in values.items() if k in row})
    salary = float(model.predict(pd.DataFrame([row], columns=COLUMNS))[0])
    details = (f"{level} {role} in {state}, {sector}, skills: "
               f"{', '.join(SKILLS[s] for s in skills) or 'none listed'}")
    st.session_state.result = (details, salary)

if "result" in st.session_state:
    details, salary = st.session_state.result
    st.metric("Estimated salary per year", f"${salary:,.0f}K")
    st.caption(f"For: {details}")
    question = st.text_input("Ask about this estimate", "Which skills could help in this role?")
    if st.button("Ask Gemini"):
        prompt = (f"Job: {details}. A model trained on 2017-18 data estimates ${salary:.0f}K "
                  f"per year. Answer briefly and say when unsure. Do not invent how the "
                  f"model reached the number. Question: {question}")
        try:
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            reply = client.models.generate_content(model=st.secrets["GEMINI_MODEL"], contents=prompt)
            st.write(reply.text)
        except Exception as error:
            st.error(f"Gemini request failed. Check your key and model name. ({error})")
