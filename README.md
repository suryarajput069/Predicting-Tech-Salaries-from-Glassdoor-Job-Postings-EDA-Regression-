## Live demo

[Open the Tech Salary Estimator](https://gnuq2wtrtg4ietk8h9nym8.streamlit.app/)

A Streamlit app that estimates tech salaries from job details, using a tuned
Random Forest model trained on US Glassdoor postings from 2017-18.
Gemini API integration answers follow-up questions about each estimate.

**How to use**
1. Choose the role, seniority, location, company details and skills.
2. Click **Estimate salary**.
3. Ask a question and click **Ask Gemini**.

**Model performance:** test MAE of about $21.6K and R² of 0.44.
Treat the estimates as rough guidance, not current market salaries.
