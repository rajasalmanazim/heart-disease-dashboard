# Heart Disease Dashboard

Interactive Streamlit dashboard for exploring a heart disease dataset.

**Live app:** <paste Streamlit link>

## What it does
- Sidebar filters: age, sex, chest pain type, disease status
- Key metrics: patient count, average age, average cholesterol, disease rate
- Charts: histogram, bar chart, box plot, scatter plot, correlation heatmap

## Data cleaning
- Removed duplicate rows
- Treated invalid values (ca > 3, thal = 0) as missing and filled with the mode
- Capped outliers with the IQR method (age, trestbps, chol, thalach, oldpeak)

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Tech
Python, Pandas, Plotly, Streamlit
