from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Heart Disease Dashboard", layout="wide")

@st.cache_data
def load():
    return pd.read_csv(Path(__file__).parent / "heart_clean.csv")

df = load()
st.title("Heart Disease Dashboard")
st.caption("Exploratory analysis of the cleaned heart disease dataset")

# Sidebar filters
st.sidebar.header("Filters")
age_min, age_max = int(df["age"].min()), int(df["age"].max())
age_range = st.sidebar.slider("Age range", age_min, age_max, (age_min, age_max))
sex = st.sidebar.multiselect("Sex", df["sex_label"].unique(), default=list(df["sex_label"].unique()))
cp = st.sidebar.multiselect("Chest pain type", df["cp_label"].unique(), default=list(df["cp_label"].unique()))
status = st.sidebar.multiselect("Status", df["target_label"].unique(), default=list(df["target_label"].unique()))

f = df[
    df["age"].between(*age_range)
    & df["sex_label"].isin(sex)
    & df["cp_label"].isin(cp)
    & df["target_label"].isin(status)
]

if f.empty:
    st.warning("No patients match these filters.")
    st.stop()

# Key metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients", len(f))
c2.metric("Average age", f"{f['age'].mean():.1f}")
c3.metric("Average cholesterol", f"{f['chol'].mean():.0f} mg/dl")
c4.metric("Disease rate", f"{(f['target'] == 1).mean() * 100:.1f}%")

# Charts
left, right = st.columns(2)
with left:
    st.plotly_chart(px.histogram(f, x="age", nbins=15, color="target_label",
                    title="Age Distribution", labels={"age": "Age (years)", "target_label": "Status"}),
                    use_container_width=True)
    st.plotly_chart(px.box(f, x="target_label", y="chol", color="target_label",
                    title="Cholesterol by Status", labels={"chol": "Cholesterol (mg/dl)", "target_label": "Status"}),
                    use_container_width=True)
with right:
    counts = f.groupby(["cp_label", "target_label"]).size().reset_index(name="count")
    st.plotly_chart(px.bar(counts, x="cp_label", y="count", color="target_label", barmode="group",
                    title="Chest Pain Type by Status", labels={"cp_label": "Chest pain type", "target_label": "Status"}),
                    use_container_width=True)
    st.plotly_chart(px.scatter(f, x="age", y="thalach", color="target_label",
                    title="Age vs Max Heart Rate", labels={"thalach": "Max heart rate (bpm)", "age": "Age (years)", "target_label": "Status"}),
                    use_container_width=True)

st.plotly_chart(px.imshow(f.select_dtypes("number").corr(), text_auto=".2f",
                color_continuous_scale="RdBu_r", title="Correlation Heatmap"),
                use_container_width=True)

with st.expander("View filtered data"):
    st.dataframe(f)
