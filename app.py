from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Heart Disease Dashboard", layout="wide")


@st.cache_data
def load():
    root = Path(__file__).parent
    path = root / "heart.csv"
    if not path.exists():
        st.error(f"heart.csv not found. Files here: {[p.name for p in root.iterdir()]}")
        st.stop()
    d = pd.read_csv(path).drop_duplicates().reset_index(drop=True)

    # Invalid values -> missing -> filled with mode
    d.loc[d["ca"] > 3, "ca"] = np.nan
    d.loc[d["thal"] == 0, "thal"] = np.nan
    for c in ["ca", "thal"]:
        d[c] = d[c].fillna(d[c].mode()[0])

    # Outliers: cap with the IQR method
    for c in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
        q1, q3 = d[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        d[c] = d[c].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    # Readable labels
    d["sex_label"] = d["sex"].map({1: "Male", 0: "Female"})
    d["target_label"] = d["target"].map({1: "Disease", 0: "No disease"})
    d["cp_label"] = d["cp"].map({0: "Typical angina", 1: "Atypical angina",
                                 2: "Non-anginal", 3: "Asymptomatic"})
    return d


df = load()
st.title("Heart Disease Dashboard")
st.caption("Exploratory analysis of the heart disease dataset")

# Sidebar filters
st.sidebar.header("Filters")
age_min, age_max = int(df["age"].min()), int(df["age"].max())
age_range = st.sidebar.slider("Age range", age_min, age_max, (age_min, age_max))
sex = st.sidebar.multiselect("Sex", sorted(df["sex_label"].unique()),
                             default=sorted(df["sex_label"].unique()))
cp = st.sidebar.multiselect("Chest pain type", sorted(df["cp_label"].unique()),
                            default=sorted(df["cp_label"].unique()))
status = st.sidebar.multiselect("Status", sorted(df["target_label"].unique()),
                                default=sorted(df["target_label"].unique()))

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
    st.plotly_chart(
        px.histogram(f, x="age", nbins=15, color="target_label",
                     title="Age Distribution",
                     labels={"age": "Age (years)", "target_label": "Status"}),
        use_container_width=True)
    st.plotly_chart(
        px.box(f, x="target_label", y="chol", color="target_label",
               title="Cholesterol by Status",
               labels={"chol": "Cholesterol (mg/dl)", "target_label": "Status"}),
        use_container_width=True)
with right:
    counts = f.groupby(["cp_label", "target_label"]).size().reset_index(name="count")
    st.plotly_chart(
        px.bar(counts, x="cp_label", y="count", color="target_label", barmode="group",
               title="Chest Pain Type by Status",
               labels={"cp_label": "Chest pain type", "target_label": "Status"}),
        use_container_width=True)
    st.plotly_chart(
        px.scatter(f, x="age", y="thalach", color="target_label",
                   title="Age vs Max Heart Rate",
                   labels={"thalach": "Max heart rate (bpm)", "age": "Age (years)",
                           "target_label": "Status"}),
        use_container_width=True)

st.plotly_chart(
    px.imshow(f.select_dtypes("number").corr(), text_auto=".2f",
              color_continuous_scale="RdBu_r", title="Correlation Heatmap"),
    use_container_width=True)

with st.expander("View filtered data"):
    st.dataframe(f)
