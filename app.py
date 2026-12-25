import time
from pathlib import Path

import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.sql import SparkSession

BASE = Path(__file__).resolve().parent
PREP_DIR = BASE / "models" / "preprocessing"
MODEL_DIR = BASE / "models" / "logreg_final"


@st.cache_resource(show_spinner="Loading model...")
def load():
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("sentiment-app")
             .getOrCreate())
    prep = PipelineModel.load(PREP_DIR.as_uri())
    model = LogisticRegressionModel.load(MODEL_DIR.as_uri())
    return spark, prep, model


def predict_proba(text):
    spark, prep, model = load()
    df = spark.createDataFrame([(text,)], ["text"])
    # Apply the same text cleaning here that you used before training
    features = prep.transform(df)
    row = model.transform(features).select("probability").first()
    # Assumes label 0 = negative and label 1 = positive
    return float(row["probability"][0]), float(row["probability"][1])


st.title("Sentiment checker")

missing = [p for p in (PREP_DIR, MODEL_DIR) if not p.exists()]
if missing:
    st.error("Model folder not found: " + ", ".join(str(p) for p in missing))
    st.stop()

text = st.text_area("Text to analyze", placeholder="Type or paste a review")

if st.button("Predict sentiment", type="primary"):
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        neg, pos = predict_proba(text)
        if pos >= 0.5:
            st.success("Positive")
        else:
            st.error("Negative")

        col1, col2 = st.columns(2)
        col1.metric("Negative", f"{neg:.1%}")
        col2.metric("Positive", f"{pos:.1%}")
        st.progress(pos, text="Probability of positive")
