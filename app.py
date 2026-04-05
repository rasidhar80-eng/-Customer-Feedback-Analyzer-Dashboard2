import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import numpy as np
import os

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:5000")

st.set_page_config(page_title="Customer Feedback Analyzer", layout="wide", page_icon="📊")

st.title("📊 Customer Feedback Analyzer Dashboard")
st.markdown("Process thousands of customer reviews to group similar complaints and extract the most frequent suggestions for product improvement.")

@st.cache_data(ttl=60)
def fetch_data():
    try:
        response = requests.get(f"{BACKEND_URL}/data")
        if response.status_code == 200:
            data = response.json()
            df = pd.DataFrame(data["dataframe"])
            # The cluster labels keys in JSON might have become strings
            cluster_labels = {int(k): v for k, v in data["cluster_labels"].items()}
            return df, cluster_labels
        else:
            st.error("Failed to fetch data from backend.")
            return pd.DataFrame(), {}
    except Exception as e:
        st.error(f"Could not connect to backend at {BACKEND_URL}: {e}")
        return pd.DataFrame(), {}

df, cluster_labels = fetch_data()

if df.empty:
    st.warning("No data retrieved from backend. Please ensure the Flask API is running.")
    st.stop()

# --- 1. Embeddings & Clustering via Similarity ---
st.header("1. Feedback Clustering (Embeddings & Similarity)")

col1, col2 = st.columns(2)

with col1:
    fig_topic = px.pie(df, names='Topic', title='Feedback Distribution by Topic')
    st.plotly_chart(fig_topic, use_container_width=True)

with col2:
    st.subheader("Context Compression (Top Keywords)")
    for i, label in cluster_labels.items():
        st.write(f"**Cluster {i}**: {label}")

# --- 2. Sentiment Mapping ---
st.header("2. Sentiment Mapping")

fig_sentiment = px.histogram(df, x='Sentiment', color='Sentiment_Label', 
                             title='Sentiment Score Distribution',
                             color_discrete_map={'Negative': 'red', 'Neutral': 'gray', 'Positive': 'green'})
st.plotly_chart(fig_sentiment, use_container_width=True)


# --- 3. Product Feedback Dashboard (Prioritized List) ---
st.header("3. Prioritized Action List for Next Update")
st.markdown("Based on negative sentiment mass and frequency of complaints.")

# Prioritize clusters that are most negative and voluminous
priority_df = df[df['Sentiment'] < 0].groupby('Topic').size().reset_index(name='Complaints Count')
priority_df = priority_df.sort_values(by='Complaints Count', ascending=False).reset_index(drop=True)

priority_df.index = np.arange(1, len(priority_df) + 1)
st.table(priority_df)

st.subheader("Sample Reviews for Top Priority Topic")
if not priority_df.empty:
    top_topic = priority_df.iloc[0]['Topic']
    sample_reviews = df[(df['Topic'] == top_topic) & (df['Sentiment'] < 0)].head(5)['Review']
    for review in sample_reviews:
        st.info(review)

# --- 4. Check / Test Model ---
st.header("4. Check Model (Test Custom Review)")
st.markdown("Enter a test review below to see how the model classifies its topic and sentiment via the backend API.")

user_review = st.text_area("Customer Review", placeholder="Type a sample review here...")

if st.button("Check Model"):
    if user_review.strip():
        try:
            res = requests.post(f"{BACKEND_URL}/predict", json={"review": user_review})
            if res.status_code == 200:
                result = res.json()
                st.success("Analysis Complete!")
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Predicted Topic", result["topic_pred"])
                col_b.metric("Sentiment Score", round(result["sentiment_score"], 2))
                col_c.metric("Sentiment Label", result["sentiment_label"])
            else:
                err = res.json().get("error", "An error occurred on the backend")
                st.error(f"⚠️ Error: {err}")
        except Exception as e:
            st.error(f"Could not connect to backend: {e}")
    else:
        st.warning("Please enter a review to check.")
