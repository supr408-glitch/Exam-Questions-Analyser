import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Exam Question Analyzer", layout="wide")

st.title("🎯 Exam Question Analysis Bot")
st.write("Upload your past exam analysis CSV and query similar questions.")

# ---------- STEP 1: FILE UPLOAD ----------
uploaded_file = st.file_uploader(
    "📤 Upload Exam Analysis CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to continue.")
    st.stop()

# ---------- STEP 2: LOAD DATA ----------
df = pd.read_csv(uploaded_file)
df.columns = df.columns.str.lower().str.strip()

# Handle missing values
df['common_mistake'] = df['common_mistake'].fillna("Not enough data")
df['avg_score'] = df['avg_score'].fillna(df['avg_score'].mean())
df['frequency'] = df['frequency'].fillna(1)

# Difficulty mapping
difficulty_map = {'easy': 1, 'medium': 2, 'hard': 3}
df['difficulty_score'] = (
    df['difficulty']
    .astype(str)
    .str.lower()
    .map(difficulty_map)
    .fillna(2)
)

# ---------- STEP 3: IMPORTANCE SCORE ----------
df['importance_score'] = (
    df['frequency'] * 0.4 +
    df['marks'] * 0.3 +
    df['difficulty_score'] * 0.2 +
    (100 - df['avg_score']) * 0.1
)

# ---------- STEP 4: TF-IDF MODEL ----------
@st.cache_data
def build_tfidf(corpus):
    vectorizer = TfidfVectorizer(stop_words='english')
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix

vectorizer, tfidf_matrix = build_tfidf(df['question_text'].astype(str))

# ---------- STEP 5: USER QUERY ----------
query = st.text_input("🔹 Enter a question (or part of it):")

if query:
    user_vec = vectorizer.transform([query])
    similarity = cosine_similarity(user_vec, tfidf_matrix)

    best_idx = similarity.argmax()
    match_score = similarity[0][best_idx]

    if match_score < 0.15:
        st.warning("⚠️ No close match found in past papers.")
    else:
        q = df.iloc[best_idx]

        st.subheader("📊 Question Analysis Report")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"📘 **Year:** {q['year']}")
            st.write(f"📚 **Chapter:** {q['chapter']}")
            st.write(f"🧩 **Topic:** {q['topic']}")
            st.write(f"📝 **Question Type:** {q['question_type']}")

        with col2:
            st.write(f"🏷️ **Marks:** {q['marks']}")
            st.write(f"🔁 **Frequency:** {q['frequency']}")
            st.write(f"📉 **Avg Score:** {round(q['avg_score'], 2)}%")
            st.write(f"⭐ **Importance:** {round(q['importance_score'], 2)}")

        st.markdown("---")
        st.write(f"❌ **Common Mistake:** {q['common_mistake']}")
        st.write(f"🔮 **Match Strength:** {round(match_score * 100, 1)}%")
