import streamlit as st
import pandas as pd
import joblib
from src.analyzer import ReviewAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Page Config ---
st.set_page_config(page_title="Product Review Analyzer", page_icon="⭐", layout="wide")

st.title("🛍️ Product Review Sentiment & Rating Predictor")
st.markdown("Welcome to the interactive dashboard! This tool uses NLP and Machine Learning to analyze customer reviews, predict star ratings, and extract sentiment.")

# --- Load Models & Analyzers ---
@st.cache_resource
def load_analyzer():
    return ReviewAnalyzer()

@st.cache_resource
def load_ml_models():
    if os.path.exists("data/rating_predictor_model.pkl") and os.path.exists("data/tfidf_vectorizer.pkl"):
        model = joblib.load("data/rating_predictor_model.pkl")
        vectorizer = joblib.load("data/tfidf_vectorizer.pkl")
        return model, vectorizer
    return None, None

analyzer = load_analyzer()
model, vectorizer = load_ml_models()

# --- Sidebar ---
st.sidebar.header("Dashboard Menu")
menu = st.sidebar.radio("Navigation", ["Try it Yourself!", "View Project Visualizations"])

if menu == "Try it Yourself!":
    st.subheader("📝 Analyze Your Own Review")
    st.write("Type a mock product review below, and the AI will predict the star rating and analyze the sentiment.")
    
    user_input = st.text_area("Enter your review:", height=150, placeholder="Example: The battery life on this device is terrible, but the screen is beautiful.")
    
    if st.button("Analyze Review"):
        if user_input.strip() == "":
            st.warning("Please enter a review first!")
        else:
            with st.spinner("Analyzing text..."):
                # 1. NLP Preprocessing
                processed_text = analyzer.preprocess_text(user_input)
                
                # 2. VADER Sentiment
                vader_scores = analyzer.sia.polarity_scores(user_input)
                compound_score = vader_scores['compound']
                sentiment_tier = analyzer.get_sentiment_tier(compound_score)
                
                # 3. ML Prediction (if model is trained)
                predicted_rating = None
                if model and vectorizer:
                    tfidf = vectorizer.transform([processed_text])
                    predicted_rating = model.predict(tfidf)[0]
                
                # --- Display Results ---
                st.markdown("### 📊 Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(label="Predicted Rating", value=f"{predicted_rating} ⭐" if predicted_rating else "N/A")
                
                with col2:
                    sentiment_color = "🟢" if sentiment_tier == "Positive" else "🔴" if sentiment_tier == "Negative" else "⚪"
                    st.metric(label="Sentiment Tier", value=f"{sentiment_color} {sentiment_tier}")
                    
                with col3:
                    st.metric(label="VADER Compound Score", value=round(compound_score, 2))
                    
                st.write("---")
                st.markdown("#### 🧠 Behind the Scenes (NLP)")
                st.write("**Original Text:**", user_input)
                st.write("**Preprocessed Text (Lemmatized & No Stop Words):**", processed_text)

elif menu == "View Project Visualizations":
    st.subheader("📈 Project Data Insights")
    st.write("These visualizations were generated from our automated pipeline analyzing 5,000+ reviews.")
    
    tab1, tab2, tab3 = st.tabs(["Sentiment Distribution", "Word Clouds", "Actionable Defects"])
    
    with tab1:
        st.image("data/sentiment_distribution.png", use_column_width=True)
        if os.path.exists("data/confusion_matrix.png"):
            st.image("data/confusion_matrix.png", use_column_width=True, caption="ML Model Confusion Matrix")
            
    with tab2:
        st.markdown("### Positive Reviews")
        st.image("data/positive_wordcloud.png", use_column_width=True)
        st.markdown("### Negative Reviews")
        st.image("data/negative_wordcloud.png", use_column_width=True)
        
    with tab3:
        st.markdown("### Top Recurring Issues")
        st.image("data/recurring_defects.png", use_column_width=True)
        
        st.markdown("### Actionable Summary Report")
        if os.path.exists("data/actionable_feedback_report.txt"):
            with open("data/actionable_feedback_report.txt", "r") as f:
                report_content = f.read()
            st.text(report_content)
