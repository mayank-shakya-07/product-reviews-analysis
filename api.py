from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
from src.analyzer import ReviewAnalyzer

# Initialize FastAPI App
app = FastAPI(
    title="Product Review ML API",
    description="A REST API that uses NLP and Machine Learning to predict star ratings and sentiment from customer reviews.",
    version="1.0.0"
)

# Load Models
analyzer = ReviewAnalyzer()

model_path = "data/rating_predictor_model.pkl"
vectorizer_path = "data/tfidf_vectorizer.pkl"

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
else:
    model = None
    vectorizer = None
    print("Warning: ML models not found. Please run main.py to train them first.")

# Define Request Body Model
class ReviewRequest(BaseModel):
    review_text: str

# Define Response Body Model
class ReviewResponse(BaseModel):
    original_text: str
    processed_text: str
    vader_compound_score: float
    sentiment_tier: str
    predicted_star_rating: int | None

@app.get("/")
def home():
    return {"message": "Welcome to the Product Review ML API! Visit /docs for interactive documentation."}

@app.post("/analyze", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):
    if not request.review_text.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    # NLP Processing
    processed_text = analyzer.preprocess_text(request.review_text)
    
    # Sentiment Scoring
    vader_scores = analyzer.sia.polarity_scores(request.review_text)
    compound_score = vader_scores['compound']
    sentiment_tier = analyzer.get_sentiment_tier(compound_score)
    
    # ML Prediction
    predicted_rating = None
    if model and vectorizer:
        tfidf = vectorizer.transform([processed_text])
        predicted_rating = int(model.predict(tfidf)[0])
        
    return ReviewResponse(
        original_text=request.review_text,
        processed_text=processed_text,
        vader_compound_score=compound_score,
        sentiment_tier=sentiment_tier,
        predicted_star_rating=predicted_rating
    )
