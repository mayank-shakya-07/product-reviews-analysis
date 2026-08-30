import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

class RatingPredictor:
    def __init__(self, output_dir="data"):
        self.output_dir = output_dir
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = MultinomialNB()
        
    def train_and_evaluate(self, df):
        print("Preparing data for Machine Learning model...")
        
        # We need text and rating
        # Drop rows where processed_text is NaN or empty
        df = df.dropna(subset=['processed_text', 'rating'])
        df = df[df['processed_text'].str.strip() != '']
        
        X = df['processed_text']
        y = df['rating']
        
        # Split into training and testing sets (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Vectorizing text using TF-IDF...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        print("Training Naive Bayes Classifier...")
        self.model.fit(X_train_tfidf, y_train)
        
        print("Evaluating Model...")
        predictions = self.model.predict(X_test_tfidf)
        
        # Generate Classification Report
        report = classification_report(y_test, predictions)
        print("\nClassification Report:\n", report)
        
        # Save the report to text
        with open(f"{self.output_dir}/ml_classification_report.txt", "w") as f:
            f.write("Machine Learning Model: Naive Bayes Rating Predictor\n")
            f.write("====================================================\n\n")
            f.write(report)
            
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
        plt.title('Confusion Matrix: Predicted vs Actual Ratings')
        plt.xlabel('Predicted Rating')
        plt.ylabel('Actual Rating')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/confusion_matrix.png")
        plt.close()
        
        # Save the trained model and vectorizer for future use
        joblib.dump(self.model, f"{self.output_dir}/rating_predictor_model.pkl")
        joblib.dump(self.vectorizer, f"{self.output_dir}/tfidf_vectorizer.pkl")
        
        print(f"Model and evaluation metrics saved to {self.output_dir}/")
        
    def predict_new_review(self, text, analyzer):
        """Helper to predict rating for a brand new review string."""
        processed = analyzer.preprocess_text(text)
        tfidf = self.vectorizer.transform([processed])
        prediction = self.model.predict(tfidf)
        return prediction[0]
