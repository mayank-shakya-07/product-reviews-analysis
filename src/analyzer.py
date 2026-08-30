import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import string
import os

class ReviewAnalyzer:
    def __init__(self):
        # Ensure required NLTK data is downloaded
        self._download_nltk_data()
        
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.sia = SentimentIntensityAnalyzer()
        
    def _download_nltk_data(self):
        """Downloads required NLTK resources."""
        resources = ['punkt', 'stopwords', 'wordnet', 'vader_lexicon', 'punkt_tab']
        for res in resources:
            try:
                nltk.data.find(f'tokenizers/{res}')
            except LookupError:
                try:
                    nltk.data.find(f'corpora/{res}')
                except LookupError:
                    try:
                        nltk.data.find(f'sentiment/{res}')
                    except LookupError:
                        print(f"Downloading NLTK resource: {res}")
                        nltk.download(res, quiet=True)

    def preprocess_text(self, text):
        """
        NLP Preprocessing Pipeline:
        1. Lowercase
        2. Tokenization
        3. Punctuation removal
        4. Stop-word removal
        5. Lemmatization
        """
        if not isinstance(text, str):
            return ""
            
        # Lowercase
        text = text.lower()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove punctuation & stopwords, then Lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in string.punctuation and token not in self.stop_words:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
                
        return " ".join(processed_tokens)

    def get_sentiment_tier(self, compound_score):
        """Classify sentiment into positive, neutral, negative tiers."""
        if compound_score >= 0.05:
            return 'Positive'
        elif compound_score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    def analyze(self, df):
        """Runs the full analysis pipeline on the DataFrame."""
        print("Starting NLP text preprocessing...")
        df['processed_text'] = df['text'].apply(self.preprocess_text)
        
        print("Calculating VADER sentiment scores...")
        # Get VADER scores
        df['vader_scores'] = df['text'].apply(lambda x: self.sia.polarity_scores(str(x)))
        df['compound_score'] = df['vader_scores'].apply(lambda x: x['compound'])
        
        print("Classifying feedback into sentiment tiers...")
        df['sentiment_tier'] = df['compound_score'].apply(self.get_sentiment_tier)
        
        # Save processed data
        if not os.path.exists('data'):
            os.makedirs('data')
        df.to_csv("data/processed_reviews.csv", index=False)
        print("Saved processed data to data/processed_reviews.csv")
        
        return df
