from src.scraper import ProductReviewScraper
from src.analyzer import ReviewAnalyzer
from src.visualizer import ReviewVisualizer
from src.ml_model import RatingPredictor
import os
import sys

def main():
    print("==================================================")
    print(" Web Scraping & Sentiment Analysis on Product Reviews")
    print("==================================================\n")
    
    # 1. Scraping / Data Generation
    print("[Step 1] Initializing Scraper...")
    scraper = ProductReviewScraper()
    
    # In a real scenario, you would call:
    # df = scraper.scrape_real_website(num_pages=50)
    # But since websites block bots, we generate realistic dummy data representing 5,000+ reviews
    df = scraper.generate_dummy_data(num_reviews=5000)
    
    print(f"Total reviews acquired: {len(df)}\n")
    
    # 2. NLP Analysis & Sentiment Scoring
    print("[Step 2] Initializing NLP Analyzer...")
    analyzer = ReviewAnalyzer()
    processed_df = analyzer.analyze(df)
    
    # 3. Visualization & Reporting
    print("\n[Step 3] Initializing Visualizer & Reporting...")
    visualizer = ReviewVisualizer()
    visualizer.visualize_all(processed_df)

    # 4. Machine Learning Model (Rating Prediction)
    print("\n[Step 4] Training ML Model for Rating Prediction...")
    predictor = RatingPredictor()
    predictor.train_and_evaluate(processed_df)
    
    print("\n==================================================")
    print(" Pipeline Complete! Check the 'data/' directory for:")
    print(" - raw_reviews.csv")
    print(" - processed_reviews.csv")
    print(" - sentiment_distribution.png")
    print(" - positive_wordcloud.png")
    print(" - negative_wordcloud.png")
    print(" - recurring_defects.png")
    print(" - actionable_feedback_report.txt")
    print(" - ml_classification_report.txt (NEW)")
    print(" - confusion_matrix.png (NEW)")
    print(" - rating_predictor_model.pkl (NEW)")
    print("==================================================")

if __name__ == "__main__":
    main()
