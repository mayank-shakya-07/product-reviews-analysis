import nbformat as nbf

nb = nbf.v4.new_notebook()

nb['cells'] = [
    nbf.v4.new_markdown_cell("# Web Scraping & Sentiment Analysis on Product Reviews\nThis notebook demonstrates a full end-to-end data pipeline: Data Extraction (Scraping), NLP Preprocessing, Sentiment Analysis, and Machine Learning."),
    
    nbf.v4.new_markdown_cell("## 1. Import Dependencies and Setup Environment"),
    nbf.v4.new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom src.scraper import ProductReviewScraper\nfrom src.analyzer import ReviewAnalyzer\nfrom src.visualizer import ReviewVisualizer\nfrom src.ml_model import RatingPredictor\n\n# Configure visual settings\n%matplotlib inline\nsns.set_theme(style='whitegrid')"),
    
    nbf.v4.new_markdown_cell("## 2. Data Extraction / Scraping\nWe will extract customer reviews. In a real-world scenario, we'd use BeautifulSoup to parse the HTML. Here, we generate realistic mock data representing 5,000+ reviews to avoid bot blocks."),
    nbf.v4.new_code_cell("scraper = ProductReviewScraper()\ndf = scraper.generate_dummy_data(5000)\ndf.head()"),
    
    nbf.v4.new_markdown_cell("## 3. NLP Preprocessing and Sentiment Analysis (NLTK & VADER)\nWe apply tokenization, stop-word removal, and lemmatization. Then we use VADER to score the sentiment (Positive, Neutral, Negative)."),
    nbf.v4.new_code_cell("analyzer = ReviewAnalyzer()\nprocessed_df = analyzer.analyze(df)\nprocessed_df[['text', 'processed_text', 'sentiment_tier']].head()"),
    
    nbf.v4.new_markdown_cell("## 4. Visualizing Sentiment Distribution"),
    nbf.v4.new_code_cell("plt.figure(figsize=(8,6))\nsns.countplot(data=processed_df, x='sentiment_tier', order=['Positive', 'Neutral', 'Negative'], hue='sentiment_tier', palette=['#2ecc71', '#95a5a6', '#e74c3c'], legend=False)\nplt.title('Sentiment Distribution')\nplt.show()"),
    
    nbf.v4.new_markdown_cell("## 5. Visualizing Word Clouds\nWord clouds help us instantly understand the most common words in both positive and negative reviews."),
    nbf.v4.new_code_cell("visualizer = ReviewVisualizer()\nvisualizer.generate_word_clouds(processed_df)\n\n# Display the generated images\nfrom IPython.display import Image, display\ndisplay(Image(filename='data/positive_wordcloud.png'))\ndisplay(Image(filename='data/negative_wordcloud.png'))"),
    
    nbf.v4.new_markdown_cell("## 6. Actionable Insights: N-gram Analysis for Recurring Defects\nWe can find specific bugs (e.g., 'battery drains') by looking at 2-grams in negative reviews."),
    nbf.v4.new_code_cell("visualizer.generate_ngram_distribution(processed_df, n=2)\ndisplay(Image(filename='data/recurring_defects.png'))"),
    
    nbf.v4.new_markdown_cell("## 7. Machine Learning: Predicting Star Ratings\nFinally, we train a Naive Bayes classifier on the TF-IDF vectorized text to predict the exact star rating (1-5) given a review."),
    nbf.v4.new_code_cell("predictor = RatingPredictor()\npredictor.train_and_evaluate(processed_df)\ndisplay(Image(filename='data/confusion_matrix.png'))"),
    
    nbf.v4.new_markdown_cell("## Conclusion\nWe successfully built an automated pipeline that ingests raw product reviews, cleans the text via NLP, classifies sentiment, extracts actionable insights for product teams, and trains a predictive ML model.")
]

with open('Product_Reviews_Analysis.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Created Jupyter Notebook: Product_Reviews_Analysis.ipynb")
