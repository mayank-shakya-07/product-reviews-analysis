# Web Scraping & Sentiment Analysis on Product Reviews

This repository contains a full Python data pipeline for extracting product reviews, performing Natural Language Processing (NLP), and generating actionable visual reports for cross-functional teams.

## Project Highlights
* **Web Scraping:** Utilizes `BeautifulSoup` and `requests` to build custom scrapers for extracting verified customer reviews, ratings, and timestamps. (Includes a robust dummy data generator for demonstration when live scraping is blocked).
* **NLP Preprocessing:** Employs Python's `NLTK` library to run preprocessing pipelines including lowercase conversion, tokenization, stop-word removal, and lemmatization.
* **Sentiment Analysis:** Implements VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment scoring to automatically classify customer feedback into positive, neutral, and negative tiers.
* **Data Visualization & Reporting:** Leverages `matplotlib`, `seaborn`, and `wordcloud` to generate n-gram frequency distributions, word clouds, and bar charts. Highlights recurring product defect themes to prioritize high-impact bug fixes and design updates.

## Project Structure
```
product_reviews_analysis/
│
├── src/
│   ├── scraper.py       # BeautifulSoup web scraper & data generator
│   ├── analyzer.py      # NLTK preprocessing & VADER sentiment scoring
│   └── visualizer.py    # Matplotlib/Seaborn visualization & reporting
│
├── data/                # Output directory for CSVs, PNGs, and Reports
├── main.py              # Main pipeline execution script
├── requirements.txt     # Python dependencies
└── README.md
```

## How to Run

1. **Install Dependencies**
   Navigate to the project directory and install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute the Pipeline**
   Run the main script to start the scraping, analysis, and visualization process:
   ```bash
   python main.py
   ```
   *(Note: The first run may take a moment as NLTK downloads necessary linguistic datasets like 'punkt' and 'wordnet').*

3. **View the Results**
   Check the `data/` folder for:
   * `processed_reviews.csv`: The complete dataset with VADER scores.
   * `positive_wordcloud.png` & `negative_wordcloud.png`: Visual representation of common words.
   * `sentiment_distribution.png`: Bar chart of sentiment tiers.
   * `recurring_defects.png`: N-gram chart highlighting specific product issues.
   * `actionable_feedback_report.txt`: A summary text report ready for engineering and product teams.
