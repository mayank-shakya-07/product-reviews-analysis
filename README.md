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
│   ├── visualizer.py    # Matplotlib/Seaborn visualization & reporting
│   └── ml_model.py      # Scikit-learn Naive Bayes Rating Predictor
│
├── data/                # Output directory for CSVs, PNGs, and Reports
├── main.py              # Main pipeline execution script
├── app.py               # Streamlit Interactive Web Dashboard
├── create_notebook.py   # Script to generate Jupyter Notebook
├── Product_Reviews_Analysis.ipynb # Jupyter Notebook walkthrough
├── Dockerfile           # Docker configuration for containerization
├── requirements.txt     # Python dependencies
└── README.md
```

## How to Run

### 1. Local Python Environment
Navigate to the project directory and install the required packages:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate
pip install -r requirements.txt
```

Execute the core pipeline:
```bash
python main.py
```

### 2. Interactive Streamlit Dashboard
To launch the web interface and interact with the Machine Learning model:
```bash
streamlit run app.py
```

### 3. REST API (FastAPI)
To expose your Machine Learning model as a production-ready REST API:
```bash
uvicorn api:app --reload
```
Navigate to `http://localhost:8000/docs` to see the auto-generated Swagger UI and test the API endpoints!

### 4. Docker Container
To run the entire dashboard inside a Docker container (no local Python setup required):
```bash
docker build -t product-reviews-analyzer .
docker run -p 8501:8501 product-reviews-analyzer
```
Navigate to `http://localhost:8501` in your browser.

## View the Results
Check the `data/` folder for:
   * `processed_reviews.csv`: The complete dataset with VADER scores.
   * `positive_wordcloud.png` & `negative_wordcloud.png`: Visual representation of common words.
   * `sentiment_distribution.png`: Bar chart of sentiment tiers.
   * `recurring_defects.png`: N-gram chart highlighting specific product issues.
   * `actionable_feedback_report.txt`: A summary text report ready for engineering and product teams.
