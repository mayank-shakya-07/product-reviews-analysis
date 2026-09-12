# ⭐ Web Scraping & NLP Sentiment Analysis on Product Reviews

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange.svg)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📖 Description & Architecture

In the competitive e-commerce landscape, extracting actionable insights from thousands of customer reviews is critical for product engineering and design teams. 

This project is an end-to-end **Data Engineering and Machine Learning** pipeline built for extracting, cleaning, and analyzing product reviews. The project automatically categorizes customer feedback into sentiment tiers, identifies recurring product defects, and uses a Machine Learning model to predict customer star ratings based purely on the text they write.

### 🧠 Core Components:
1. **Data Extraction:** A custom scraper (built with `BeautifulSoup`) capable of targeting e-commerce DOM structures to extract reviews, ratings, and timestamps. (Includes a robust mock-data generator for local testing without bot-blocking).
2. **NLP Preprocessing Pipeline:** Utilizes `NLTK` to clean noisy text data via tokenization, stop-word removal, and lemmatization.
3. **Sentiment Analysis:** Uses **VADER (Valence Aware Dictionary and sEntiment Reasoner)** to score the compound sentiment polarity of the text, categorizing them into Positive, Neutral, or Negative tiers.
4. **Machine Learning Predictor:** Transforms text data into numerical vectors using **TF-IDF**, and trains a **Naive Bayes Classifier** (`scikit-learn`) to accurately predict a 1-5 star rating based on the review's content.
5. **Interactive Dashboard:** A frontend **Streamlit** application allowing cross-functional teams to interact with the ML model and visualize insights (Word Clouds, N-Gram frequency distributions).

---

## 🏗️ Infrastructure & Containerization

This project is fully containerized for seamless cross-platform deployment and includes a Continuous Integration (CI) pipeline.

### Infrastructure Features:
- **Dockerized Environment:** The entire application, including the ML model and the Streamlit frontend, is packaged into a lightweight Docker container.
- **Docker Compose:** Simplifies local orchestration and port mapping.
- **GitHub Actions (CI/CD):** Automated workflow located in `.github/workflows/ci.yml` that provisions an Ubuntu runner, installs dependencies, downloads NLTK corpora, and executes the pipeline to ensure artifact generation integrity on every push.

---

## 🚀 How to Run Locally

### Option 1: Using Docker (Recommended)
You don't need to install Python or any dependencies on your local machine. Just use Docker!

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/product-reviews-analysis.git
   cd product-reviews-analysis
   ```
2. Build and run the container using Docker Compose:
   ```bash
   docker-compose up --build
   ```
3. Open your browser and navigate to `http://localhost:8501` to view the interactive dashboard!

### Option 2: Using Python Virtual Environment
1. Clone the repo and navigate to the directory.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the data pipeline (to train the ML model and generate charts):
   ```bash
   python main.py
   ```
5. Launch the Streamlit Web App:
   ```bash
   streamlit run app.py
   ```

---

## 📂 Project Structure

```text
product_reviews_analysis/
│
├── .github/workflows/   # CI/CD pipelines
├── src/
│   ├── scraper.py       # Web scraping & synthetic data generation
│   ├── analyzer.py      # NLTK preprocessing & VADER scoring
│   ├── visualizer.py    # Matplotlib/Seaborn charting logic
│   └── ml_model.py      # TF-IDF Vectorization & Naive Bayes classifier
│
├── data/                # Generated datasets, serialized ML models, and images
├── app.py               # Streamlit interactive web dashboard
├── main.py              # Orchestration script for the data pipeline
├── Dockerfile           # Docker container configuration
├── docker-compose.yml   # Multi-container orchestration (if extended)
├── requirements.txt     # Python dependencies
└── README.md            # You are here!
```

---

## 📈 Visual Outputs

Once the pipeline runs, you will find the following generated in the `data/` folder:
- **`sentiment_distribution.png`**: Bar charts representing overall product health.
- **`recurring_defects.png`**: N-gram charts highlighting specific bugs (e.g., "battery dies", "screen cracked") for engineering teams.
- **`actionable_feedback_report.txt`**: A text-based summary of prioritized issues.
- **`confusion_matrix.png`**: Accuracy and misclassification mapping of the ML rating predictor.
