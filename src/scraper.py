import requests
from bs4 import BeautifulSoup
import pandas as pd
import random
from datetime import datetime, timedelta
from tqdm import tqdm
import time

class ProductReviewScraper:
    def __init__(self, base_url=""):
        self.base_url = base_url
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
        }
        
    def scrape_real_website(self, num_pages=50):
        """
        Template for scraping a real e-commerce website using BeautifulSoup.
        Note: You will need to adapt the CSS selectors based on the target website.
        """
        all_reviews = []
        for page in tqdm(range(1, num_pages + 1), desc="Scraping pages"):
            url = f"{self.base_url}?page={page}"
            try:
                response = requests.get(url, headers=self.headers, timeout=10)
                if response.status_code != 200:
                    print(f"Failed to fetch page {page}")
                    continue
                    
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Example CSS selectors (these need to be adjusted for actual websites)
                review_blocks = soup.find_all('div', class_='review-container')
                
                for block in review_blocks:
                    review_text = block.find('span', class_='review-text').text.strip() if block.find('span', class_='review-text') else ""
                    rating = block.find('i', class_='review-rating').text.strip() if block.find('i', class_='review-rating') else ""
                    timestamp = block.find('span', class_='review-date').text.strip() if block.find('span', class_='review-date') else ""
                    
                    if review_text:
                        all_reviews.append({
                            'text': review_text,
                            'rating': rating,
                            'timestamp': timestamp
                        })
                
                # Respectful scraping delay
                time.sleep(random.uniform(1, 3))
                
            except Exception as e:
                print(f"Error scraping page {page}: {e}")
                
        return pd.DataFrame(all_reviews)

    def generate_dummy_data(self, num_reviews=5000):
        """
        Generates dummy verified reviews to demonstrate the pipeline,
        in case web scraping is blocked by Captchas or anti-bot systems.
        """
        print(f"Generating {num_reviews} dummy verified customer reviews for demonstration...")
        
        positive_templates = [
            "Great product, works exactly as described. Battery life is amazing.",
            "I love the design and the performance is top notch. Highly recommended!",
            "Fast shipping and excellent build quality. Will buy again.",
            "Super easy to set up. Very intuitive interface.",
            "Best purchase I've made this year. The screen resolution is beautiful."
        ]
        
        neutral_templates = [
            "It's okay. Does the job but nothing spectacular.",
            "Decent for the price, but the plastic feels a bit cheap.",
            "Setup was a bit confusing, but it works fine now.",
            "Average product. The battery lasts about a day.",
            "Meets expectations. Nothing more, nothing less."
        ]
        
        negative_templates = [
            "Terrible experience. The device keeps freezing and the screen cracked.",
            "Battery drains way too fast. Constant connection drops.",
            "Complete waste of money. The software is extremely buggy and UI is awful.",
            "Arrived broken. Customer support was unresponsive. The power button gets stuck.",
            "Overheating issues after 10 minutes of use. Very disappointing design."
        ]
        
        def generate_review():
            sentiment = random.choices(["positive", "neutral", "negative"], weights=[0.6, 0.2, 0.2])[0]
            if sentiment == "positive":
                text = random.choice(positive_templates)
                rating = random.randint(4, 5)
            elif sentiment == "neutral":
                text = random.choice(neutral_templates)
                rating = 3
            else:
                text = random.choice(negative_templates)
                rating = random.randint(1, 2)
                
            # Random date within the last 2 years
            days_ago = random.randint(0, 730)
            date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            
            return {
                "review_id": f"REV-{random.randint(100000, 999999)}",
                "text": text,
                "rating": rating,
                "timestamp": date,
                "verified_purchase": True
            }

        data = [generate_review() for _ in range(num_reviews)]
        df = pd.DataFrame(data)
        
        # Save to CSV
        df.to_csv("data/raw_reviews.csv", index=False)
        print("Saved raw reviews to data/raw_reviews.csv")
        return df

if __name__ == "__main__":
    scraper = ProductReviewScraper()
    df = scraper.generate_dummy_data(5000)
    print(df.head())
