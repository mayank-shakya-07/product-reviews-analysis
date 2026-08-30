import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from nltk.util import ngrams
from collections import Counter
import os

class ReviewVisualizer:
    def __init__(self, output_dir="data"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        # Set visualization style
        sns.set_theme(style="whitegrid")
        
    def generate_word_clouds(self, df):
        """Generates word clouds for positive and negative reviews."""
        print("Generating Word Clouds...")
        
        # Positive Word Cloud
        positive_text = " ".join(df[df['sentiment_tier'] == 'Positive']['processed_text'])
        if positive_text:
            wc_pos = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(positive_text)
            plt.figure(figsize=(10, 5))
            plt.imshow(wc_pos, interpolation='bilinear')
            plt.axis('off')
            plt.title('Positive Reviews Word Cloud', fontsize=16)
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/positive_wordcloud.png")
            plt.close()

        # Negative Word Cloud (Highlighting Defects)
        negative_text = " ".join(df[df['sentiment_tier'] == 'Negative']['processed_text'])
        if negative_text:
            wc_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(negative_text)
            plt.figure(figsize=(10, 5))
            plt.imshow(wc_neg, interpolation='bilinear')
            plt.axis('off')
            plt.title('Negative Reviews Word Cloud (Defects)', fontsize=16)
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/negative_wordcloud.png")
            plt.close()
            
    def generate_sentiment_distribution(self, df):
        """Creates a bar chart showing the distribution of sentiment tiers."""
        print("Generating Sentiment Distribution Chart...")
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x='sentiment_tier', order=['Positive', 'Neutral', 'Negative'], palette=['#2ecc71', '#95a5a6', '#e74c3c'])
        plt.title('Distribution of Customer Sentiment', fontsize=16)
        plt.xlabel('Sentiment Tier')
        plt.ylabel('Number of Reviews')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/sentiment_distribution.png")
        plt.close()

    def generate_ngram_distribution(self, df, n=2, top_k=10):
        """Generates n-gram frequency distribution to find recurring themes."""
        print(f"Generating Top {top_k} {n}-gram Distribution for Negative Reviews...")
        
        # Focus on negative reviews for actionable defect finding
        negative_reviews = df[df['sentiment_tier'] == 'Negative']['processed_text'].dropna()
        
        all_words = " ".join(negative_reviews).split()
        n_grams = list(ngrams(all_words, n))
        n_grams_freq = Counter(n_grams)
        
        top_ngrams = n_grams_freq.most_common(top_k)
        
        if not top_ngrams:
            print("Not enough data for n-grams.")
            return

        ngram_labels = [' '.join(gram[0]) for gram in top_ngrams]
        ngram_counts = [gram[1] for gram in top_ngrams]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=ngram_counts, y=ngram_labels, palette='rocket')
        plt.title(f'Top {top_k} Recurring Defect Themes (Bi-grams)', fontsize=16)
        plt.xlabel('Frequency')
        plt.ylabel('Theme')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/recurring_defects.png")
        plt.close()
        
    def generate_actionable_summary(self, df):
        """Generates a text summary report for cross-functional teams."""
        print("Generating Actionable Summary Report...")
        total_reviews = len(df)
        sentiments = df['sentiment_tier'].value_counts()
        
        report_path = f"{self.output_dir}/actionable_feedback_report.txt"
        with open(report_path, 'w') as f:
            f.write("====================================================\n")
            f.write("      ACTIONABLE PRODUCT FEEDBACK SUMMARY\n")
            f.write("====================================================\n\n")
            
            f.write(f"Total Reviews Analyzed: {total_reviews}\n\n")
            
            f.write("SENTIMENT BREAKDOWN:\n")
            f.write("--------------------\n")
            for sentiment, count in sentiments.items():
                percentage = (count / total_reviews) * 100
                f.write(f"- {sentiment}: {count} ({percentage:.1f}%)\n")
                
            f.write("\nPRIORITY HIGH-IMPACT BUG FIXES & DESIGN UPDATES:\n")
            f.write("-------------------------------------------------\n")
            f.write("Based on negative feedback analysis, the following areas require immediate engineering and product attention:\n\n")
            
            # Simple keyword extraction for the report
            negative_text = " ".join(df[df['sentiment_tier'] == 'Negative']['processed_text']).split()
            word_counts = Counter(negative_text)
            
            # Look for common issue-related words
            issue_keywords = ['battery', 'freeze', 'broken', 'software', 'screen', 'button', 'support', 'overheating', 'connection']
            found_issues = {k: word_counts[k] for k in issue_keywords if k in word_counts}
            
            sorted_issues = sorted(found_issues.items(), key=lambda x: x[1], reverse=True)
            
            for issue, count in sorted_issues:
                f.write(f"-> ISSUE: {issue.capitalize()} (Mentioned {count} times)\n")
                f.write("   Recommendation: Investigate root cause and prioritize in next sprint.\n\n")

            f.write("Note: Please refer to the visual reports in the 'data/' folder for word clouds and n-gram distributions.\n")
            
        print(f"Summary report generated at: {report_path}")

    def visualize_all(self, df):
        """Runs the entire visualization pipeline."""
        self.generate_sentiment_distribution(df)
        self.generate_word_clouds(df)
        self.generate_ngram_distribution(df, n=2)
        self.generate_actionable_summary(df)
