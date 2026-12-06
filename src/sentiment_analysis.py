import pandas as pd
from pathlib import Path
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parents[1]

# Load cleaned customer reviews
input_file = BASE_DIR / "dataset" / "cleaned_reviews.csv"
df = pd.read_csv(input_file)

print("Loading AI Sentiment Model...")

# 3-class model: positive / neutral / negative
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=-1
)

print("AI Model Loaded Successfully!")

# Analyse customer reviews (500-500 ke chunks mein, taaki progress dikhe)
reviews = df["review"].astype(str).tolist()
total = len(reviews)
CHUNK = 500

sentiments = []
confidence_scores = []

for start in range(0, total, CHUNK):
    chunk = reviews[start:start + CHUNK]

    results = sentiment_model(
        chunk,
        batch_size=16,
        truncation=True,
        max_length=512      # model ki limit, lambe reviews yahin kat jayenge
    )

    for result in results:
        # "positive" -> "Positive", "neutral" -> "Neutral", "negative" -> "Negative"
        sentiments.append(result["label"].capitalize())
        confidence_scores.append(round(result["score"], 4))

    done = min(start + CHUNK, total)
    print(f"Progress: {done}/{total} reviews done")

# Add AI results to dataset
df["sentiment"] = sentiments
df["confidence"] = confidence_scores

# Save analysed dataset
output_file = BASE_DIR / "dataset" / "sentiment_results.csv"

df.to_csv(output_file, index=False)

# Display analysis
print("\n========== SENTIMENT ANALYSIS ==========")

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nAverage Rating:")
print(df["rating"].mean())

print("\nReview Analysis Preview:")
print(df[["review", "sentiment", "confidence"]].head(10))

print("\nAI Sentiment Analysis Completed!")
print("Saved at:", output_file)