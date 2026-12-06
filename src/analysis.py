import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Data load
df = pd.read_csv(BASE_DIR / "dataset" / "topic_results.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

# Charts ke liye folder
charts_dir = BASE_DIR / "reports" / "charts"
charts_dir.mkdir(parents=True, exist_ok=True)


def save_chart(name):
    plt.tight_layout()
    plt.savefig(charts_dir / name, dpi=150)
    plt.close()


# 1. Overall sentiment distribution
sent_counts = df["sentiment"].value_counts()
colors = {"Positive": "green", "Negative": "red", "Neutral": "gray"}
sent_counts.plot(kind="bar", color=[colors[s] for s in sent_counts.index])
plt.title("Overall Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
save_chart("1_sentiment_distribution.png")

# 2. Product-wise sentiment
product_sent = pd.crosstab(df["product"], df["sentiment"])
product_sent.plot(kind="barh", stacked=True)
plt.title("Sentiment by Product")
plt.xlabel("Number of Reviews")
save_chart("2_product_sentiment.png")

# 3. Topic-wise sentiment
topic_sent = pd.crosstab(df["topic"], df["sentiment"])
topic_sent.plot(kind="barh", stacked=True)
plt.title("Sentiment by Topic")
plt.xlabel("Number of Reviews")
save_chart("3_topic_sentiment.png")

# 4. Monthly average rating trend
monthly = df.groupby("month")["rating"].mean()
monthly.plot(marker="o")
plt.title("Average Rating Trend (Monthly)")
plt.ylabel("Average Rating")
plt.xticks(rotation=45)
save_chart("4_monthly_trend.png")

# 5. Rating distribution (1-5 star)
df["rating"].round().astype(int).value_counts().sort_index().plot(kind="bar")
plt.title("Rating Distribution")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
save_chart("5_rating_distribution.png")

# ---------- Business Insights ----------
print("\n========== KEY INSIGHTS ==========")

print("Sentiment Distribution (%):")
print((df["sentiment"].value_counts(normalize=True) * 100).round(1))

# Negative % per topic
topic_pct = pd.crosstab(df["topic"], df["sentiment"], normalize="index") * 100
if "Negative" in topic_pct.columns:
    worst = topic_pct["Negative"].idxmax()
    print(f"\nSabse zyada negative topic: {worst} ({topic_pct['Negative'].max():.1f}%)")

# Best / worst product by rating
prod_rating = df.groupby("product")["rating"].mean()
print(f"Best product: {prod_rating.idxmax()} ({prod_rating.max():.2f})")
print(f"Worst product: {prod_rating.idxmin()} ({prod_rating.min():.2f})")


# Model vs rating agreement (rating 4-5 = Positive, 1-2 = Negative, 3 = Neutral)
def rating_to_sentiment(r):
    if r >= 4:
        return "Positive"
    if r <= 2:
        return "Negative"
    return "Neutral"


df["rating_sentiment"] = df["rating"].apply(rating_to_sentiment)
agreement = (df["rating_sentiment"] == df["sentiment"]).mean() * 100
print(f"\nModel vs rating agreement: {agreement:.1f}%")

print("\nCharts saved in:", charts_dir)