import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(BASE_DIR / "dataset" / "topic_results.csv")


def rating_to_sentiment(r):
    if r >= 4:
        return "Positive"
    if r <= 2:
        return "Negative"
    return "Neutral"


df["rating_sentiment"] = df["rating"].apply(rating_to_sentiment)

labels = ["Positive", "Neutral", "Negative"]

# Confusion matrix: rows = rating se nikla sentiment, columns = model ka sentiment
cm = pd.crosstab(df["rating_sentiment"], df["sentiment"])
cm = cm.reindex(index=labels, columns=labels, fill_value=0)

print("========== MODEL EVALUATION ==========")
print("\nConfusion Matrix (rows = rating based, columns = AI model):")
print(cm)

total = len(df)
agreement = (df["rating_sentiment"] == df["sentiment"]).mean() * 100
baseline = (df["rating_sentiment"] == "Positive").mean() * 100

print(f"\nOverall agreement: {agreement:.1f}%")
print(f"Baseline (har review ko Positive bol do): {baseline:.1f}%")

# Har class ke liye precision, recall, F1
print("\nPer-class scores:")
f1_scores = []
for label in labels:
    tp = cm.loc[label, label]
    predicted = cm[label].sum()       # model ne itne ko is label mein dala
    actual = cm.loc[label].sum()      # rating ke hisaab se itne is label ke the
    precision = tp / predicted if predicted else 0
    recall = tp / actual if actual else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    f1_scores.append(f1)
    print(f"{label:9s} precision={precision:.2f}  recall={recall:.2f}  f1={f1:.2f}  (reviews: {actual})")

print(f"\nMacro F1: {sum(f1_scores) / len(f1_scores):.2f}")

# Jahan rating aur text ka sentiment alag hai, wo reviews alag file mein save karo
mismatch = df[
    ((df["rating_sentiment"] == "Positive") & (df["sentiment"] == "Negative")) |
    ((df["rating_sentiment"] == "Negative") & (df["sentiment"] == "Positive"))
]

reports_dir = BASE_DIR / "reports"
reports_dir.mkdir(exist_ok=True)
mismatch[["product", "rating", "sentiment", "confidence", "review"]].to_csv(
    reports_dir / "disagreements.csv", index=False
)

print(f"\nRating aur AI sentiment ulta wale reviews: {len(mismatch)}")
print("Saved at:", reports_dir / "disagreements.csv")

print("\nExamples (high rating but model says Negative):")
examples = mismatch[mismatch["sentiment"] == "Negative"].head(3)
for _, row in examples.iterrows():
    print(f"- {row['rating']:.0f} star | {str(row['review'])[:150]}")