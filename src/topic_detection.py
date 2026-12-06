import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

input_file = BASE_DIR / "dataset" / "sentiment_results.csv"
output_file = BASE_DIR / "dataset" / "topic_results.csv"

df = pd.read_csv(input_file)

# Har topic ke keywords (poore shabd match honge, "late" ab "relatively" mein match nahi hoga)
TOPICS = {
    "Delivery": ["delivery", "delivered", "shipping", "shipped", "late", "delay", "delayed",
                 "arrived", "arrive", "package", "packaging", "box"],
    "Battery": ["battery", "charging", "charge", "charger", "charged", "backup", "power"],
    "Customer Support": ["support", "service", "refund", "replacement", "replace", "returned",
                         "return", "warranty", "customer service", "response"],
    "Performance": ["slow", "fast", "performance", "hanging", "speed", "lag", "laggy",
                    "freezes", "crash", "crashes", "responsive", "smooth"],
    "Price": ["price", "expensive", "cost", "cheap", "value", "overpriced", "worth",
              "deal", "bargain", "money", "affordable"],
    "Product Quality": ["quality", "damaged", "broken", "defective", "material", "stopped working",
                        "screen", "display", "sound", "build", "durable", "sturdy"],
    "Ease of Use": ["easy", "simple", "setup", "set up", "use", "user friendly", "intuitive",
                    "app", "interface", "alexa", "kids", "reading", "read"],
}

# Regex pehle se bana lo (fast chalega)
PATTERNS = {
    topic: re.compile(r"\b(" + "|".join(re.escape(k) for k in kws) + r")\b")
    for topic, kws in TOPICS.items()
}


def detect_topic(review):
    review = str(review).lower()

    # Jis topic ke sabse zyada keywords mile, wahi topic
    best_topic = "Other"
    best_count = 0

    for topic, pattern in PATTERNS.items():
        count = len(pattern.findall(review))
        if count > best_count:
            best_topic = topic
            best_count = count

    return best_topic


df["topic"] = df["review"].apply(detect_topic)

df.to_csv(output_file, index=False)

print("========== TOPIC DETECTION ==========")
print("\nTopic Distribution:")
print(df["topic"].value_counts())

print("\nReview Topic Preview:")
print(df[["review", "topic", "sentiment"]].head(10))

print("\nTopic Detection Completed!")
print("Saved at:", output_file)