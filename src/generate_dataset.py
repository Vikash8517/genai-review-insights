
import pandas as pd
import random
from pathlib import Path
from datetime import datetime, timedelta

random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]

products = ["Smartphone", "Laptop", "Headphones", "Smartwatch", "Tablet"]

cities = ["Delhi", "Mumbai", "Indore", "Bhopal", "Pune",
          "Jaipur", "Gwalior", "Lucknow"]

reviews = {
    "Positive": [
        "Excellent product and amazing quality",
        "Very happy with my purchase",
        "Delivery was fast and packaging was excellent",
        "Amazing performance and value for money",
        "Great customer service and support",
        "Product works perfectly",
        "Battery life is excellent",
        "I really love this product"
    ],
    "Negative": [
        "Product stopped working after two days",
        "Very poor quality and disappointing experience",
        "Delivery was extremely late",
        "Battery drains very quickly",
        "Customer support is not responding",
        "Product is overpriced",
        "App keeps crashing frequently",
        "Received damaged packaging"
    ],
    "Neutral": [
        "Product is average for its price",
        "Quality is okay but could be better",
        "Delivery was normal",
        "Product works as expected",
        "Nothing special about this product",
        "Average performance and design",
        "The product meets basic expectations"
    ]
}

sentiments = ["Positive", "Negative", "Neutral"]

ratings = {
    "Positive": [4, 5, 5, 4, 5],
    "Negative": [1, 2, 1, 2, 3],
    "Neutral": [3, 3, 4, 2, 3]
}

data = []

start_date = datetime(2026, 1, 1)

for i in range(1, 1001):

    sentiment = random.choices(
        sentiments,
        weights=[50, 30, 20]
    )[0]

    review = random.choice(reviews[sentiment])

    rating = random.choice(ratings[sentiment])

    product = random.choice(products)

    city = random.choice(cities)

    review_date = start_date + timedelta(
        days=random.randint(0, 300)
    )

    data.append({
        "review_id": i,
        "customer_id": f"CUST{random.randint(1000, 9999)}",
        "date": review_date.strftime("%Y-%m-%d"),
        "product": product,
        "rating": rating,
        "review": review,
        "city": city
    })

df = pd.DataFrame(data)

file_path = BASE_DIR / "dataset" / "customer_reviews.csv"

df.to_csv(file_path, index=False)

print("===================================")
print("CUSTOMER DATASET CREATED SUCCESSFULLY")
print("===================================")

print("Total Reviews:", len(df))
print("Total Products:", df["product"].nunique())
print("Total Cities:", df["city"].nunique())

print("\nDataset Preview:")
print(df.head())

print("\nDataset saved at:", file_path)
