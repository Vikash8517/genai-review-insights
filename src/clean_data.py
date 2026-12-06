import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load original dataset
input_file = BASE_DIR / "dataset" / "customer_reviews.csv"

df = pd.read_csv(input_file)

original_count = len(df)
print("Original dataset:", original_count)

# 1. Remove duplicate records
df = df.drop_duplicates(subset=["review_id"])

# 2. Clean text columns
text_columns = ["product", "review"]

for col in text_columns:
    df[col] = df[col].fillna("").astype(str).str.strip()

# 3. Convert ratings into numeric values
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

# 4. Remove invalid ratings
df.loc[~df["rating"].between(1, 5), "rating"] = pd.NA

# 5. Remove records with missing essential information
df = df.dropna(subset=["rating"])

df = df[
    (df["review"] != "") &
    (df["product"] != "")
]

# 6. Convert dates into proper date format
df["date"] = pd.to_datetime(df["date"], errors="coerce")

df = df.dropna(subset=["date"])

# 7. Remove extra spaces from review text
df["review"] = df["review"].str.replace(
    r"\s+", " ", regex=True
)

# 8. Save cleaned dataset
output_file = BASE_DIR / "dataset" / "cleaned_reviews.csv"

df.to_csv(output_file, index=False)

# Final report
print("\n========== CLEANING REPORT ==========")

print("Original records:", original_count)
print("Cleaned records:", len(df))
print("Removed records:", original_count - len(df))
print("Missing values:\n", df.isnull().sum())
print("Duplicate records:", df.duplicated().sum())

print("\nCleaned dataset preview:")
print(df.head())

print("\nCleaned dataset saved successfully!")
print(output_file)