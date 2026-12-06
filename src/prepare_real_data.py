import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"

# ---------- Settings ----------
RAW_FILE = None             # None = sabse badi raw CSV khud dhundo. Ya naam likho: "1429_1_3.csv"
SAMPLE_SIZE = 5000          # kitne reviews lene hain (slow lage to 2000 kar do)
TOP_PRODUCTS = 8            # sirf sabse zyada reviews wale itne products

# Ye project ki apni files hain, raw data nahi
OWN_FILES = {
    "customer_reviews.csv",
    "customer_reviews_synthetic.csv",
    "cleaned_reviews.csv",
    "sentiment_results.csv",
    "topic_results.csv",
}

# ---------- Raw file dhundo ----------
if RAW_FILE:
    input_file = DATASET_DIR / RAW_FILE
else:
    candidates = [f for f in DATASET_DIR.glob("*.csv") if f.name not in OWN_FILES]
    if not candidates:
        raise SystemExit(
            "dataset/ folder mein Kaggle wali raw CSV nahi mili.\n"
            "CSV ko dataset/ folder mein daalo aur dobara chalao."
        )
    input_file = max(candidates, key=lambda f: f.stat().st_size)

print("Raw file:", input_file.name)

output_file = DATASET_DIR / "customer_reviews.csv"

df = pd.read_csv(input_file, low_memory=False)

print("Raw dataset rows:", len(df))

# ---------- Product name ----------
def short_name(text):
    if pd.isna(text):
        return None
    text = str(text).replace("\r", "\n").split("\n")[0]   # extra line hatao
    text = text.split(",")[0].strip()                      # pehle comma tak
    parts = text.split(" - ")
    if len(parts[0]) >= 10:                                # "Amazon Kindle Paperwhite - eBook..." -> pehla hissa
        text = parts[0]
    return text.strip()[:40]

df["product_clean"] = df["name"].apply(short_name)

# Jin rows mein naam khali hai, unka naam asins (product ID) se dhundo
asin_to_name = (
    df.dropna(subset=["product_clean"])
      .groupby("asins")["product_clean"]
      .agg(lambda s: s.value_counts().index[0])
)
df["product_clean"] = df["product_clean"].fillna(df["asins"].map(asin_to_name))

# ---------- Date ----------
date = pd.to_datetime(df["reviews.date"], errors="coerce", utc=True).dt.tz_localize(None)

# ---------- Final dataframe (city is dataset mein nahi hai, isliye nahi rakhi) ----------
out = pd.DataFrame({
    "customer_id": "CUST" + pd.Series(range(len(df))).astype(str).str.zfill(5),
    "date": date.dt.strftime("%Y-%m-%d"),
    "product": df["product_clean"],
    "rating": df["reviews.rating"],
    "review": df["reviews.text"],
})

# Khali rows hatao
out = out.dropna(subset=["date", "rating", "review", "product"])
out = out[out["review"].astype(str).str.strip() != ""]

# Sirf top products rakho
top = out["product"].value_counts().head(TOP_PRODUCTS).index
out = out[out["product"].isin(top)]

# Random sample (har baar same result aaye isliye random_state)
if len(out) > SAMPLE_SIZE:
    out = out.sample(SAMPLE_SIZE, random_state=42)

out = out.sort_values("date").reset_index(drop=True)
out.insert(0, "review_id", range(1, len(out) + 1))

out.to_csv(output_file, index=False)

print("\n========== REAL DATA READY ==========")
print("Final reviews:", len(out))
print("Products:", out["product"].nunique())
print("Date range:", out["date"].min(), "to", out["date"].max())
print("\nProducts:")
print(out["product"].value_counts())
print("\nRating distribution:")
print(out["rating"].value_counts().sort_index())
print("\nSaved at:", output_file)