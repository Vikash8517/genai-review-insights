# Customer Review Insights using AI (Sentiment + Topic Analysis)

An end-to-end NLP project that analyses real Amazon customer reviews using a transformer sentiment model, detects what customers talk about, and presents the results in an interactive Streamlit dashboard.

![Dashboard](reports/screenshots/dashboard.png)

**Live demo:** https://genai-review-insights.streamlit.app

## What it does

- Cleans and prepares 5,000 real Amazon product reviews (Kindle, Fire Tablet, Echo, Fire TV)
- Classifies each review as **Positive / Neutral / Negative** using a pre-trained RoBERTa model
- Detects the main **topic** of each review (Battery, Performance, Price, Product Quality, Customer Support, Delivery, Ease of Use)
- Generates charts and business insights
- Shows everything in an interactive dashboard with filters (product, sentiment, topic, date)

## Key findings

- Average rating: **4.57 / 5**; sentiment split: **90.1% Positive, 5.1% Neutral, 4.8% Negative**
- **Performance** is the topic with the highest share of negative reviews (14.4%)
- Best rated product: **Kindle Paperwhite (4.78)**; lowest: **Fire Tablet (4.45)**
- AI sentiment agrees with star ratings on **89.8%** of reviews. Some reviews have a high star rating but a complaining text, which star ratings alone would miss.

## Model evaluation

Star ratings were used as a rough reference (4-5 = Positive, 3 = Neutral, 1-2 = Negative). Because 93% of reviews are positive, overall agreement (89.8%) is compared with per-class scores:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Positive | 0.97 | 0.94 | 0.96 |
| Neutral | 0.18 | 0.18 | 0.18 |
| Negative | 0.31 | 0.71 | 0.43 |

The model catches 71% of low-rated reviews. Many "false" negatives are mixed reviews with a high star rating but a complaint in the text. Neutral is weak because a 3-star rating does not always mean neutral text.

## Tech stack

Python, Pandas, Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`), PyTorch, Matplotlib, Plotly, Streamlit

## Project structure

```
GenAi Review insights/
├── dataset/        # raw and processed CSV files
├── src/            # pipeline scripts
│   ├── prepare_real_data.py
│   ├── clean_data.py
│   ├── sentiment_analysis.py
│   ├── topic_detection.py
│   ├── analysis.py
│   └── evaluate_model.py
├── dashboard/
│   └── dashboard.py
├── reports/        # charts and screenshots
├── notebooks/
└── sql/
```

## How to run

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements-pipeline.txt

# 3. Put the raw dataset CSV in the dataset/ folder, then run the pipeline
python src/prepare_real_data.py
python src/clean_data.py
python src/sentiment_analysis.py
python src/topic_detection.py
python src/analysis.py
python src/evaluate_model.py

# 4. Launch the dashboard
streamlit run dashboard/dashboard.py
```

## Dataset

Datafiniti "Consumer Reviews of Amazon Products" (Kaggle). A random sample of 5,000 reviews from the 8 most reviewed products is used.

## Limitations

- The data is heavily skewed towards 4-5 star reviews, so negative and neutral classes are small.
- Topic detection is keyword based. A topic model such as BERTopic would handle reviews that mention several topics better.
- Star ratings are used only as a rough reference for sentiment, not as ground truth.

## Future work

- Replace keyword topics with BERTopic / LDA
- Fine-tune the sentiment model on labelled review data
- Add aspect-based sentiment (sentiment per topic inside one review)

## Author

Vikash Jatav
