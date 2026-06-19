# Product Review Sentiment Intelligence

NLP pipeline over a 20,000-review product corpus: 3-class sentiment classification, complaint topic mining, and aspect-based sentiment — surfaced in a Streamlit dashboard for product teams.

## Data

`src/generate_data.py` builds a seeded synthetic corpus assembled from aspect-level fragments (shipping, quality, price, battery, screen, customer service, fit), then degrades it with word dropout, typos, filler sentences, and 5% label noise so models can't memorise templates. Because the generator knows each review's true aspect sentiments, aspect extraction can be scored against ground truth — something real datasets rarely allow.

## Pipeline & results

1. **Sentiment classification** (positive / neutral / negative): TF-IDF (1–2 grams) into Logistic Regression and LinearSVC.
   - **LinearSVC: macro-F1 0.962**, Logistic Regression: 0.959 (held-out 4k reviews)
2. **Complaint topic mining**: NMF on negative reviews extracts 7 recurring themes (e.g., refund delays, units breaking within a week, dim displays, sizing issues) with each theme's share of total complaints.
3. **Aspect-based sentiment**: sentence-scoped lexicon scoring around aspect keywords — **97.5% accuracy** against ground-truth aspect labels across 8.3k aspect mentions.

The code is structured so a transformer (e.g., DistilBERT fine-tune) can be dropped in as another entry in the `models` dict in `src/train.py`.

## Project structure

```
review-sentiment-nlp/
├── data/                  # reviews.csv (generated)
├── src/
│   ├── generate_data.py   # corpus generator with ground-truth aspects
│   └── train.py           # sentiment + NMF topics + aspect evaluation
├── models/                # sentiment.joblib (best pipeline)
├── reports/               # results.json
├── app.py                 # Streamlit dashboard
└── run.sh
```

## Run it

```bash
pip install -r requirements.txt
./run.sh                 # generate corpus + train + analyze
streamlit run app.py     # trends, complaint topics, live classifier
```
