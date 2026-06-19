"""Sentiment classification, topic modeling, and aspect-based sentiment.

1. Sentiment: TF-IDF + LogisticRegression vs LinearSVC (3-class).
2. Topics: NMF on negative reviews -> recurring complaint themes.
3. Aspect sentiment: lexicon windows around aspect keywords, evaluated
   against the generator's ground-truth aspect labels.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]

ASPECT_KEYWORDS = {
    "shipping": ["shipping", "arrived", "delivery", "package", "packaged"],
    "quality": ["quality", "sturdy", "flimsy", "broke", "durable", "made",
                "craftsmanship", "seams"],
    "price": ["price", "money", "value", "overpriced", "bargain", "cost",
              "penny"],
    "battery": ["battery", "charges", "drains"],
    "screen": ["screen", "display", "pixels", "colors"],
    "customer_service": ["support", "service", "refund", "replaced"],
    "fit": ["fits", "fit", "size", "comfortable", "uncomfortable", "tight"],
}
POS_WORDS = {"early", "fast", "quick", "premium", "sturdy", "durable", "solid",
             "excellent", "great", "worth", "bargain", "cheaper", "lasts",
             "quickly", "exceeded", "bright", "crisp", "fantastic", "sharp",
             "resolved", "friendly", "helpful", "perfectly", "true",
             "comfortable", "well", "good", "painless"}
NEG_WORDS = {"slow", "crushed", "weeks", "rain", "cheap", "flimsy", "broke",
             "falling", "nonexistent", "overpriced", "waste", "dies", "drains",
             "joke", "scratched", "dim", "washed", "dead", "never", "rude",
             "unhelpful", "waiting", "small", "uncomfortable", "awkward",
             "tight", "regret", "disappointed"}


def train_sentiment(df):
    X_tr, X_te, y_tr, y_te = train_test_split(
        df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "linear_svc": LinearSVC(),
    }
    results, best_name, best_f1 = {}, None, -1
    for name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                      sublinear_tf=True)),
            ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        f1 = f1_score(y_te, pred, average="macro")
        results[name] = {"macro_f1": round(f1, 4)}
        print(f"{name}: macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_name, best_pipe, best_pred = f1, name, pipe, pred
    print(classification_report(y_te, best_pred))
    joblib.dump(best_pipe, ROOT / "models" / "sentiment.joblib")
    results["best_model"] = best_name
    return results


def topic_model(df, n_topics=7):
    neg = df[df.label == "negative"].text
    vec = TfidfVectorizer(max_features=4000, stop_words="english", min_df=5)
    X = vec.fit_transform(neg)
    nmf = NMF(n_components=n_topics, random_state=42, init="nndsvda")
    W = nmf.fit_transform(X)
    vocab = np.array(vec.get_feature_names_out())
    topics = {}
    for k, comp in enumerate(nmf.components_):
        words = vocab[comp.argsort()[::-1][:8]].tolist()
        topics[f"topic_{k}"] = {"top_words": words,
                                "share": round(float((W.argmax(1) == k).mean()), 3)}
        print(f"Complaint topic {k} ({topics[f'topic_{k}']['share']:.0%}): "
              f"{', '.join(words)}")
    return topics


def aspect_sentiment(text):
    """Lexicon sentiment for each aspect mentioned, using per-sentence scope."""
    found = {}
    for sent in text.lower().replace("!", ".").split("."):
        words = set(sent.split())
        score = len(words & POS_WORDS) - len(words & NEG_WORDS)
        for aspect, kws in ASPECT_KEYWORDS.items():
            if words & set(kws) and score != 0:
                found[aspect] = "pos" if score > 0 else "neg"
    return found


def eval_aspects(df):
    sample = df.sample(4000, random_state=42)
    correct = total = 0
    per_aspect = {a: {"correct": 0, "total": 0} for a in ASPECT_KEYWORDS}
    for _, row in sample.iterrows():
        truth = json.loads(row.aspect_sentiments)
        pred = aspect_sentiment(row.text)
        for a, s in pred.items():
            if a in truth:
                total += 1
                per_aspect[a]["total"] += 1
                if truth[a] == s:
                    correct += 1
                    per_aspect[a]["correct"] += 1
    acc = correct / total
    print(f"Aspect-sentiment accuracy on detected aspects: {acc:.3f} "
          f"({total} aspect mentions)")
    return {"overall_accuracy": round(acc, 4),
            "per_aspect": {a: round(v["correct"] / v["total"], 3)
                           for a, v in per_aspect.items() if v["total"]}}


def main():
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "reviews.csv")
    out = {
        "sentiment": train_sentiment(df),
        "complaint_topics": topic_model(df),
        "aspect_eval": eval_aspects(df),
    }
    with open(ROOT / "reports" / "results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved reports/results.json")


if __name__ == "__main__":
    main()
