"""Generate a synthetic product-review corpus (seeded, ~20k reviews).

Reviews are assembled from aspect-level sentiment fragments (shipping,
quality, price, battery, screen, customer service, fit) so that both the
document label and the underlying aspect sentiments are known — letting us
evaluate aspect-based sentiment against ground truth.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(7)
N = 20_000
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PRODUCTS = ["wireless earbuds", "phone case", "smart watch", "yoga pants",
            "coffee maker", "laptop stand", "desk lamp", "running shoes"]

ASPECTS = {
    "shipping": {
        "pos": ["arrived two days early", "shipping was incredibly fast",
                "well packaged and on time", "delivery was quick and painless"],
        "neg": ["took three weeks to arrive", "box arrived crushed",
                "shipping was painfully slow", "package was left in the rain"],
    },
    "quality": {
        "pos": ["the build quality feels premium", "very sturdy and well made",
                "materials feel durable and solid", "craftsmanship is excellent"],
        "neg": ["feels cheap and flimsy", "broke after a week of light use",
                "the seams started falling apart", "quality control is nonexistent"],
    },
    "price": {
        "pos": ["great value for the money", "worth every penny",
                "cheaper than competitors and just as good", "a real bargain"],
        "neg": ["overpriced for what you get", "not worth the price tag",
                "you can find better for half the cost", "a waste of money"],
    },
    "battery": {
        "pos": ["battery easily lasts all day", "charges quickly and holds well",
                "battery life exceeded my expectations"],
        "neg": ["battery dies within two hours", "drains even when idle",
                "battery life is a joke"],
    },
    "screen": {
        "pos": ["the display is bright and crisp", "colors look fantastic",
                "screen is sharp even in sunlight"],
        "neg": ["screen scratched on day one", "display is dim and washed out",
                "dead pixels right out of the box"],
    },
    "customer_service": {
        "pos": ["support resolved my issue within hours",
                "customer service was friendly and helpful",
                "they replaced it with no questions asked"],
        "neg": ["support never replied to my emails",
                "customer service was rude and unhelpful",
                "still waiting on a refund after a month"],
    },
    "fit": {
        "pos": ["fits perfectly and feels comfortable", "true to size",
                "comfortable even after hours of use"],
        "neg": ["runs two sizes small", "uncomfortable after ten minutes",
                "the fit is awkward and tight"],
    },
}

OPENERS_POS = ["Absolutely love this.", "Really happy with this purchase.",
               "Exceeded my expectations.", "Solid product overall."]
OPENERS_NEG = ["Very disappointed.", "I regret buying this.",
               "Save your money.", "Not what I expected at all."]
OPENERS_MIX = ["Mixed feelings about this one.", "Some good, some bad.",
               "Decent but not perfect."]

FILLER = ["I bought this for my daughter.", "Second one I have owned.",
          "Ordered during the holiday sale.", "Using it daily for a month now.",
          "My husband recommended this brand.", "Replaced my old one with this.",
          "I read a lot of reviews before buying.", "Came in plain packaging."]


def add_noise(text):
    """Word dropout + character typos so the classifier can't just memorise
    the templates."""
    words = text.split()
    kept = [w for w in words if RNG.random() > 0.12]
    out = []
    for w in kept:
        if len(w) > 3 and RNG.random() < 0.06:
            i = RNG.integers(1, len(w) - 1)
            w = w[:i] + w[i + 1:]  # drop a char
        out.append(w)
    return " ".join(out)


def make_review():
    n_aspects = RNG.integers(2, 5)
    aspects = RNG.choice(list(ASPECTS), n_aspects, replace=False)
    overall = RNG.choice(["pos", "neg", "mixed"], p=[0.5, 0.3, 0.2])
    parts, aspect_sents = [], {}
    p_pos = {"pos": 0.9, "neg": 0.12, "mixed": 0.5}[overall]
    for a in aspects:
        s = "pos" if RNG.random() < p_pos else "neg"
        aspect_sents[a] = s
        parts.append(str(RNG.choice(ASPECTS[a][s])))
    pos_share = sum(1 for s in aspect_sents.values() if s == "pos") / n_aspects
    rating = int(np.clip(round(1 + 4 * pos_share + RNG.normal(0, 0.4)), 1, 5))
    opener = RNG.choice(OPENERS_POS if rating >= 4 else
                        OPENERS_NEG if rating <= 2 else OPENERS_MIX)
    if RNG.random() < 0.6:
        parts.insert(int(RNG.integers(0, len(parts) + 1)),
                     str(RNG.choice(FILLER)).rstrip("."))
    text = add_noise(f"{opener} " + " ".join(p.capitalize() + "." for p in parts))
    if RNG.random() < 0.05:  # label noise: ratings don't always match the text
        rating = int(RNG.integers(1, 6))
    return {
        "product": str(RNG.choice(PRODUCTS)),
        "rating": rating,
        "text": text,
        "label": "positive" if rating >= 4 else "negative" if rating <= 2 else "neutral",
        "aspect_sentiments": json.dumps(aspect_sents),
        "date": pd.Timestamp("2025-01-01")
                + pd.Timedelta(days=int(RNG.integers(0, 365))),
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame([make_review() for _ in range(N)])
    df.to_csv(DATA_DIR / "reviews.csv", index=False)
    print(f"Wrote {len(df):,} reviews. Label balance:\n"
          f"{df.label.value_counts(normalize=True).round(3)}")


if __name__ == "__main__":
    main()
