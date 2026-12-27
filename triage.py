"""Train a tiny explainable ticket router and export weights for the browser."""
import json
import re
from pathlib import Path
from engine import Value

TRAIN = {
    "Billing": ["refund payment", "duplicate charge", "charged twice",
                "invoice incorrect", "refund charge", "payment failed"],
    "Access": ["reset password", "account locked", "login failed",
               "otp missing", "password incorrect", "login blocked"],
    "Delivery": ["parcel missing", "delivery delayed", "track order",
                 "package damaged", "parcel delayed", "delivery address"],
}
CHECKS = [
    ("please refund my duplicate payment", "Billing"),
    ("charged for wrong invoice", "Billing"),
    ("cannot login to my account", "Access"),
    ("reset my otp", "Access"),
    ("where is my package", "Delivery"),
    ("track my parcel", "Delivery"),
    ("failed", "Review"),
    ("hello team", "Review"),
    ("payment login", "Review"),
]


def tokens(text):
    return sorted(set(re.findall("[a-z]+", text.lower())))


def train(epochs=32):
    rows = [(tokens(line), label) for label, lines in TRAIN.items() for line in lines]
    vocab = sorted({word for words, _ in rows for word in words})
    result = {}
    for label in TRAIN:
        weights = {word: Value(0.0) for word in vocab}
        for _ in range(epochs):
            for weight in weights.values():
                weight.grad = 0
            # One-vs-rest linear regression with binary word features.
            loss = sum((sum(weights[w] for w in words) - int(y == label)) ** 2
                       for words, y in rows) / len(rows)
            loss.backward()
            for weight in weights.values():
                weight.data -= 1.2 * weight.grad
        result[label] = {w: round(v.data, 6) for w, v in weights.items()}
    return result


def route(model, text, margin=0.18):
    hits = [w for w in tokens(text) if w in next(iter(model.values()))]
    scores = {k: sum(row[w] for w in hits) for k, row in model.items()}
    first, second, *_ = sorted(scores, key=scores.get, reverse=True)
    gap = scores[first] - scores[second]
    return (first if hits and gap > margin else "Review"), hits, scores


if __name__ == "__main__":
    model = train()
    Path(__file__).with_name("weights.js").write_text(
        "const weights = " + json.dumps(model, indent=2) + ";\n", encoding="utf8")
    for text, expected in CHECKS:
        print(text, "=>", route(model, text)[0], "| expected", expected)
