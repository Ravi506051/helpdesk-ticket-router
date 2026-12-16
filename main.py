"""Train a small ticket router and show confidence-aware predictions."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TRAINING = {
    "billing": ["invoice has the wrong amount", "refund is missing", "charged twice",
                "update billing card", "payment failed at checkout", "subscription renewal charge",
                "need a copy of my receipt", "cancel a duplicate payment"],
    "account_access": ["cannot sign in", "reset my password", "verification code never arrived",
                       "account is locked", "change my email address", "two factor login issue",
                       "invite a new teammate", "permission to access workspace"],
    "technical_issue": ["page shows an error", "dashboard is loading slowly", "export download failed",
                        "integration stopped syncing", "application crashes on startup",
                        "api request returns an error", "report has missing rows", "button is not responding"],
}


def build_model():
    texts, labels = [], []
    for label, examples in TRAINING.items():
        for example in examples:
            texts.append(example)
            labels.append(label)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(texts, labels)
    return model


def route(model, text: str, threshold: float = 0.48) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = model.classes_[index] if confidence >= threshold else "needs_human_review"
    return label, confidence


def main() -> None:
    model = build_model()
    examples = ["I was billed twice for the same plan", "I cannot get the login code",
                "The CSV export keeps failing", "Please help with my situation"]
    print("Demo predictions (the tiny training set is for illustration only):")
    for text in examples:
        label, confidence = route(model, text)
        print(f"{label:20} {confidence:.2f}  {text}")


if __name__ == "__main__":
    main()
