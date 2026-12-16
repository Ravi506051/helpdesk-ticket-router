# Helpdesk Ticket Router

A compact ticket-routing example that predicts one of three queues and sends uncertain predictions to human review.

**Stack:** Python ? NLP ? TF-IDF ? scikit-learn

## Features

- Converts text into word and phrase TF-IDF features.
- Trains a class-balanced logistic regression model.
- Applies a confidence threshold before assigning a queue.
- Shows four example predictions, including an abstention case.

## Method

TF-IDF features feed a multinomial logistic regression classifier. If the largest class probability falls below the threshold, the result is `needs_human_review`.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Data

The small training examples are embedded in `main.py` and are only for demonstrating the code path.

## Limitations

This toy corpus is too small to represent real support language or measure business performance. Add reviewed, privacy-safe examples and evaluate by queue before use.

## Repository layout

```text
.
??? main.py
??? requirements.txt
??? LICENSE
??? README.md
```
