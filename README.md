# Helpdesk Ticket Router

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-5C6BC0)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?logo=scikit-learn&logoColor=white)

A confidence-aware NLP prototype that routes support tickets to Billing, Account Access or Technical Issue queues while sending uncertain requests to human review.

## What this project demonstrates

- Text preprocessing through TF-IDF word and bigram features
- Multiclass logistic regression training
- Class-balanced learning
- Prediction confidence extraction
- Human-review fallback for low-confidence cases
- A compact, reusable routing function

## Routing pipeline

```text
Ticket text
    |
    v
TF-IDF vectorization
    |
    v
Class-balanced logistic regression
    |
    v
Maximum predicted probability
    |
    +-- Above threshold --> route to queue
    `-- Below threshold --> needs_human_review
```

## Supported demo queues

- `billing`
- `account_access`
- `technical_issue`
- `needs_human_review`

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Project structure

```text
helpdesk-ticket-router/
|-- main.py
|-- requirements.txt
`-- README.md
```

## Data and limitations

Training examples are embedded in `main.py` and are intentionally small. The project demonstrates the routing workflow but does not establish real-world ticket accuracy. Before production use, train on privacy-safe reviewed tickets and measure per-queue precision and recall.
