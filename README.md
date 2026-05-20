# TextIQ - Text Classification using TF-IDF with Multiple Models

**NLP Lab 7 | AI-23 Batch**

TextIQ classifies text into five categories - Business, Sports, Technology, Politics, and Health - using TF-IDF feature extraction with three machine learning models trained and compared side by side.

## Run

### Option 1: Using Docker (Recommended)

```bash
docker-compose up --build
```

Then open your browser and navigate to: **http://localhost:8501**

### Option 2: Local Python Environment

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open your browser and navigate to: **http://localhost:8501**

## What it covers

| Lab Objective | Implementation |
|---|---|
| TF-IDF feature extraction | sklearn TfidfVectorizer with bigrams, sublinear TF, stop word removal |
| Naive Bayes | MultinomialNB with Laplace smoothing |
| Support Vector Machine | LinearSVC with calibrated probability output |
| Logistic Regression | LogisticRegression with L-BFGS solver |
| Compare models | Side-by-side accuracy, precision, recall, F1 |
| Standard metrics | Confusion matrix, per-class F1, classification report |

## Features

**Model Comparison** - Accuracy, Precision, Recall, F1 for all three models. Bar chart for visual comparison. Best model highlighted.

**Classify Text** - Enter any text to get predictions from all three models at once with confidence scores and probability charts. TF-IDF word weights explain which words drove the classification.

**Confusion Matrix** - Heatmap for each model. Per-category F1 comparison.

**Feature Weights** - Top TF-IDF words per category from the Naive Bayes model showing what vocabulary each class relies on.

## Project structure

```
TextIQ/
    app.py           Streamlit interface
    pipeline.py      TF-IDF + 3 classifiers + evaluation
    dataset.py       150 labelled articles (5 categories x 30 each)
    requirements.txt
    README.md
```

## Tech stack

Python, scikit-learn, Streamlit, Plotly, Pandas