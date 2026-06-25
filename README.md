# IMDB Movie Review Sentiment Analysis — NLP + LinearSVC

A natural language processing project that classifies **IMDB movie reviews**
as Positive or Negative using TF-IDF vectorization and a Linear Support Vector Classifier.

---

## Dataset

- **File:** `IMDB Dataset.csv`
- **Size:** 50,000 reviews
- **Columns:** `review` (text), `sentiment` (positive/negative)

### Class Balance
positive: 25,000  (50%)

negative: 25,000  (50%)
Perfectly balanced — no class imbalance concerns.

---

## Data Cleaning

- Checked for nulls → none found
- Removed any whitespace-only reviews with `.str.isspace()`
- Final dataset: **50,000 rows**

---

## Exploratory Text Analysis — Top Words by Sentiment

Used `CountVectorizer` with English stop words removed to find most frequent words:

### Top Words in Negative Reviews

| Word | Count |
|------|-------|
| br (HTML tag) | 103,997 |
| movie | 50,117 |
| film | 37,595 |
| like | 22,458 |
| bad | 14,726 |
| plot | 8,214 |
| acting | 8,087 |

### Top Words in Positive Reviews

| Word | Count |
|------|-------|
| br (HTML tag) | 97,954 |
| film | 42,110 |
| movie | 37,854 |
| great | 12,964 |
| love | 8,692 |
| best | 8,510 |
| life | 8,137 |

>  Key difference: **"bad", "plot", "acting"** appear distinctly in negative reviews,
> while **"great", "love", "best", "life"** signal positive sentiment.
> `<br />` HTML tags appear in both — a sign of raw uncleaned HTML in the data.

---

## Preprocessing & Pipeline

- Features: raw `review` text
- Target: `sentiment` (`positive` / `negative`)
- Split: **80% training / 20% test** (`test_size=0.2, random_state=101`)

### Pipeline

```python
Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('svc',   LinearSVC())
])
```

- **TF-IDF** converts raw text to weighted numeric feature vectors
  (penalizes common words, rewards rare distinguishing words)
- **LinearSVC** — fast linear classifier ideal for high-dimensional text data

---

## Results

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| negative | 0.91 | 0.90 | 0.90 | 4,959 |
| positive | 0.90 | 0.91 | 0.91 | 5,041 |
| **Accuracy** | | | **0.90** | 10,000 |

> ✅ **90% accuracy** on 10,000 unseen reviews with a clean, minimal pipeline —
> no manual feature engineering required.

---

## Libraries Used

- `numpy`, `pandas` — data handling
- `scikit-learn`:
  - `CountVectorizer` — word frequency analysis
  - `TfidfVectorizer` — text feature extraction
  - `LinearSVC` — classification
  - `Pipeline` — end-to-end model chaining
  - `train_test_split`
  - `classification_report`, `confusion_matrix`, `ConfusionMatrixDisplay`

---

## Key Takeaways

| Metric | Value |
|--------|-------|
| Dataset size | 50,000 reviews |
| Train/Test split | 80% / 20% |
| Vectorizer | TF-IDF |
| Classifier | LinearSVC |
| Final Accuracy | **90%** |

> **Lesson 1:** TF-IDF + LinearSVC is a strong, fast baseline for binary
> text classification — often competitive with much more complex deep learning models.

> **Lesson 2:** Raw HTML artifacts (`<br />`) appear frequently in the data.
> Cleaning them out before vectorization could further improve accuracy.

> **Lesson 3:** A Pipeline ensures TF-IDF is only fit on training data,
> preventing data leakage when transforming the test set.
