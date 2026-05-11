# 🧠 Sentiment Analyser

A Python-based sentiment analysis tool that classifies text as **Positive**, **Negative**, or **Neutral** using the AFINN lexicon. Includes a command-line interface, a Streamlit web app, and a full test suite.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)
![Tests](https://img.shields.io/badge/Tests-pytest-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📸 Features

- **Single text analysis** — score, label, confidence, keyword extraction, highlighted output
- **Batch analysis** — process multiple texts at once, export results as CSV
- **Interactive web UI** — built with Streamlit and Plotly charts
- **CLI mode** — run analysis straight from the terminal
- **Unit tested** — 15+ tests with pytest

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analyser.git
cd sentiment-analyser
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the web app
```bash
streamlit run app.py
```

### 4. Or use the CLI
```bash
python sentiment_analyser.py
```

---

## 🧪 Running Tests

```bash
python -m pytest tests.py -v
```

---

## 📖 How It Works

This project uses **lexicon-based sentiment analysis** with the [AFINN word list](https://github.com/fnielsen/afinn) — a curated dictionary of ~3,300 English words, each rated from **-5** (very negative) to **+5** (very positive).

### Algorithm

1. **Tokenise** — convert text to lowercase words
2. **Match** — look up each word in the AFINN dictionary
3. **Score** — sum all matched word scores
4. **Normalise** — divide by the theoretical maximum score to get a value between -1.0 and +1.0
5. **Classify** — label as Positive (> 0.05), Negative (< -0.05), or Neutral

```python
from sentiment_analyser import analyse

result = analyse("This product is absolutely brilliant!")
print(result)
# {
#   'score': 0.6667,
#   'label': 'Positive',
#   'confidence': 87,
#   'positive_words': ['brilliant'],
#   'negative_words': [],
#   ...
# }
```

---

## 📊 Example Output

| Text | Label | Score |
|------|-------|-------|
| "I love this amazing product!" | Positive | +0.67 |
| "Terrible experience, awful service." | Negative | -0.71 |
| "The cat sat on the mat." | Neutral | 0.00 |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Streamlit | Web UI framework |
| Plotly | Interactive charts |
| pandas | Batch data handling |
| pytest | Unit testing |
| AFINN | Sentiment lexicon |

---

## 📁 Project Structure

```
sentiment-analyser/
├── sentiment_analyser.py   # Core analysis logic
├── app.py                  # Streamlit web application
├── tests.py                # Unit tests (pytest)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 🔮 Future Improvements

- [ ] Add support for VADER sentiment (better for social media)
- [ ] Integrate TextBlob for comparison
- [ ] Handle negations (e.g. "not good" → negative)
- [ ] Add language detection and multi-language support
- [ ] Train a simple ML classifier (Naive Bayes / Logistic Regression) and compare accuracy

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙋 About

Built as a portfolio project to demonstrate Python, NLP fundamentals, web app development, and software testing skills.
