# 🏦 Hawkish or Dovish? Classifying the Tone of Central Bank Communications

A text mining pipeline that automatically classifies the tone of Federal Reserve
(FOMC) monetary policy statements as **hawkish** (restrictive) or **dovish**
(expansionary) using classical NLP models and validates the results against
real interest rate data.

---

## 📋 Overview

This project was developed as part of the **Machine Learning I** course
(Text Mining Assignment) of the Master in Economics with Data Science
at the **University of Alicante** (2025–2026).

The pipeline has three stages:

1. **Train** a sentiment classifier on the
   [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)
   corpus (Malo et al., 2014) — 3,453 labelled financial sentences
2. **Apply** the best model to 121 official FOMC statements (2006–2024)
   to produce a continuous *dovish score* at sentence level
3. **Validate** the results against Federal Funds Rate data from FRED
   and compare against FinBERT at the same sentence-level granularity

---

## 🔑 Key Results

| Model | Accuracy | F1-macro |
|-------|----------|----------|
| TF-IDF + SVM | **0.849** | **0.793** |
| BoW + SVM | 0.844 | 0.788 |
| BoW + Logistic Regression | 0.842 | 0.770 |
| TF-IDF + LR | 0.826 | 0.745 |

- The **dovish score** yields a statistically significant negative correlation
  with the Federal Funds Rate (r = −0.41, p < 0.001)
- A methodologically fair sentence-level comparison shows that **TF-IDF + SVM
  outperforms FinBERT** for this task (r = −0.41 vs r = +0.17), suggesting
  that domain alignment matters more than architectural complexity

---

## 📁 Repository Structure
📦 central-bank-sentiment/
├── 📓 Text_Mining_Project.ipynb   ← Full pipeline (Sections 1–3)
├── 📄 Report_Text_Mining_Project.pdf ← Scientific paper (5 pages)
└── 📄 README.md

---

## 🗂️ Notebook Structure

| Section | Focus | Key techniques |
|---------|-------|----------------|
| **Section 1** | EDA & Preprocessing | SpaCy, POS-tagging, word clouds |
| **Section 2** | Text Representation & Classification | TF-IDF, BoW, Logistic Regression, SVM |
| **Section 3** | Real-world Application & Validation | FOMC statements, FRED interest rates, FinBERT |

---

## ⚙️ How to Run

The notebook is fully self-contained and runs on **Google Colab**.
All datasets are downloaded automatically — no manual uploads required.

1. Open `Text_Mining_Project.ipynb` in Google Colab
2. Run all cells from top to bottom (**Runtime → Run all**)
3. Estimated runtime: ~20 minutes (FinBERT inference ~11 min on CPU)

---

## 📦 Dependencies
spacy
pandas
matplotlib
seaborn
scikit-learn
wordcloud
FedTools
transformers
torch
scipy
requests
beautifulsoup4

All dependencies are installed automatically in the first cell of the notebook.

---

## 📊 Data Sources

| Dataset | Source | Description |
|---------|--------|-------------|
| Financial PhraseBank | [HuggingFace](https://huggingface.co/datasets/takala/financial_phrasebank) | 3,453 labelled financial sentences (75% agreement split) |
| FOMC Statements | [federalreserve.gov](https://www.federalreserve.gov) | 121 monetary policy statements (2006–2024) |
| Federal Funds Rate | [FRED](https://fred.stlouisfed.org/series/FEDFUNDS) | Monthly effective federal funds rate (2006–2024) |

---

## 📚 Key References

- Malo et al. (2014) — Financial PhraseBank
- Araci (2019) — FinBERT
- Blinder et al. (2008) — Central bank communication and monetary policy
- Hansen, McMahon & Prat (2018) — Transparency and deliberation within the FOMC

---

## 👤 Author

**Jaime Á. Rodríguez Almendros**
Master in Economics with Data Science · University of Alicante
[jara21@alu.ua.es](mailto:jara21@alu.ua.es)
