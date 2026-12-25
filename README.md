# AI-Based Email Phishing Detection - Streamlit Web Application

This repository contains the complete, standalone Streamlit web application for real-time AI-based email phishing detection. It seamlessly loads and serves pre-trained classical machine learning (e.g., Support Vector Machine, Logistic Regression, Random Forest) or deep learning (LSTM, Bi-LSTM, GRU) models previously exported from the training and benchmarking framework.

---

## 📁 Project Structure

```
final project/
├── app.py                     # Main Streamlit web application
├── requirements.txt           # Python dependencies
├── run_app.bat                # One-click Windows launcher using .venv
├── README.md                  # Documentation and run instructions
├── .streamlit/
│   └── config.toml            # Streamlit server configuration
├── nltk_data/                 # Local NLTK corpora (stopwords, wordnet, omw-1.4)
└── support_vector_machine/    # Exported best model artifacts folder
    ├── metadata.json          # Model metadata, types, parameters & label mappings
    ├── model.joblib           # Pre-trained Support Vector Machine classifier
    ├── tfidf_vectorizer.joblib# Pre-fitted TF-IDF feature extractor
    └── model_comparison.csv   # Benchmark results comparing 10 ML/DL architectures
```

---

## 🚀 Key Features

1. **Automated Artifact Loading**: Automatically loads the winning model and preprocessing pipeline without retraining or repeating model selection.
2. **Exact Preprocessing Parity**: Implements the identical `clean_email_text()` pipeline from the training notebook (HTML/URL/email/digit/punctuation removal, tokenization, stopword filtering, and WordNet lemmatization).
3. **Multi-Architecture Support**: Dynamically handles:
   - **Classical ML**: TF-IDF vectorizer + Scikit-Learn / XGBoost / LightGBM model.
   - **Deep Learning**: Keras Tokenizer + Sequence Padding + Keras Neural Network (.keras).
4. **Interactive UI**:
   - Single-click buttons to load authentic phishing and legitimate test samples.
   - Clear visual status banners (`🚨 Phishing Detected` vs. `✅ Legitimate Email`).
   - Model-estimated confidence scores with progress gauges and disclaimers.
   - Preprocessing inspection drawer to verify cleaned tokenized text.
5. **Robust Error Handling**:
   - Validates empty submissions.
   - Catches submissions that become empty after cleaning (e.g. only URLs, numbers, or symbols).
   - Validates presence of `metadata.json`, model binaries, and vectorizers.
6. **Security Disclaimer**: Explicitly explains that a "Legitimate" prediction is purely based on textual features and does not guarantee that embedded URLs or attachments are safe.

---

## 🌐 Running in Google Colab (with Cloudflare Quick Tunnel)

Copy and run the cells below directly in your Google Colab notebook.

### **Cell 1: Launch Application & Public Tunnel**
```python
# ==============================================================================
# Cell 1: Install Streamlit, Write app.py, Start Server & Cloudflare Tunnel
# ==============================================================================
import os
import re
import time
import urllib.request
import subprocess

print("📦 Step 1: Installing Streamlit (preserving existing ML/DL library versions)...")
# Note: No --upgrade flag is used to preserve the notebook's installed scikit-learn, numpy, and keras versions.
!pip install -q streamlit

print("📝 Step 2: Writing app.py...")
# app.py is written directly to the Colab runtime environment
```
*(See full Colab cell code in the main response or run directly from `app.py`)*

### **Cell 2: Stop Server & Tunnel**
```python
# ==============================================================================
# Cell 2: Stop Streamlit Server and Cloudflare Tunnel
# ==============================================================================
!pkill -f "streamlit"
!pkill -f "cloudflared"
print("🛑 Streamlit server and Cloudflare tunnel have been stopped successfully.")
```

---

## 💻 Running Locally (Windows)

### Option 1: One-Click Launcher
Double-click `run_app.bat` (or run `.\run_app.bat` from PowerShell / Command Prompt) inside `c:\Users\hp\Downloads\final project`.

### Option 2: Manual Virtual Environment Execution
```powershell
cd "c:\Users\hp\Downloads\final project"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If setting up on a fresh machine:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Then navigate to `http://localhost:8501` in your browser.
