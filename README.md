# Intelligent Chatbot with Reinforcement Learning & FAISS

This document contains the README content for my AI-powered chatbot application.

---

## 🧠 Project Overview

This project is an AI-powered chatbot application built with Streamlit, FAISS, and Reinforcement Learning (RL). It combines intent classification, semantic search, and learning from user feedback to deliver intelligent and adaptive responses.

---

## 🚀 Key Features

* Semantic Retrieval using FAISS for fast similarity search
* Intent Classification with a trained ML model
* Reinforcement Learning Agent that improves responses over time
* Interactive Streamlit UI
* Knowledge-base driven responses using stored passages
* Low-latency inference pipeline

---

## 🏗️ Project Structure

* `streamlit_app.py`              - Main Streamlit application
* `rl_agent.py`                   - Reinforcement Learning logic
* `erikodxit_faiss.index`         - FAISS vector index
* `erikodxit_passages.pkl`        - Text passages for retrieval
* `erikodxit_intent_clf.joblib`   - Trained intent classifier
* `rl_qtable.npy`                 - RL Q-table memory
* `rl_meta.json`                  - RL metadata
* `requirements.txt`              - Python dependencies
* `README.md`                     - Project documentation
* `.gitignore`                    - Ignored files (e.g., venv)

---

## ⚙️ Technologies Used

* Python 3.9+
* Streamlit
* FAISS
* Scikit-learn
* NumPy
* Joblib
* Pickle
* Reinforcement Learning (Q-learning)

---

## 🧪 How It Works (High-Level)

1. User Input is received via Streamlit UI
2. Intent Classifier determines user intent
3. FAISS Retriever fetches the most relevant text passages
4. RL Agent selects the best response strategy
5. User Feedback updates the RL Q-table for continuous learning

---

## ▶️ How to Run the App Locally

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2️⃣ Create & Activate Virtual Environment

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Application

```bash
streamlit run streamlit_app.py
```

The app will open automatically in your browser.

---

## 📦 Important Notes

* The `venv/` folder is not included in GitHub (best practice)
* All ML artifacts (`.pkl`, `.joblib`, `.index`, `.npy`) must be present
* Large files should remain under GitHub’s 100MB limit

---

## 🔐 Security & Best Practices

* Do not hardcode API keys
* Use environment variables if needed
* Keep training artifacts versioned
* Regularly update `requirements.txt`

---

## 📈 Future Improvements

* Add conversation history memory
* Online model retraining
* Feedback-based reward shaping
* Dockerization
* Multi-language support

---

## 👨‍💻 Author

Okeke Samson Michael
Data Scientist | Machine Learning Engineer | AI Practitioner
📍 Nigeria

---
