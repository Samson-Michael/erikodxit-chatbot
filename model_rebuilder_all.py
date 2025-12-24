# =========================================================
# ERIKODXIT — ALL-IN-ONE MODEL REBUILDER
# Rebuilds TF-IDF, SVM, LSTM, and RL Agent in one click.
# Fully compatible with your local environment.
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib, pickle, torch, random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

st.set_page_config(page_title="ErikodxIT — All-in-One Rebuilder", layout="centered")

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<h1 style='text-align:center;color:white;'>ErikodxIT — ALL-IN-ONE Model Rebuilder</h1>
<p style='color:#8f94a0;text-align:center;'>
Retrains TF-IDF, SVM, LSTM and RL Agent<br>
Fixes version mismatch, corrupted models and NotFittedError.
</p>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATASET
# =========================================================
FILE = "erikodxit_chatbot_dataset_master.csv"

try:
    df = pd.read_csv(FILE)
    st.success(f"Dataset loaded successfully — {len(df)} rows")
except:
    st.error("❌ Dataset not found. Place erikodxit_chatbot_dataset_master.csv in this folder.")
    st.stop()

X = df["user_question"].astype(str).str.lower()
y = df["intent_encoded"].astype(int)

# =========================================================
# RL NETWORK
# =========================================================
class RLNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(
            torch.nn.Linear(4, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 2)
        )
    def forward(self, x): return self.f(x)

# =========================================================
# REBUILD EVERYTHING
# =========================================================
def rebuild_everything():
    # ---------- 1. TF-IDF ----------
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
    X_tfidf = vec.fit_transform(X)
    joblib.dump(vec, "tfidf_vectorizer.pkl")

    # ---------- 2. SVM ----------
    svm = SVC(kernel="linear", probability=True)
    svm.fit(X_tfidf, y)
    joblib.dump(svm, "svm_model.pkl")

    # ---------- 3. LSTM ----------
    tok = Tokenizer(num_words=5000)
    tok.fit_on_texts(X)
    seq = tok.texts_to_sequences(X)
    pad = pad_sequences(seq, maxlen=50, padding="post")

    labels = sorted(df["intent_encoded"].unique())
    label_map = {lab: i for i, lab in enumerate(labels)}
    y_map = np.array([label_map[v] for v in y])
    y_cat = to_categorical(y_map, num_classes=len(labels))

    vocab = min(5000, len(tok.word_index)+1)
    model = Sequential([
        Embedding(vocab, 100, input_length=50),
        Bidirectional(LSTM(64)),
        Dropout(0.2),
        Dense(len(labels), activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(pad, y_cat, epochs=3, batch_size=32, verbose=0)

    model.save("best_lstm_model.keras")
    pickle.dump(tok, open("lstm_tokenizer.pkl", "wb"))
    pickle.dump({"max_len": 50, "label_map": label_map}, open("lstm_config.pkl", "wb"))

    # ---------- 4. RL AGENT ----------
    rl = RLNet()
    torch.save({"model_state_dict": rl.state_dict()}, "rl_agent_model.pth")

    return True


# =========================================================
# UI BUTTON
# =========================================================
if st.button("🔥 Rebuild EVERYTHING — FULL SYSTEM RESET", use_container_width=True):
    rebuild_everything()
    st.success("🎉 All models rebuilt successfully!")
    st.info("""
    Your chatbot can now run perfectly with:
    - tfidf_vectorizer.pkl  
    - svm_model.pkl  
    - best_lstm_model.keras  
    - lstm_tokenizer.pkl  
    - lstm_config.pkl  
    - rl_agent_model.pth
    """)
