import streamlit as st, time, random, numpy as np, pandas as pd, joblib, pickle, torch, html
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Erikodx Assist", layout="centered")

# --- HEADER ---
st.markdown("""
<h1 style='color:white;margin-bottom:0;'>Erikodx Assist</h1>
<p style='color:#8f94a0;margin-top:2px;'>Online ●</p>
<style>
.chat{margin-bottom:12px;}
.assist{background:#1e3a8a;color:white;padding:12px 16px;border-radius:12px;max-width:70%;}
.user{background:#047857;color:white;padding:12px 16px;border-radius:12px;max-width:70%;margin-left:auto;}
.label{font-size:12px;opacity:.8;margin-bottom:3px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_all():
    R={}
    df=pd.read_csv("erikodxit_chatbot_dataset_master.csv")
    R["intent_map"]=dict(zip(df.intent_encoded,df.intent))
    R["responses"]={i:g.bot_response.dropna().tolist() for i,g in df.groupby("intent")}
    R["vec"]=joblib.load("tfidf_vectorizer.pkl")
    R["svm"]=joblib.load("svm_model.pkl")

    try:
        R["lstm"]=load_model("best_lstm_model.keras",compile=False)
        R["tok"]=pickle.load(open("lstm_tokenizer.pkl","rb"))
        R["cfg"]=pickle.load(open("lstm_config.pkl","rb"))
    except: R["lstm"]=None

    class RL(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.n=torch.nn.Sequential(
                torch.nn.Linear(4,64),torch.nn.ReLU(),
                torch.nn.Linear(64,32),torch.nn.ReLU(),
                torch.nn.Linear(32,2))
        def forward(s,x): return s.n(x)

    try:
        rl=RL()
        ck=torch.load("rl_agent_model.pth",map_location="cpu")
        rl.load_state_dict(ck["model_state_dict"],strict=False)
        R["rl"]=rl
    except: R["rl"]=None

    return R

R=load_all()

def safe(t): return html.escape(t)

def choose(t):
    if R["rl"] is None: return 0
    s=np.array([len(t.split()),0,0,float(time.localtime().tm_hour)],np.float32)
    with torch.no_grad(): q=R["rl"](torch.FloatTensor(s).unsqueeze(0))
    return int(torch.argmax(q))

def predict(t,m):
    t=t.lower().strip()
    if m==0: return int(R["svm"].predict(R["vec"].transform([t]))[0])
    if m==1 and R["lstm"] is not None:
        seq=pad_sequences(R["tok"].texts_to_sequences([t]),
                          maxlen=R["cfg"]["max_len"],padding="post")
        return int(np.argmax(R["lstm"].predict(seq,0)[0]))
    return 0

def answer(i):
    lbl=R["intent_map"].get(i,"unknown")
    r=R["responses"].get(lbl,[])
    return random.choice(r) if r else f"About {lbl}, can you rephrase?"

def stream(t):
    for w in t.split():
        yield w+" "
        time.sleep(0.03)

if "chat" not in st.session_state:
    st.session_state.chat=[{"role":"assist","text":"Hello! I'm your ErikodxIT assistant. What can I help you find today?"}]

for m in st.session_state.chat:
    if m["role"]=="assist":
        st.markdown(f"<div class='chat'><div class='label'>Assist</div><div class='assist'>{safe(m['text'])}</div></div>",unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat'><div class='label' style='text-align:right;'>You</div><div class='user'>{safe(m['text'])}</div></div>",unsafe_allow_html=True)

msg=st.chat_input("Type your message...")

if msg:
    u=safe(msg)
    st.session_state.chat.append({"role":"user","text":u})
    st.markdown(f"<div class='chat'><div class='label' style='text-align:right;'>You</div><div class='user'>{u}</div></div>",unsafe_allow_html=True)

    intent=predict(u,choose(u))
    reply=answer(intent)

    ph=st.empty()
    out=""
    for c in stream(reply):
        out+=c
        ph.markdown(f"<div class='chat'><div class='label'>Assist</div><div class='assist'>{safe(out)}</div></div>",unsafe_allow_html=True)

    st.session_state.chat.append({"role":"assist","text":reply})
