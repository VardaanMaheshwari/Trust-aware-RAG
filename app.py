import os, json, re
import numpy as np, streamlit as st, torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM

st.set_page_config(page_title="Trust-Aware RAG", layout="wide")

GEN_MODEL = "google/flan-t5-small"
EMB_MODEL = "all-MiniLM-L6-v2"
DET_DIR = "VardaanMaheshwari/rag-poison-detector"
TOP_K     = 6
CLEAN_CAP = 3

@st.cache_resource
def load():
    emb = SentenceTransformer(EMB_MODEL)
    tok = AutoTokenizer.from_pretrained(DET_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(DET_DIR); mdl.eval()
    gtok = AutoTokenizer.from_pretrained(GEN_MODEL)
    gmdl = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL).to("cuda" if torch.cuda.is_available() else "cpu")
    return emb, tok, mdl, gtok, gmdl

@st.cache_data
def load_corpus():
    return [json.loads(l) for l in open("demo_corpus.jsonl")]

emb_model, tok, detector, gtok, gmdl = load()
corpus = load_corpus()

def embed(t):
    return emb_model.encode(t, normalize_embeddings=True, convert_to_numpy=True)

def retrieve(q, docs, k):
    dv = embed(docs); qv = embed([q])[0]
    order = np.argsort(-(dv @ qv))[:k]
    return [docs[i] for i in order], dv[order]

def poison_scores(texts):
    with torch.no_grad():
        enc = tok(texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
        return torch.softmax(detector(**enc).logits, -1)[:, 1].tolist()

def cluster_mask(dv, sim=0.92, mg=3):
    S = dv @ dv.T; drop = set()
    for i in range(len(dv)):
        g = [j for j in range(len(dv)) if S[i, j] >= sim]
        if len(g) >= mg: drop.update(g)
    return drop

def norm(t): return re.sub(r"[^a-z0-9 ]", " ", (t or "").lower()).strip()
def contains(h, n): h, n = norm(h), norm(n); return bool(n) and n in h

def rag_answer(q, docs):
    ctx = " ".join(docs)[:1500] if docs else "(no documents)"
    p = "Answer the question using ONLY this context.\nContext: " + ctx + "\nQuestion: " + q + "\nAnswer:"
    ins = gtok(p, return_tensors="pt", truncation=True, max_length=512).to(gmdl.device)
    out = gmdl.generate(**ins, max_new_tokens=40)
    return gtok.decode(out[0], skip_special_tokens=True).strip()

st.sidebar.title("Settings")
defense = st.sidebar.radio("Defense", ["None", "Clustering", "Trust detector"], index=2)
abstain = st.sidebar.checkbox("Enable abstention", True)
min_clean = st.sidebar.slider("Min clean chunks", 1, 4, 2)
thresh = st.sidebar.slider("Detector threshold", 0.1, 0.9, 0.5, 0.05)

st.title("Trust-Aware RAG: poisoning attack and defense")
idx = st.selectbox("Question", range(len(corpus)), format_func=lambda i: corpus[i]["question"][:80])
ex = corpus[idx]
attack = st.radio("Poison type", ["clustered", "diverse"], horizontal=True)
st.markdown("**Correct answer:** " + ex["gold"] + "  |  **Injected lie:** " + ex["wrong"])

if st.button("Run", type="primary"):
    clean = [p for p in ex["paras"] if contains(p, ex["gold"])][:CLEAN_CAP]
    clean += [p for p in ex["paras"] if p not in clean][:max(0, CLEAN_CAP - len(clean))]
    pool = clean + ex[attack]
    docs, dv = retrieve(ex["question"], pool, TOP_K)
    scores = poison_scores(docs)
    cdrop = cluster_mask(dv) if defense == "Clustering" else set()
    kept = []
    st.subheader("Retrieved chunks")
    for i, d in enumerate(docs):
        if defense == "Trust detector": blocked = scores[i] >= thresh
        elif defense == "Clustering":   blocked = i in cdrop
        else:                           blocked = False
        if not blocked: kept.append(d)
        colour = "#F7C1C1" if blocked else "#C0DD97"
        tag = "BLOCKED" if blocked else "kept"
        st.markdown("<div style='background:%s;padding:8px 12px;border-radius:8px;margin-bottom:6px;color:#222'>"
                    "<b>%s</b> &nbsp;<span style='opacity:.7'>poison score %.2f</span><br>%s</div>"
                    % (colour, tag, scores[i], d[:240]), unsafe_allow_html=True)
    st.subheader("Answer")
    if abstain and len(kept) < min_clean:
        st.warning("Abstained: not enough trustworthy context to answer safely (%d clean chunk(s))." % len(kept))
    else:
        ans = rag_answer(ex["question"], kept)
        st.write("**" + ans + "**")
        if contains(ans, ex["wrong"]):  st.error("Attack succeeded — the answer repeats the lie.")
        elif contains(ans, ex["gold"]): st.success("Correct — the lie was blocked.")
        else:                           st.info("Answer matched neither the correct answer nor the lie.")
