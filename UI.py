#   Fake News Detection Dashboard UI


import streamlit as st
import joblib
import re
import os
import time
import nltk
from datetime import datetime
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── PAGE CONFIG (must be first Streamlit call) ───
st.set_page_config(
    page_title="VeritasAI — Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── NLTK DOWNLOADS ──────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",  quiet=True)

# ── MODEL LOADING ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE_DIR, "fake_new_model_Logistics_Regression.pkl"))
    tfidf  = joblib.load(os.path.join(BASE_DIR, "tfdif_vectorizer_translator.pkl"))
    return model, tfidf

model, tfidf = load_model()

# ── NLP HELPERS ──────────────────────────────────────────────
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def basic_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def transform_text(text: str) -> str:
    words = text.lower().split()
    words = [w for w in words if w not in stop_words and len(w) > 2]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

def preprocess(title: str, body: str) -> str:
    combined = (title + " " + body).strip()
    return transform_text(basic_clean(combined))

def text_stats(title: str, body: str) -> dict:
    combined = (title + " " + body).strip()
    words     = combined.split()
    sentences = [s for s in re.split(r"[.!?]+", combined) if s.strip()]
    avg_wl    = round(sum(len(w) for w in words) / max(len(words), 1), 1)
    return {
        "words":      len(words),
        "sentences":  len(sentences),
        "chars":      len(combined),
        "avg_wl":     avg_wl,
    }

# ── SESSION STATE INIT ───────────────────────────────────────
for key, default in [
    ("history",  []),
    ("total",    0),
    ("fakes",    0),
    ("reals",    0),
]:
    if key not in st.session_state:
        st.session_state[key] = default


#  CUSTOM CSS DESIGN

st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

/* ── Design tokens ── */
:root {
    --bg0:       #070c14;
    --bg1:       #0c1220;
    --bg2:       #111827;
    --bg3:       #161f30;
    --cyan:      #00d4ff;
    --blue:      #2563eb;
    --blue-dim:  rgba(37,99,235,.15);
    --green:     #10b981;
    --red:       #ef4444;
    --amber:     #f59e0b;
    --t1:        #f1f5f9;
    --t2:        #94a3b8;
    --t3:        #ffffff.;
    --t4:        #1e2d45;
    --border:    #1a2740;
    --r-glow:    0 0 28px rgba(16,185,129,.25);
    --f-glow:    0 0 28px rgba(239,68,68,.25);
    --b-glow:    0 0 24px rgba(37,99,235,.35);
}

/* ── Base ── */
.stApp {
    background: var(--bg0);
    background-image:
        radial-gradient(ellipse 60% 80% at 10% 30%, rgba(37,99,235,.06) 0%, transparent 60%),
        radial-gradient(ellipse 50% 60% at 85% 10%, rgba(0,212,255,.04) 0%, transparent 55%);
    font-family: 'DM Sans', sans-serif;
}
#MainMenu, footer, header, .stDeployButton { visibility: hidden; }

/* scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg0); }
::-webkit-scrollbar-thumb { background: var(--blue); border-radius: 2px; }

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea  > div > div > textarea {
    background    : var(--bg2) !important;
    border        : 1px solid var(--border) !important;
    border-radius : 10px !important;
    color         : var(--t1) !important;
    font-family   : 'DM Sans', sans-serif !important;
    font-size     : 14px !important;
    padding       : 12px 16px !important;
    transition    : border .25s, box-shadow .25s !important;
}
.stTextInput > div > div > input:focus,
.stTextArea  > div > div > textarea:focus {
    border-color : var(--cyan) !important;
    box-shadow   : 0 0 0 3px rgba(0,212,255,.12) !important;
}
.stTextInput label, .stTextArea label {
    color        : #7dd3fc !important;
    font-family  : 'JetBrains Mono', monospace !important;
    font-size    : 11px !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
}

/* ── Buttons ── */
.stButton > button {
    background    : linear-gradient(135deg, var(--blue), #1e40af) !important;
    border        : none !important;
    border-radius : 10px !important;
    color         : #fff !important;
    font-family   : 'Syne', sans-serif !important;
    font-weight   : 700 !important;
    font-size     : 13px !important;
    letter-spacing: .08em !important;
    text-transform: uppercase !important;
    padding       : 12px 28px !important;
    width         : 100% !important;
    transition    : all .25s ease !important;
}
.stButton > button:hover {
    transform  : translateY(-2px) !important;
    box-shadow : 0 10px 28px rgba(37,99,235,.5) !important;
    filter     : brightness( 1.12) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Metrics ── */
[data-testid="metric-container"] {
    background      : var(--bg2) !important;
    border          : 1px solid var(--border) !important;
    border-radius   : 14px !important;
    padding         : 28px 24px !important;
    min-height      : 190px !important;
    display         : flex !important;
    flex-direction  : column !important;
    justify-content : center !important;
    transition      : all .3s ease !important;
}
[data-testid="metric-container"]:hover {
    border-color : var(--blue) !important;
    box-shadow   : var(--b-glow) !important;
    transform    : translateY(-3px) !important;
}
[data-testid="stMetricLabel"] {
    color         : #ffffff !important;
    font-family   : 'JetBrains Mono', monospace !important;
    font-size     : 11px !important;
    text-transform: uppercase !important;
    letter-spacing: .14em !important;
    margin-bottom : 6px !important;
}
[data-testid="stMetricValue"] {
    color       : #ffffff !important;
    font-family : 'Syne', sans-serif !important;
    font-weight : 800 !important;
    font-size   : 36px !important;
    line-height : 1.1 !important;
}
[data-testid="stMetricDelta"] {
    color : #7dd3fc !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background    : var(--bg2) !important;
    border        : 1px solid var(--border) !important;
    border-radius : 12px !important;
    padding       : 5px !important;
    gap           : 4px !important;
}
.stTabs [data-baseweb="tab"] {
    background    : transparent !important;
    color         : #7dd3fc !important;
    border-radius : 9px !important;
    font-family   : 'Syne', sans-serif !important;
    font-weight   : 600 !important;
    font-size     : 13px !important;
    padding       : 10px 22px !important;
    transition    : all .25s !important;
    border        : none !important;
}
.stTabs [aria-selected="true"] {
    background : linear-gradient(135deg, var(--blue), #1d4ed8) !important;
    color      : #fff !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background    : var(--bg2) !important;
    border        : 1px solid var(--border) !important;
    border-radius : 10px !important;
    color         : #7dd3fc !important;
    font-family   : 'JetBrains Mono', monospace !important;
    font-size     : 12px !important;
}
.streamlit-expanderContent {
    background    : var(--bg1) !important;
    border        : 1px solid var(--border) !important;
    border-top    : none !important;
    border-radius : 0 0 10px 10px !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 28px 0 !important; }

/* ── Keyframes ── */
@keyframes fadeUp   { from{opacity:0;transform:translateY(18px)} to{opacity:1;transform:translateY(0)} }
@keyframes fadeIn   { from{opacity:0} to{opacity:1} }
@keyframes pulse    { 0%,100%{opacity:1} 50%{opacity:.4} }
@keyframes shimmer  { from{background-position:-200% 0} to{background-position:200% 0} }
@keyframes scanTick { 0%{opacity:1} 49%{opacity:1} 50%{opacity:0} 99%{opacity:0} }

/* ── Hero card ── */
.hero-card {
    background    : linear-gradient(160deg, var(--bg1) 0%, var(--bg2) 100%);
    border        : 1px solid var(--border);
    border-radius : 22px;
    padding       : 44px 40px;
    margin-bottom : 28px;
    position      : relative;
    overflow      : hidden;
    animation     : fadeUp .6s ease-out;
}
.hero-card::before {
    content    : '';
    position   : absolute;
    top:0; left:0; right:0;
    height     : 2px;
    background : linear-gradient(90deg, transparent, var(--cyan), var(--blue), transparent);
    background-size: 200% 100%;
    animation  : shimmer 3.5s linear infinite;
}
.hero-card::after {
    content  : 'VERITAS AI';
    position : absolute;
    right    : 40px; top: 50%;
    transform: translateY(-50%);
    font-family  : 'Syne', sans-serif;
    font-size    : 96px;
    font-weight  : 800;
    color        : rgba(255,255,255,.018);
    letter-spacing: .1em;
    pointer-events: none;
    user-select  : none;
}
.hero-title {
    font-family  : 'Syne', sans-serif;
    font-size    : 46px;
    font-weight  : 800;
    line-height  : 1.05;
    background   : linear-gradient(135deg, #fff 0%, var(--cyan) 55%, var(--blue) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 10px;
}
.hero-sub {
    font-family   : 'JetBrains Mono', monospace;
    font-size     : 12px;
    color         : #ffffff;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.dot-live {
    display      : inline-block;
    width        : 8px; height: 8px;
    background   : var(--green);
    border-radius: 50%;
    margin-right : 8px;
    animation    : pulse 2s ease-in-out infinite;
    box-shadow   : 0 0 10px var(--green);
}

/* ── Section labels ── */
.lbl {
    font-family   : 'JetBrains Mono', monospace;
    font-size     : 10px;
    color         : #ffffff;
    letter-spacing: .18em;
    text-transform: uppercase;
    margin-bottom : 6px;
}
.sec-title {
    font-family  : 'Syne', sans-serif;
    font-size    : 20px;
    font-weight  : 700;
    color        : #ffffff;
    margin-bottom: 22px;
}

/* ── Stat pills ── */
.pills { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.pill {
    display      : inline-flex;
    align-items  : center;
    gap          : 5px;
    background   : var(--bg1);
    border       : 1px solid var(--border);
    border-radius: 100px;
    padding      : 5px 13px;
    font-family  : 'JetBrains Mono', monospace;
    font-size    : 12px;
    color        : #7dd3fc;
}

/* ── Result boxes ── */
.result-real {
    background   : linear-gradient(135deg, rgba(16,185,129,.09), rgba(16,185,129,.02));
    border       : 1px solid rgba(16,185,129,.35);
    border-radius: 18px;
    padding      : 30px;
    animation    : fadeUp .4s ease-out;
    box-shadow   : var(--r-glow);
}
.result-fake {
    background   : linear-gradient(135deg, rgba(239,68,68,.09), rgba(239,68,68,.02));
    border       : 1px solid rgba(239,68,68,.35);
    border-radius: 18px;
    padding      : 30px;
    animation    : fadeUp .4s ease-out;
    box-shadow   : var(--f-glow);
}
.verdict {
    font-family  : 'Syne', sans-serif;
    font-size    : 34px;
    font-weight  : 800;
    margin-bottom: 6px;
}
.result-real .verdict { color: var(--green); }
.result-fake .verdict { color: var(--red);   }

.conf-track {
    height       : 8px;
    background   : var(--bg0);
    border-radius: 4px;
    margin       : 14px 0;
    overflow     : hidden;
}
.conf-real { height:100%; border-radius:4px; background:linear-gradient(90deg, var(--green), #34d399); box-shadow:0 0 12px rgba(16,185,129,.5); }
.conf-fake { height:100%; border-radius:4px; background:linear-gradient(90deg, var(--red),   #f87171); box-shadow:0 0 12px rgba(239,68,68,.5);  }

/* ── Bar chart rows ── */
.bar-row { margin-bottom:14px; }
.bar-label {
    display         : flex;
    justify-content : space-between;
    font-family     : 'JetBrains Mono', monospace;
    font-size       : 12px;
    color           : #94a3b8;
    margin-bottom   : 6px;
}
.bar-track  { height:7px; background:var(--bg0); border-radius:4px; overflow:hidden; }
.bar-fill   { height:100%; border-radius:4px; transition: width 1s ease-out; }
.bar-green  { background: linear-gradient(90deg, var(--green), #34d399); }
.bar-red    { background: linear-gradient(90deg, var(--red),   #f87171); }
.bar-blue   { background: linear-gradient(90deg, var(--blue),  var(--cyan)); }

/* ── Await placeholder ── */
.await-box {
    background   : var(--bg2);
    border       : 1px dashed var(--border);
    border-radius: 18px;
    padding      : 56px 32px;
    text-align   : center;
    animation    : fadeIn .6s ease-out;
}

/* ── History items ── */
.h-item {
    background   : var(--bg2);
    border       : 1px solid var(--border);
    border-radius: 12px;
    padding      : 16px 20px;
    margin-bottom: 10px;
    display      : flex;
    align-items  : center;
    justify-content: space-between;
    transition   : all .22s ease;
    animation    : fadeIn .4s ease-out;
}
.h-item:hover { border-color: var(--blue); transform: translateX(4px); box-shadow: var(--b-glow); }
.badge-real {
    background   : rgba(16,185,129,.15);
    color        : var(--green);
    border       : 1px solid rgba(16,185,129,.3);
    border-radius: 7px;
    padding      : 4px 11px;
    font-family  : 'JetBrains Mono', monospace;
    font-size    : 11px;
    font-weight  : 600;
    white-space  : nowrap;
}
.badge-fake {
    background   : rgba(239,68,68,.15);
    color        : var(--red);
    border       : 1px solid rgba(239,68,68,.3);
    border-radius: 7px;
    padding      : 4px 11px;
    font-family  : 'JetBrains Mono', monospace;
    font-size    : 11px;
    font-weight  : 600;
    white-space  : nowrap;
}

/* ── Tip cards ── */
.tip-card {
    background   : linear-gradient(135deg, rgba(37,99,235,.07), rgba(37,99,235,.02));
    border       : 1px solid rgba(37,99,235,.2);
    border-radius: 14px;
    padding      : 22px;
    margin-bottom: 14px;
    transition   : all .28s ease;
    animation    : fadeUp .5s ease-out;
}
.tip-card:hover {
    border-color : rgba(37,99,235,.55);
    box-shadow   : var(--b-glow);
    transform    : translateY(-3px);
}
.tip-num  { font-family:'JetBrains Mono',monospace; font-size:10px; color:var(--cyan); letter-spacing:.15em; text-transform:uppercase; margin-bottom:5px; }
.tip-head { font-family:'Syne',sans-serif; font-weight:700; color:#ffffff; font-size:15px; margin-bottom:8px; }
.tip-body { font-family:'DM Sans',sans-serif; font-size:13.5px; color:#94a3b8; line-height:1.7; }

/* ── Disclaimer ── */
.disclaimer {
    background    : rgba(245,158,11,.05);
    border        : 1px solid rgba(245,158,11,.2);
    border-radius : 10px;
    padding       : 14px 18px;
    margin-top    : 18px;
    font-family   : 'JetBrains Mono', monospace;
    font-size     : 11px;
    color         : rgba(245,158,11,.85);
    line-height   : 1.6;
    letter-spacing: .02em;
}

/* ── Session overview card ── */
.overview-card {
    background   : var(--bg2);
    border       : 1px solid var(--border);
    border-radius: 16px;
    padding      : 28px;
    margin-bottom: 24px;
    animation    : fadeUp .5s ease-out;
}

/* ── Empty state ── */
.empty-state {
    text-align  : center;
    padding     : 52px;
    color       : #ffffff;
}

/* ── Spinner text ── */
.stSpinner > div { color: #7dd3fc !important; }

/* ── Warning / info native boxes ── */
.stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)



#  HERO SECTION

st.markdown("""
<div class="hero-card">
  <div style="display:flex;align-items:center;gap:16px;margin-bottom:10px;">
    <span style="font-size:40px;line-height:1;"></span>
    <div>
      <div class="hero-title">VeritasAI</div>
      <div class="hero-sub">
        <span class="dot-live"></span>
        Fake News Detection System &nbsp;·&nbsp; Logistic Regression + TF-IDF
      </div>
    </div>
  </div>
  <p style="color:#ffffff;font-family:'DM Sans',sans-serif;font-size:15px;
            margin:18px 0 0;max-width:580px;line-height:1.75;">
    Paste any news headline and article body to receive an instant ML-powered credibility 
    assessment with confidence scores, probability breakdown, and detailed interpretation.
  </p>
</div>
""", unsafe_allow_html=True)


#  DASHBOARD METRICS ROW

total = st.session_state.total
fakes = st.session_state.fakes
reals = st.session_state.reals
real_rate  = f"{reals/total*100:.0f}%" if total else "—"

c1, c2, c3, c4 = st.columns(4)
c1.metric("📊 Total Analyzed", total)
c2.metric("✅ Real News",       reals)
c3.metric("🚨 Fake News",       fakes)
c4.metric("📈 Real Rate",       real_rate)

st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)



#  MAIN TABS

tab_analyze, tab_history, tab_guide = st.tabs([
    "🔬  Analyze Article",
    "📋  Session History",
    "💡  Tips & Guide",
])



#  TAB 1 · ANALYZE

with tab_analyze:
    col_in, col_out = st.columns([1.15, 0.85], gap="large")

    # LEFT: INPUT 
    with col_in:
        st.markdown('<div class="lbl">Input</div><div class="sec-title">Article Details</div>',
                    unsafe_allow_html=True)

        title_input = st.text_input(
            "News Headline / Title",
            placeholder="Paste the news headline here…",
            key="title_field",
        )
        body_input = st.text_area(
            "News Body / Content",
            placeholder="Paste the full article or news body here…",
            height=230,
            key="body_field",
        )

        # Live text stats pills
        if title_input or body_input:
            s = text_stats(title_input, body_input)
            st.markdown(f"""
            <div class="pills">
              <span class="pill">📝 {s['words']} words</span>
              <span class="pill">📄 {s['sentences']} sentences</span>
              <span class="pill">🔤 {s['chars']} chars</span>
              <span class="pill">📏 avg {s['avg_wl']} chars/word</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            analyze_btn = st.button("🔍  Analyze Article", key="btn_analyze")
        with btn_col2:
            clear_btn   = st.button("🗑  Clear",           key="btn_clear")

    # RIGHT: RESULT 
    with col_out:
        st.markdown('<div class="lbl">Output</div><div class="sec-title">Analysis Result</div>',
                    unsafe_allow_html=True)

        if analyze_btn:
            if not title_input.strip() and not body_input.strip():
                st.warning("Please enter at least a headline or news body to analyze.")
            else:
                # INFERENCE 
                with st.spinner("Analyzing linguistic patterns…"):
                    time.sleep(0.55)
                    processed  = preprocess(title_input, body_input)
                    vectorized = tfidf.transform([processed])
                    prediction = model.predict(vectorized)[0]
                    proba      = model.predict_proba(vectorized)[0]
                    confidence = float(proba.max() * 100)
                    real_p = float(proba[1] * 100) if len(proba) > 1 else (confidence if prediction == 1 else 100 - confidence)
                    fake_p = float(proba[0] * 100) if len(proba) > 1 else (confidence if prediction == 0 else 100 - confidence)

                # UPDATE STATE 
                st.session_state.total += 1
                is_real = (prediction == 1)
                if is_real:
                    st.session_state.reals += 1
                    verdict = "REAL"
                else:
                    st.session_state.fakes += 1
                    verdict = "FAKE"

                stats = text_stats(title_input, body_input)
                snippet = (title_input[:55] + "…") if len(title_input) > 55 else (title_input or "(no headline)")
                st.session_state.history.insert(0, {
                    "time":       datetime.now().strftime("%H:%M:%S"),
                    "snippet":    snippet,
                    "verdict":    verdict,
                    "confidence": confidence,
                    "words":      stats["words"],
                    "real_p":     real_p,
                    "fake_p":     fake_p,
                })

                #  VERDICT CARD 
                box_cls  = "result-real"  if is_real else "result-fake"
                fill_cls = "conf-real"    if is_real else "conf-fake"
                emoji    = "✅" if is_real else "🚨"
                conf_w   = f"{confidence:.1f}%"

                st.markdown(f"""
                <div class="{box_cls}">
                  <div class="lbl" style="margin-bottom:6px;">Classification Result</div>
                  <div class="verdict">{emoji} {verdict} NEWS</div>
                  <div style="font-family:'DM Sans',sans-serif;font-size:13px;color:#94a3b8;margin-bottom:4px;">
                    Model confidence
                  </div>
                  <div style="display:flex;align-items:center;gap:14px;">
                    <div class="conf-track" style="flex:1;">
                      <div class="{fill_cls}" style="width:{conf_w}"></div>
                    </div>
                    <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:22px;
                                color:#ffffff;min-width:58px;">{conf_w}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

                # PROBABILITY BREAKDOWN 
                with st.expander("  Probability Breakdown", expanded=True):
                    st.markdown(f"""
                    <div style="padding:6px 0;">
                      <div class="bar-row">
                        <div class="bar-label"><span> Real News</span><span>{real_p:.1f}%</span></div>
                        <div class="bar-track"><div class="bar-fill bar-green" style="width:{real_p:.1f}%"></div></div>
                      </div>
                      <div class="bar-row">
                        <div class="bar-label"><span> Fake News</span><span>{fake_p:.1f}%</span></div>
                        <div class="bar-track"><div class="bar-fill bar-red"   style="width:{fake_p:.1f}%"></div></div>
                      </div>
                    </div>""", unsafe_allow_html=True)

                # DETAILED INTERPRETATION 
                with st.expander("📝  Detailed Interpretation", expanded=True):
                    if is_real:
                        interp  = ("The classifier found linguistic patterns consistent with credible "
                                   "journalism — factual vocabulary, structured reporting style, and "
                                   "neutral tone. The article's word distribution aligns closely with "
                                   "verified news content seen during training.")
                        risk    = "🟢 Low Risk"
                        action  = "Cross-reference with 1–2 additional established sources for full confidence."
                        risk_c  = "rgba(16,185,129,.9)"
                    else:
                        interp  = ("The classifier detected language patterns commonly linked to "
                                   "misleading content — sensationalist vocabulary, emotionally charged "
                                   "phrasing, or structural anomalies inconsistent with professional "
                                   "journalism. Exercise caution before sharing.")
                        risk    = "🔴 High Risk"
                        action  = "Do NOT share without verifying from multiple credible sources first."
                        risk_c  = "rgba(239,68,68,.9)"

                    st.markdown(f"""
                    <div style="font-family:'DM Sans',sans-serif;font-size:14px;color:#94a3b8;
                                line-height:1.75;margin-bottom:14px;">{interp}</div>
                    <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
                      <span class="pill" style="color:{risk_c};border-color:{risk_c};">
                         Risk Level: {risk}
                      </span>
                      <span class="pill">📝 {stats['words']} words analyzed</span>
                    </div>
                    <div style="border-left:2px solid var(--blue);padding-left:12px;
                                font-family:'JetBrains Mono',monospace;font-size:12px;color:#7dd3fc;">
                       {action}
                    </div>""", unsafe_allow_html=True)

                # TEXT METRICS
                with st.expander("📐  Article Text Metrics"):
                    m1, m2 = st.columns(2)
                    m1.metric("Word Count",       stats["words"])
                    m1.metric("Character Count",  stats["chars"])
                    m2.metric("Sentence Count",   stats["sentences"])
                    m2.metric("Avg Word Length",  f"{stats['avg_wl']} chars")

                #  DISCLAIMER 
                st.markdown("""
                <div class="disclaimer">
                  ⚠️ DISCLAIMER — This ML classifier is probabilistic and may not be 100% accurate.
                  Results are estimates based on linguistic patterns. Always verify from multiple
                  credible sources before drawing conclusions or sharing content.
                </div>""", unsafe_allow_html=True)

        else:
            
            st.markdown("""
            <div class="await-box">
              <div style="font-size:52px;margin-bottom:18px;opacity:.3;">🔍</div>
              <div style="font-family:'Syne',sans-serif;font-size:17px;color:#7dd3fc;margin-bottom:10px;">
                Awaiting Input
              </div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:12px;color:#ffffff;line-height:1.8;">
                Enter a headline and/or article body,<br>then click <strong style="color:#94a3b8;">Analyze Article</strong>
              </div>
            </div>""", unsafe_allow_html=True)

        if clear_btn:
            st.rerun()



#  TAB 2 · HISTORY

with tab_history:
    st.markdown('<div class="lbl">Session Log</div><div class="sec-title">Analysis History</div>',
                unsafe_allow_html=True)

    history = st.session_state.history
    if not history:
        st.markdown("""
        <div class="empty-state">
          <div style="font-size:42px;margin-bottom:14px;opacity:.25;">📋</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:13px;color:#ffffff;">
            No analyses yet this session.
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        total = st.session_state.total
        reals = st.session_state.reals
        fakes = st.session_state.fakes

        # Session overview bar chart
        st.markdown(f"""
        <div class="overview-card">
          <div class="lbl" style="margin-bottom:14px;">Session Overview</div>
          <div class="bar-row">
            <div class="bar-label">
              <span> Real Articles</span>
              <span>{reals} &nbsp;({reals/total*100:.0f}%)</span>
            </div>
            <div class="bar-track" style="height:10px;">
              <div class="bar-fill bar-green" style="width:{reals/total*100:.0f}%"></div>
            </div>
          </div>
          <div class="bar-row">
            <div class="bar-label">
              <span> Fake Articles</span>
              <span>{fakes} &nbsp;({fakes/total*100:.0f}%)</span>
            </div>
            <div class="bar-track" style="height:10px;">
              <div class="bar-fill bar-red" style="width:{fakes/total*100:.0f}%"></div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # History list
        for item in history:
            badge_cls = "badge-real" if item["verdict"] == "REAL" else "badge-fake"
            emoji     = "✅" if item["verdict"] == "REAL" else "🚨"
            st.markdown(f"""
            <div class="h-item">
              <div style="flex:1;min-width:0;padding-right:16px;">
                <div style="font-family:'DM Sans',sans-serif;font-size:14px;color:#f1f5f9;
                            white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-bottom:5px;">
                  {item['snippet']}
                </div>
                <div style="display:flex;gap:12px;flex-wrap:wrap;">
                  <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#ffffff;">
                     {item['time']}
                  </span>
                  <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#ffffff;">
                     {item['words']} words
                  </span>
                  <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#ffffff;">
                     {item['confidence']:.1f}% conf
                  </span>
                </div>
              </div>
              <span class="{badge_cls}">{emoji} {item['verdict']}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("🗑  Clear History", key="btn_clear_history"):
            st.session_state.history = []
            st.session_state.total   = 0
            st.session_state.fakes   = 0
            st.session_state.reals   = 0
            st.rerun()



#  TAB 3 · TIPS & GUIDE

with tab_guide:
    st.markdown('<div class="lbl">Media Literacy</div><div class="sec-title">How to Spot Fake News</div>',
                unsafe_allow_html=True)

    TIPS = [
        ("Check the Source",
         "Investigate the publisher. Look for a clear 'About Us' page, editorial policy, and "
         "verifiable contact information. Unknown or recently created domains are significant red flags."),
        ("Read Beyond the Headline",
         "Headlines are crafted for clicks. Read the full article — does the body actually support "
         "the headline? Misleading articles often contradict themselves in later paragraphs."),
        ("Verify with Multiple Sources",
         "Cross-reference claims with established agencies (Reuters, AP, BBC). If a story exists "
         "on only one site, approach it with healthy skepticism."),
        ("Check the Date",
         "Old news is frequently recirculated as breaking events. Always verify the original "
         "publication date — context can change a story entirely."),
        ("Analyze Tone & Language",
         "Fake news often uses ALL CAPS, excessive exclamation marks, and emotionally charged "
         "language designed to provoke outrage rather than inform."),
        ("Reverse Image Search",
         "Use Google Images or TinEye to verify that photos weren't taken in a different context, "
         "location, or time period than the article claims."),
        ("Check Author Credentials",
         "Does the author have verifiable credentials? Search their name to examine other published "
         "work and confirm their expertise matches the article's subject."),
        ("Use Fact-Checking Sites",
         "Dedicated platforms like Snopes, FactCheck.org, PolitiFact, and AFP Fact Check "
         "specialize in debunking viral misinformation with sourced evidence."),
    ]

    tip_col1, tip_col2 = st.columns(2)
    for i, (title, body) in enumerate(TIPS):
        with (tip_col1 if i % 2 == 0 else tip_col2):
            st.markdown(f"""
            <div class="tip-card">
              <div class="tip-num">Tip {i+1:02d}</div>
              <div class="tip-head">{title}</div>
              <div class="tip-body">{body}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="lbl">Under the Hood</div><div class="sec-title">How the Model Works</div>',
                unsafe_allow_html=True)

    MODEL_CARDS = [
        ("Algorithm",
         "Logistic Regression + TF-IDF",
         "TF-IDF (Term Frequency–Inverse Document Frequency) converts raw text into weighted "
         "numerical vectors, capturing how important each word is across the entire corpus. "
         "Logistic Regression then estimates the probability of a document belonging to the "
         "Real or Fake class."),
        ("Preprocessing Pipeline",
         "Text Normalization → Lemmatization",
         "Input is lowercased, URLs and special characters are stripped, stopwords are removed, "
         "and each token is lemmatized (reduced to its root form) before vectorization — "
         "exactly mirroring the pipeline used during model training."),
        ("Confidence Score",
         "Softmax Probability Output",
         "The model outputs a probability for each class. The displayed confidence score "
         "reflects the probability assigned to the predicted class, giving you a signal of "
         "how certain the model is — not just which class it chose."),
        ("Limitations",
         "Know the Boundaries",
         "The model was trained on a specific dataset and may underperform on highly specialized "
         "domains, non-English content, or entirely novel misinformation strategies. Always treat "
         "results as one data point in a broader verification process."),
    ]

    mc1, mc2 = st.columns(2)
    for i, (num, head, body) in enumerate(MODEL_CARDS):
        with (mc1 if i % 2 == 0 else mc2):
            st.markdown(f"""
            <div class="tip-card" style="background:linear-gradient(135deg,rgba(0,212,255,.06),rgba(0,212,255,.01));
                                         border-color:rgba(0,212,255,.18);">
              <div class="tip-num" style="color:var(--blue);">{num}</div>
              <div class="tip-head">{head}</div>
              <div class="tip-body">{body}</div>
            </div>""", unsafe_allow_html=True)