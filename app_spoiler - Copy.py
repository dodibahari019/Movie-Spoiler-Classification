"""
=============================================================================
app_spoiler.py  —  Movie Spoiler Classification · Streamlit Web App
=============================================================================
Proyek  : Movie Spoiler Classification (Letterboxd Reviews Bahasa Indonesia)
Nama    : Dodi Bahari | NIM: 10123316
Model   : SVM LinearSVC | TF-IDF N-Gram (1,2) | Chi2 k=1000 + ANOVA k=8
Pipeline: Identik dengan predict.py v1.0

CARA JALANKAN:
    streamlit run app_spoiler.py

STRUKTUR FOLDER:
    app_spoiler.py
    models/
        tfidf_model.joblib
        numerical_scaler.joblib
        var_thresh_tfidf.joblib
        var_thresh_meta.joblib
        chi2_selector.joblib
        anova_selector.joblib
        svm_tfidf_best_model.joblib
        svm_tfidf_best_model_calibrated.joblib

INSTALL:
    pip install streamlit PySastrawi scikit-learn pandas numpy joblib scipy
=============================================================================
"""

import re
import os
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp
import streamlit as st

warnings.filterwarnings("ignore")

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="SpoilerCheck - Movie Review Classifier",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# KONFIGURASI PATH
# =============================================================================
CURRENT_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = os.path.join(CURRENT_DIR, "models")
IN_TFIDF_MODEL = os.path.join(MODELS_DIR, "tfidf_model.joblib")
IN_NUM_SCALER  = os.path.join(MODELS_DIR, "numerical_scaler.joblib")
IN_VT_TFIDF    = os.path.join(MODELS_DIR, "var_thresh_tfidf.joblib")
IN_VT_META     = os.path.join(MODELS_DIR, "var_thresh_meta.joblib")
IN_CHI2_SEL    = os.path.join(MODELS_DIR, "chi2_selector.joblib")
IN_ANOVA_SEL   = os.path.join(MODELS_DIR, "anova_selector.joblib")
IN_BEST_MODEL  = os.path.join(MODELS_DIR, "svm_tfidf_best_model.joblib")
IN_BEST_CALIB  = os.path.join(MODELS_DIR, "svm_tfidf_best_model_calibrated.joblib")

CONF_THRESHOLD = 0.50
MIN_WORDS      = 5
MIN_TOKEN_LEN  = 3

# =============================================================================
# NLP PIPELINE
# =============================================================================

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE
)

SLANG_DICT = {
    'yg':'yang','yg.':'yang','dgn':'dengan','dg':'dengan',
    'utk':'untuk','tuk':'untuk','buat':'untuk','wat':'untuk',
    'dr':'dari','dri':'dari','pd':'pada','ttg':'tentang',
    'dlm':'dalam','thd':'terhadap','tsb':'tersebut','ama':'dengan',
    'tdk':'tidak','ga':'tidak','gak':'tidak','nggak':'tidak',
    'enggak':'tidak','ngga':'tidak','gk':'tidak','tak':'tidak','kagak':'tidak',
    'bgt':'banget','bngt':'banget','bgs':'bagus','bgus':'bagus',
    'krn':'karena','karna':'karena','krena':'karena',
    'sgt':'sangat','sgt.':'sangat','lbh':'lebih','lbih':'lebih',
    'bnyk':'banyak','byk':'banyak','skrg':'sekarang',
    'sbnrnya':'sebenarnya','emg':'memang','mmg':'memang',
    'mgkn':'mungkin','mnrt':'menurut',
    'gw':'saya','gue':'saya','gua':'saya',
    'lo':'kamu','lu':'kamu','loe':'kamu','km':'kamu','mrk':'mereka',
    'bs':'bisa','bsa':'bisa','hrs':'harus','wjb':'wajib',
    'mo':'mau','spy':'supaya','biar':'supaya',
    'tp':'tapi','ttp':'tetapi','tetep':'tetap',
    'klo':'kalau','kalu':'kalau','kalo':'kalau',
    'klu':'kalau','kl':'kalau','krg':'kurang','kurg':'kurang',
    'sdh':'sudah','udh':'sudah','udah':'sudah','dah':'sudah',
    'blm':'belum','blom':'belum','msh':'masih','jg':'juga',
    'jd':'jadi','jdi':'jadi','bakal':'akan','bakalan':'akan',
    'trus':'terus','trs':'terus',
    'gimana':'bagaimana','gmn':'bagaimana',
    'kenapa':'mengapa','knpa':'mengapa',
    'kyk':'seperti','kaya':'seperti','kayak':'seperti','kyak':'seperti',
    'aja':'saja','doang':'saja','tok':'saja','thok':'saja',
    'gitu':'begitu','gini':'begini','bkn':'bukan','bkn.':'bukan',
    'nonton':'tonton','nntn':'tonton','bikin':'membuat','bkin':'membuat',
    'liat':'lihat','lht':'lihat','tau':'tahu','tw':'tahu',
    'pke':'pakai','pkai':'pakai','abis':'habis',
    'nyampe':'sampai','sampe':'sampai','ktnya':'katanya',
    'org':'orang','orng':'orang','pling':'paling','plng':'paling',
    'asik':'asyik','beneran':'sungguh','bnr':'benar','sama2':'sama-sama',
    'jg.':'juga','juga2':'juga','keren':'keren',
}

SPOILER_KEYWORDS = {
    'akhirnya','ternyata','sebenarnya','padahal','rupanya',
    'tibatiba','mendadak','terlambat','awalnya','mulanya','selanjutnya',
    'akhir','awal','kemudian','lalu',
    'mati','tewas','bunuh','membunuh','dibunuh','membunuhnya',
    'meninggal','meninggalkan','gugur','wafat',
    'hilang','menghilang','menghilangkan','kehilangan','kematian','terbunuh',
    'bom','ledakan','hancur','menghancurkan',
    'kalah','menang','gagal','berhasil','selamat','survive','hidup',
    'terungkap','terbongkar','terbukti','terkuak','ketahuan',
    'diketahui','diungkap','mengungkap','mengungkapkan',
    'pelaku','pelakunya','penjahat','antagonis',
    'twist','kejutan','mengejutkan','rahasia','identitas',
    'adegan','scene','karakter','tokoh','plot','alur',
    'menikah','berpisah','bercerai','putus','pacaran',
    'bersaudara','saudara','ayah','ibu','anak',
    'kaget','syok','shock','terkejut','menangis',
    'sedih','marah','membenci','nangis',
    'pengkhianat','mengkhianati','berkhianat',
    'tidak','bukan','tanpa',
}

ENGLISH_STOPWORDS = {
    'the','and','of','to','is','it','in','for','that','this','was','are',
    'be','been','being','have','has','had','do','does','did',
    'not','no','nor','but','or','so','yet',
    'with','from','by','at','on','as','an','a',
    'they','their','them','he','she','we','you','i',
    'his','her','its','my','your','our',
    'what','who','how','when','where','which','why',
    'can','will','would','could','should','may','might',
    'just','also','very','really','more','most',
    'good','great','bad','well','than','then',
    'there','here','up','out','all','some','any',
    'if','because','while','after','before','about',
    'into','through','over','even','still','back',
    'much','many','way','like','make','made','get',
    'go','come','know','think','see','look','want',
    'too','only','own','other','new','same','off',
    'few','time','each','now','both','between',
    'movie','film','story','scene','character','plot',
    'acting','watch','watched','watching','review',
    'recommend','highly','really','pretty','quite',
    'am','me','us','ok','oh','ah','eh','hm','likes',
}

EKSPRESI_STOPWORDS = {
    'wkwk','wkwkwk','wkwkwkwk','wkwkwkwkwk',
    'haha','hahaha','hahahaha','hehe','hehehe',
    'hihi','hoho','huhu','hiks','lol','lmao','omg','wtf','omfg',
    'eh','ah','oh','yah','astaga','astagfirullah','astaghfirullah',
    'anjir','anjay','gokil','mantul','weh','weeh','wih','wiih',
}

PARTIKEL_STOPWORDS = {
    'sih','deh','nih','tuh','lah','kah','dong','nah','kok',
    'saja','cuma','hanya','begitu','begini',
    'banget','sangat','sekali','amat',
    'paling','lebih','kurang','emang','memang',
    'sebuah','seorang','suatu','ya','iya','ok','oke',
    'dulu','nanti','segera','sering','selalu','kadang','jarang',
    'banyak','sedikit','hampir','sekitar','cerita','kisah','keren','sip',
}

def _get_sastrawi_sw():
    try:
        from Sastrawi.StopWordRemoverFactory import StopWordRemoverFactory
        return set(StopWordRemoverFactory().get_stop_words())
    except ImportError:
        return set()

@st.cache_resource
def build_stopwords():
    sw = _get_sastrawi_sw()
    sw |= ENGLISH_STOPWORDS | EKSPRESI_STOPWORDS | PARTIKEL_STOPWORDS
    sw -= SPOILER_KEYWORDS
    return sw

STOP_WORDS = build_stopwords()

def normalize_repeated_chars(text):
    if not text or pd.isna(text): return ''
    return re.sub(r'(.)\1{2,}', r'\1\1', str(text))

def normalize_slang(text):
    if not text: return ''
    return ' '.join(SLANG_DICT.get(t.lower(), t) for t in str(text).split())

def clean_noise(text):
    if not text: return ''
    t = EMOJI_PATTERN.sub(' ', str(text))
    t = re.sub(r'[^\x00-\x7F]+', ' ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'https?://\S+|www\.\S+', ' ', t)
    t = re.sub(r'\b\d+\b', ' ', t)
    t = re.sub(r'[^a-zA-Z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def case_folding(text):
    return str(text).lower() if text else ''

def tokenize(text):
    if not text or pd.isna(text): return []
    return [w for w in str(text).split() if w.isalpha()]

def remove_stopwords(tokens):
    return [t for t in tokens if t in SPOILER_KEYWORDS or t not in STOP_WORDS]

def filter_short_tokens(tokens):
    return [t for t in tokens if len(t) >= MIN_TOKEN_LEN]

def nlp_pipeline(text):
    raw = str(text) if (text and not pd.isna(text)) else ''
    return ' '.join(filter_short_tokens(remove_stopwords(tokenize(case_folding(clean_noise(normalize_slang(normalize_repeated_chars(raw))))))))

# =============================================================================
# METADATA
# =============================================================================
def rasio_kapital(t):
    huruf = re.sub(r'[^a-zA-Z]','',str(t))
    kapital = re.sub(r'[^A-Z]','',str(t))
    return round(len(kapital)/len(huruf),4) if huruf else 0.0

def panjang_kata_rata(t):
    words = str(t).split()
    p = [len(re.sub(r'[^a-zA-Z]','',w)) for w in words]
    p = [x for x in p if x>0]
    return round(sum(p)/len(p),2) if p else 0.0

def hitung_sentence_count(t):
    k = [x.strip() for x in re.split(r'(?<=[.!?])\s+',str(t).strip()) if len(x.strip())>3]
    return max(len(k),1)

def hitung_emoji(t):
    return sum(len(s) for s in EMOJI_PATTERN.findall(str(t)))

def extract_metadata(text_original, rating_value=0.0):
    t = str(text_original)
    jumlah_emoji_val = hitung_emoji(t)
    return {
        'rating'                      : float(rating_value),
        'jumlah_karakter'             : len(t),
        'rasio_huruf_kapital'         : rasio_kapital(t),
        'jumlah_tanda_seru'           : t.count('!'),
        'jumlah_tanda_tanya'          : t.count('?'),
        'jumlah_tanda_titik_beruntun' : len(re.findall(r'\.{3,}',t)),
        'jumlah_kata'                 : len(t.split()),
        'panjang_kata_rata_rata'      : panjang_kata_rata(t),
        'sentence_count'              : hitung_sentence_count(t),
        'jumlah_emoji'                : jumlah_emoji_val,
        'punya_emoji'                 : 1 if jumlah_emoji_val>0 else 0,
    }

NUMERIC_COLS_ORDER = [
    'rating','jumlah_karakter','rasio_huruf_kapital',
    'jumlah_tanda_seru','jumlah_tanda_tanya',
    'jumlah_tanda_titik_beruntun','jumlah_kata',
    'panjang_kata_rata_rata','sentence_count','jumlah_emoji','punya_emoji',
]

# =============================================================================
# TRANSFORM CHAIN
# =============================================================================
def transform_for_prediction(clean_texts, metadata_array,
                              vectorizer, scaler, vt_tfidf, vt_meta,
                              chi2_sel, anova_sel):
    tfidf_matrix = vectorizer.transform(clean_texts)
    meta_scaled  = scaler.transform(metadata_array.astype(np.float64))
    tfidf_vt     = vt_tfidf.transform(tfidf_matrix)
    meta_vt      = vt_meta.transform(meta_scaled)
    tfidf_sel    = chi2_sel.transform(tfidf_vt)
    meta_sel     = anova_sel.transform(meta_vt) if anova_sel is not None else meta_vt
    tfidf_sp = (sp.csr_matrix(tfidf_sel,dtype=np.float32) if not sp.issparse(tfidf_sel)
                else tfidf_sel.astype(np.float32))
    meta_sp  = sp.csr_matrix(meta_sel.astype(np.float32))
    return sp.hstack([tfidf_sp,meta_sp],format='csr') if meta_sp.shape[1]>0 else tfidf_sp

# =============================================================================
# LOAD MODELS
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_models():
    required = [IN_TFIDF_MODEL,IN_NUM_SCALER,IN_VT_TFIDF,IN_VT_META,
                IN_CHI2_SEL,IN_ANOVA_SEL,IN_BEST_MODEL,IN_BEST_CALIB]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        return None, missing
    return (joblib.load(IN_TFIDF_MODEL), joblib.load(IN_NUM_SCALER),
            joblib.load(IN_VT_TFIDF),    joblib.load(IN_VT_META),
            joblib.load(IN_CHI2_SEL),    joblib.load(IN_ANOVA_SEL),
            joblib.load(IN_BEST_MODEL),  joblib.load(IN_BEST_CALIB)), []

# =============================================================================
# PREDICT
# =============================================================================
def predict_single(text_original, rating=0.0, models=None):
    if models is None: return None
    vectorizer,scaler,vt_tfidf,vt_meta,chi2_sel,anova_sel,best_model,best_calib = models
    meta_dict  = extract_metadata(text_original, rating_value=rating)
    meta_arr   = pd.DataFrame([meta_dict])[NUMERIC_COLS_ORDER].fillna(0).astype(np.float32).values
    review_clean = nlp_pipeline(text_original)
    word_count   = len(review_clean.split())
    if not review_clean.strip(): review_clean = '[empty]'
    X_final = transform_for_prediction(
        [review_clean], meta_arr, vectorizer, scaler, vt_tfidf, vt_meta, chi2_sel, anova_sel)
    y_pred = int(best_model.predict(X_final)[0])
    has_proba = hasattr(best_calib,'predict_proba')
    if has_proba:
        y_proba = best_calib.predict_proba(X_final)[0]
        conf_ns,conf_sp,confidence = float(y_proba[0]),float(y_proba[1]),float(max(y_proba))
    else:
        conf_ns=conf_sp=confidence=None
    return {
        'review_original':text_original,'review_clean':review_clean,'word_count':word_count,
        'prediction':'Spoiler' if y_pred==1 else 'Non-Spoiler','prediction_raw':y_pred,
        'confidence':confidence,'conf_non_spoiler':conf_ns,'conf_spoiler':conf_sp,
        'low_confidence':(confidence is not None and confidence<CONF_THRESHOLD),
        'short_review':word_count<MIN_WORDS,'metadata':meta_dict,
    }

def predict_batch(texts, ratings_list, models):
    vectorizer,scaler,vt_tfidf,vt_meta,chi2_sel,anova_sel,best_model,best_calib = models
    has_proba = hasattr(best_calib,'predict_proba')
    meta_rows = [extract_metadata(t,rating_value=r) for t,r in zip(texts,ratings_list)]
    meta_arr  = pd.DataFrame(meta_rows)[NUMERIC_COLS_ORDER].fillna(0).astype(np.float32).values
    clean_texts = [nlp_pipeline(t) or '[empty]' for t in texts]
    word_counts = [len(c.split()) for c in clean_texts]
    X_final = transform_for_prediction(
        clean_texts, meta_arr, vectorizer, scaler, vt_tfidf, vt_meta, chi2_sel, anova_sel)
    y_pred = best_model.predict(X_final)
    if has_proba:
        y_proba = best_calib.predict_proba(X_final)
        conf_ns,conf_sp,confidence = y_proba[:,0].tolist(),y_proba[:,1].tolist(),y_proba.max(axis=1).tolist()
    else:
        conf_ns=conf_sp=confidence=[None]*len(texts)
    LABEL_MAP = {0:'Non-Spoiler',1:'Spoiler'}
    rows = []
    for i,(t,c,wc,pred) in enumerate(zip(texts,clean_texts,word_counts,y_pred)):
        conf = confidence[i]
        rows.append({
            'review_original':t,'review_clean':c,'word_count':wc,
            'prediction':LABEL_MAP.get(int(pred),str(pred)),'prediction_raw':int(pred),
            'confidence':round(float(conf),4) if conf else None,
            'conf_non_spoiler':round(float(conf_ns[i]),4) if conf_ns[i] else None,
            'conf_spoiler':round(float(conf_sp[i]),4) if conf_sp[i] else None,
            'low_confidence':(conf<CONF_THRESHOLD) if conf else False,
            'short_review':wc<MIN_WORDS,
        })
    return rows

# =============================================================================
# CSS
# =============================================================================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap');

:root {
    --bg-base:       #1a2235;
    --bg-surface:    #202c42;
    --bg-card:       #263248;
    --bg-glass:      rgba(255,255,255,0.05);
    --bg-glass-hov:  rgba(255,255,255,0.09);
    --border:        rgba(255,255,255,0.08);
    --border-strong: rgba(255,255,255,0.14);
    --accent-blue:   #4d9ef6;
    --accent-purple: #7c6af7;
    --accent-grad:   linear-gradient(135deg, #4d9ef6 0%, #7c6af7 100%);
    --text-primary:  #f0f4ff;
    --text-secondary:#8fa3c0;
    --text-muted:    #5a7090;
    --spoiler-red:   #f05c6e;
    --spoiler-bg:    rgba(240,92,110,0.12);
    --safe-green:    #3ecf8e;
    --safe-bg:       rgba(62,207,142,0.10);
    --warn-amber:    #f0b429;
    --warn-bg:       rgba(240,180,41,0.12);
    --radius-sm:     8px;
    --radius-md:     14px;
    --radius-lg:     20px;
    --radius-xl:     28px;
    --shadow-card:   0 4px 24px rgba(0,0,0,0.35);
    --shadow-glow-b: 0 0 24px rgba(77,158,246,0.25);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'DM Sans', sans-serif !important;
    background: var(--bg-base) !important;
    color: var(--text-primary) !important;
}

/* HIDE CHROME */
#MainMenu, footer, header,
[data-testid="stSidebar"],
[data-testid="collapsedControl"] { display: none !important; }

.stApp {
    background: var(--bg-base) !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(77,158,246,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(124,106,247,0.10) 0%, transparent 55%) !important;
    min-height: 100vh;
}

.block-container {
    max-width: 1160px !important;
    padding: 0 1.6rem 5rem 1.6rem !important;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-xl) !important;
    padding: 5px !important;
    gap: 4px !important;
    display: inline-flex !important;
    width: auto !important;
    backdrop-filter: blur(12px);
    margin-bottom: 2rem;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    border: none !important;
    border-radius: var(--radius-lg) !important;
    padding: 0.52rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent-grad) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 12px rgba(77,158,246,0.4) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 0 !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }

/* TEXTAREA */
.stTextArea label { display: none !important; }
.stTextArea textarea {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.75 !important;
    resize: vertical !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    padding: 1rem 1.1rem !important;
}
.stTextArea textarea:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px rgba(77,158,246,0.15) !important;
    outline: none !important;
}
.stTextArea textarea::placeholder {
    color: var(--text-muted) !important;
    font-style: italic !important;
}

/* NUMBER INPUT */
.stNumberInput input {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
.stNumberInput input:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px rgba(77,158,246,0.15) !important;
}

/* PRIMARY BUTTON */
.stButton > button {
    background: var(--accent-grad) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    padding: 0.72rem 2rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px !important;
    width: 100%;
    box-shadow: 0 4px 16px rgba(77,158,246,0.35) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(77,158,246,0.50) !important;
}
.stButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled {
    background: var(--bg-glass) !important;
    color: var(--text-muted) !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
}

/* DOWNLOAD BUTTON */
.stDownloadButton > button {
    background: var(--bg-glass) !important;
    color: var(--accent-blue) !important;
    border: 1.5px solid var(--accent-blue) !important;
    border-radius: var(--radius-md) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    width: 100%;
    transition: background 0.15s, box-shadow 0.15s !important;
    box-shadow: none !important;
}
.stDownloadButton > button:hover {
    background: rgba(77,158,246,0.15) !important;
    box-shadow: 0 0 16px rgba(77,158,246,0.30) !important;
    transform: none !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] > div {
    background: var(--bg-card) !important;
    border: 1.5px dashed var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"] > div:hover {
    border-color: var(--accent-blue) !important;
}

/* SELECTBOX */
.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.84rem !important;
}

/* EXPANDER */
.streamlit-expanderHeader {
    background: var(--bg-glass) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    border: 1px solid var(--border) !important;
    backdrop-filter: blur(8px) !important;
}
.streamlit-expanderContent {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius-sm) var(--radius-sm) !important;
}

/* DATAFRAME */
.stDataFrame { border: 1px solid var(--border) !important; border-radius: var(--radius-md) !important; overflow: hidden !important; }
.stDataFrame th {
    background: var(--bg-surface) !important;
    color: var(--text-secondary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}
.stDataFrame td {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.80rem !important;
}

/* PROGRESS */
.stProgress > div > div {
    background: var(--accent-grad) !important;
    border-radius: 4px !important;
}
.stProgress > div {
    background: var(--bg-glass) !important;
    border-radius: 4px !important;
    border: 1px solid var(--border) !important;
}

/* ALERT */
.stAlert {
    border-radius: var(--radius-md) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background: rgba(240,180,41,0.10) !important;
    border-color: rgba(240,180,41,0.30) !important;
    color: var(--warn-amber) !important;
}

/* SPINNER */
.stSpinner > div { border-top-color: var(--accent-blue) !important; }

/* SCROLLBAR */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-surface); }
::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* LABEL OVERRIDE */
label, .stNumberInput label, .stSelectbox label {
    color: var(--text-secondary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
}

/* ANIMATIONS */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
@keyframes slideIn {
    from { opacity: 0; transform: translateX(-8px); }
    to   { opacity: 1; transform: translateX(0); }
}

.anim-fade-up  { animation: fadeInUp  0.35s ease both; }
.anim-fade     { animation: fadeIn    0.25s ease both; }
.anim-slide-in { animation: slideIn   0.30s ease both; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD MODELS (run once)
# =============================================================================
models_tuple, missing_files = load_models()
models_ready = models_tuple is not None

# =============================================================================
# HEADER
# =============================================================================
st.markdown("""<div style="display:flex;justify-content:space-between;align-items:center;padding:1.6rem 0 1.8rem 0;border-bottom:1px solid rgba(255,255,255,0.07);margin-bottom:2.2rem;">
    <div style="display:flex;align-items:center;gap:14px;">
        <div style="width:38px;height:38px;background:linear-gradient(135deg,#4d9ef6,#7c6af7);border-radius:10px;display:flex;align-items:center;justify-content:center;box-shadow:0 4px 16px rgba(77,158,246,0.45);">
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1rem;font-weight:800;color:#fff;letter-spacing:-0.5px;">SC</span>
        </div>
        <div>
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.25rem;font-weight:800;color:#f0f4ff;letter-spacing:-0.3px;">SpoilerCheck</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if not models_ready:
    names = [os.path.basename(p) for p in missing_files]
    st.warning(
        "**Model artifacts tidak ditemukan** — letakkan file berikut di folder `models/`: "
        + ", ".join(f"`{n}`" for n in names)
        + ". Jalankan pipeline training terlebih dahulu."
    )

# =============================================================================
# TABS
# =============================================================================
tab1, tab2, tab3 = st.tabs(["Single Review", "Batch CSV", "Model Info"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SINGLE REVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:

    # ── Hero banner FULL WIDTH ─────────────────────────────────────────────
    st.markdown("""<div class="anim-fade" style="margin-bottom:2rem;border-radius:18px;overflow:hidden;">
    <div style="background:linear-gradient(135deg,#1a2a4a 0%,#0d1b35 100%);border-radius:18px;padding:2rem 2.2rem;position:relative;overflow:hidden;min-height:140px;border:1px solid rgba(77,158,246,0.20);width:100%;box-sizing:border-box;">
        <div style="position:absolute;top:-30px;right:-30px;width:220px;height:220px;background:radial-gradient(circle,rgba(77,158,246,0.20) 0%,transparent 70%);border-radius:50%;pointer-events:none;"></div>
        <div style="position:absolute;bottom:-40px;right:15%;width:180px;height:180px;background:radial-gradient(circle,rgba(124,106,247,0.15) 0%,transparent 70%);border-radius:50%;pointer-events:none;"></div>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.65rem;font-weight:700;color:#6db8ff;text-transform:uppercase;letter-spacing:1.5px;margin:0 0 0.5rem 0;">Klasifikasi Review Film</p>
        <h2 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;font-weight:800;color:#f0f4ff;margin:0 0 0.7rem 0;line-height:1.2;letter-spacing:-0.5px;">Spoiler atau Non-Spoiler?</h2>
        <p style="font-family:'DM Sans',sans-serif;font-size:0.88rem;color:#c0d0e8;margin:0;line-height:1.65;max-width:620px;">Tempel review Letterboxd kamu dan biarkan AI yang memutuskan. Model SVM LinearSVC berbasis TF-IDF N-Gram dilatih khusus untuk review film Bahasa Indonesia.</p>
    </div>
</div>
""", unsafe_allow_html=True)

    col_in, col_out = st.columns([1.05, 1], gap="large")

    with col_in:
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.55rem 0;">Tulis atau Tempel Review</p>
""", unsafe_allow_html=True)

        user_text = st.text_area(
            "review",
            height=185,
            placeholder=(
                "Ketik review film kamu di sini — spoiler atau bukan, "
                "biarkan model yang memutuskan...\n\n"
                "Contoh: \"Film ini bagus banget aktingnya, "
                "tapi ending-nya terlalu mudah ditebak.\""
            ),
            label_visibility="collapsed",
            key="s_input",
        )

        col_r, col_b = st.columns([1, 2.2])
        with col_r:
            st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0.6rem 0 0.45rem 0;">Rating (0–10)</p>
""", unsafe_allow_html=True)
            user_rating = st.number_input(
                "Rating", min_value=0.0, max_value=10.0, value=0.0, step=0.5,
                format="%.1f", label_visibility="collapsed", key="s_rating",
            )
        with col_b:
            st.markdown('<div style="margin-top:1.85rem"></div>', unsafe_allow_html=True)
            run_btn = st.button(
                "Classify Review",
                disabled=not models_ready,
                key="s_btn",
                use_container_width=True,
            )

    with col_out:
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.55rem 0;">Hasil Analisis</p>
""", unsafe_allow_html=True)

        if run_btn and user_text.strip():
            with st.spinner("Menganalisis review..."):
                result = predict_single(user_text, rating=user_rating, models=models_tuple)

            if result:
                pred     = result['prediction']
                conf     = result['confidence']
                conf_sp  = result['conf_spoiler']
                conf_ns  = result['conf_non_spoiler']
                lc       = result['low_confidence']
                sr       = result['short_review']
                wc       = result['word_count']
                clean    = result['review_clean']

                is_spoiler = pred == 'Spoiler'

                if is_spoiler:
                    verdict_grad  = "linear-gradient(135deg,rgba(240,92,110,0.18) 0%,rgba(200,50,80,0.10) 100%)"
                    verdict_border= "rgba(240,92,110,0.35)"
                    verdict_color = "#f05c6e"
                    verdict_badge_bg = "rgba(240,92,110,0.20)"
                else:
                    verdict_grad  = "linear-gradient(135deg,rgba(62,207,142,0.14) 0%,rgba(40,160,110,0.08) 100%)"
                    verdict_border= "rgba(62,207,142,0.30)"
                    verdict_color = "#3ecf8e"
                    verdict_badge_bg = "rgba(62,207,142,0.15)"

                sp_pct   = round((conf_sp or 0)*100, 1)
                ns_pct   = round((conf_ns or 0)*100, 1)
                conf_pct = f"{conf:.1%}" if conf else "N/A"

                # ── Pre-build badge HTML sebagai variabel Python
                # (JANGAN inline f-string conditional di dalam HTML — menyebabkan raw HTML tampil)
                _badge_lc  = (
                    "<span style=\"font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;"
                    "font-weight:600;padding:3px 10px;background:rgba(240,180,41,0.15);"
                    "border:1px solid rgba(240,180,41,0.35);border-radius:20px;color:#f0b429;\">"
                    "Low Confidence</span>"
                ) if lc else ""

                _badge_sr  = (
                    "<span style=\"font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;"
                    "font-weight:600;padding:3px 10px;background:rgba(240,180,41,0.15);"
                    "border:1px solid rgba(240,180,41,0.35);border-radius:20px;color:#f0b429;\">"
                    "Review Pendek</span>"
                ) if sr else ""

                _badge_ok  = (
                    "<span style=\"font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;"
                    "font-weight:600;padding:3px 10px;background:rgba(62,207,142,0.12);"
                    "border:1px solid rgba(62,207,142,0.30);border-radius:20px;color:#3ecf8e;\">"
                    "Kepercayaan OK</span>"
                ) if (not lc and not sr) else ""

                _badge_wc  = (
                    f"<span style=\"font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;"
                    f"font-weight:600;padding:3px 10px;background:rgba(255,255,255,0.06);"
                    f"border:1px solid rgba(255,255,255,0.12);border-radius:20px;color:#c0d0e8;\">"
                    f"{wc} token</span>"
                )

                _badges = _badge_lc + _badge_sr + _badge_ok + _badge_wc

                st.markdown(f"""<div class="anim-fade-up" style="background:{verdict_grad};border:1.5px solid {verdict_border};border-radius:18px;padding:1.6rem 1.7rem;backdrop-filter:blur(10px);">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.3rem;">
        <div>
            <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:{verdict_color};text-transform:uppercase;letter-spacing:1.2px;margin:0 0 0.35rem 0;">Hasil Deteksi</p>
            <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;font-weight:800;color:{verdict_color};margin:0;letter-spacing:-0.8px;text-shadow:0 0 30px {verdict_color}55;">{pred}</p>
        </div>
        <div style="background:{verdict_badge_bg};border:1px solid {verdict_border};border-radius:12px;padding:0.6rem 1rem;text-align:center;min-width:72px;">
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.58rem;color:{verdict_color};font-weight:600;text-transform:uppercase;letter-spacing:0.8px;">Confidence</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.3rem;font-weight:800;color:#f0f4ff;margin-top:2px;">{conf_pct}</div>
        </div>
    </div>
    <div style="margin-bottom:0.55rem;">
        <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:600;color:#c0d0e8;">Spoiler</span>
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#f0f4ff;">{sp_pct}%</span>
        </div>
        <div style="height:6px;background:rgba(255,255,255,0.08);border-radius:3px;overflow:hidden;">
            <div style="height:100%;width:{sp_pct}%;background:#f05c6e;border-radius:3px;box-shadow:0 0 8px rgba(240,92,110,0.5);"></div>
        </div>
    </div>
    <div style="margin-bottom:1.2rem;">
        <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:600;color:#c0d0e8;">Non-Spoiler</span>
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#f0f4ff;">{ns_pct}%</span>
        </div>
        <div style="height:6px;background:rgba(255,255,255,0.08);border-radius:3px;overflow:hidden;">
            <div style="height:100%;width:{ns_pct}%;background:#3ecf8e;border-radius:3px;box-shadow:0 0 8px rgba(62,207,142,0.4);"></div>
        </div>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">{_badges}</div>
</div>
""", unsafe_allow_html=True)

                st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
                st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.45rem 0;">Setelah NLP Pipeline</p>
""", unsafe_allow_html=True)
                st.markdown(f"""<div style="background:rgba(77,158,246,0.07);border:1px solid rgba(77,158,246,0.18);border-radius:12px;padding:0.85rem 1.1rem;font-family:'DM Sans',monospace;font-size:0.80rem;color:#7dc4ff;line-height:1.7;word-break:break-word;">{clean}</div>
""", unsafe_allow_html=True)

                st.markdown("<div style='margin-top:0.8rem'></div>", unsafe_allow_html=True)
                with st.expander("Detail Metadata Fitur"):
                    meta = result['metadata']
                    rows_meta = [
                        ("Jumlah Karakter",        meta['jumlah_karakter']),
                        ("Rasio Huruf Kapital",     f"{meta['rasio_huruf_kapital']:.3f}"),
                        ("Tanda Seru (!)",          meta['jumlah_tanda_seru']),
                        ("Tanda Tanya (?)",         meta['jumlah_tanda_tanya']),
                        ("Titik Beruntun",          meta['jumlah_tanda_titik_beruntun']),
                        ("Jumlah Kata (asli)",      meta['jumlah_kata']),
                        ("Rata-rata Panjang Kata",  f"{meta['panjang_kata_rata_rata']:.2f}"),
                        ("Jumlah Kalimat",          meta['sentence_count']),
                        ("Jumlah Emoji",            meta['jumlah_emoji']),
                        ("Ada Emoji",               "Ya" if meta['punya_emoji'] else "Tidak"),
                        ("Rating Input",            f"{meta['rating']:.1f}"),
                        ("Token Setelah NLP",       wc),
                    ]
                    for k, v in rows_meta:
                        st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0.2rem;border-bottom:1px solid rgba(255,255,255,0.06);font-size:0.80rem;">
    <span style="font-family:'Plus Jakarta Sans',sans-serif;color:#9db8d8;font-size:0.74rem;">{k}</span>
    <span style="font-family:'DM Sans',sans-serif;color:#f0f4ff;font-weight:600;">{v}</span>
</div>
""", unsafe_allow_html=True)

        elif run_btn and not user_text.strip():
            st.warning("Masukkan teks review terlebih dahulu.")
        else:
            st.markdown("""<div style="background:rgba(255,255,255,0.03);border:1.5px dashed rgba(255,255,255,0.10);border-radius:18px;padding:3.5rem 1.5rem;text-align:center;min-height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;">
    <div style="width:48px;height:48px;background:rgba(77,158,246,0.10);border:1px solid rgba(77,158,246,0.20);border-radius:14px;margin:0 auto 1rem auto;display:flex;align-items:center;justify-content:center;">
        <div style="width:20px;height:3px;background:rgba(77,158,246,0.5);border-radius:2px;"></div>
    </div>
    <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.82rem;font-weight:600;color:#5a7090;margin:0 0 0.4rem 0;">Belum Ada Hasil</p>
    <p style="font-family:'DM Sans',sans-serif;font-size:0.75rem;color:#3a5070;margin:0;line-height:1.6;">Tulis review dan klik Classify Review</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH CSV
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:

    st.markdown("""<div style="background:rgba(77,158,246,0.07);border:1px solid rgba(77,158,246,0.20);border-radius:16px;padding:1.4rem 1.6rem;margin-bottom:1.8rem;">
    <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#4d9ef6;text-transform:uppercase;letter-spacing:1.2px;margin:0 0 0.6rem 0;">Format CSV yang Diperlukan</p>
    <p style="font-family:'DM Sans',sans-serif;font-size:0.88rem;color:#c0d0e8;margin:0 0 0.9rem 0;line-height:1.7;">
        Kolom wajib:
        <code style="background:rgba(77,158,246,0.15);padding:2px 7px;border-radius:5px;font-size:0.82rem;color:#4d9ef6;">review_text</code>
        &nbsp;·&nbsp;
        Kolom opsional:
        <code style="background:rgba(77,158,246,0.15);padding:2px 7px;border-radius:5px;font-size:0.82rem;color:#4d9ef6;">rating</code>
        (skala Letterboxd 0.5–10.0)
    </p>
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:0.75rem 1.1rem;font-family:'DM Sans',monospace;font-size:0.76rem;color:#7a9abf;line-height:2;">
        <span style="color:#f0f4ff;">review_text</span>,<span style="color:#f0f4ff;">rating</span><br>
        <span style="color:#3ecf8e;">"Film ini bagus banget aktingnya keren",</span><span style="color:#8fa3c0;">8.0</span><br>
        <span style="color:#f05c6e;">"Ternyata pelakunya ayah si tokoh utama sendiri",</span><span style="color:#8fa3c0;">7.5</span><br>
        <span style="color:#3ecf8e;">"Biasa aja sih kurang greget menurut saya",</span>
    </div>
</div>
""", unsafe_allow_html=True)

    col_dl, col_ul = st.columns([1, 2], gap="large")

    with col_dl:
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.5rem 0;">Template</p>
<p style="font-family:'DM Sans',sans-serif;font-size:0.84rem;color:#c0d0e8;margin:0 0 0.9rem 0;line-height:1.65;">
  Unduh template CSV dengan 8 review contoh — campuran spoiler dan non-spoiler.
</p>
""", unsafe_allow_html=True)
        tpl = pd.DataFrame({
            "review_text":[
                "Film ini bagus banget! Aktingnya keren, sinematografinya mantap. Wajib nonton buat yang suka horor.",
                "Salah satu film Indonesia terbaik yang pernah saya tonton. Ceritanya engaging dari awal sampai akhir.",
                "Biasa aja sih. Terlalu banyak jump scare tapi nggak ada yang bener-bener bikin takut.",
                "Ternyata pelakunya adalah ayah kandung si tokoh utama sendiri. Plot twist-nya bikin syok.",
                "Endingnya sedih banget, si tokoh utama akhirnya mati demi menyelamatkan keluarganya.",
                "Di adegan terakhir terungkap bahwa hantu itu ternyata arwah anak kecil yang terbunuh 20 tahun lalu.",
                "Visualnya keren banget! Scoring musiknya juga pas. Tapi plotnya agak klise, udah ketebak dari awal.",
                "Lumayan buat nemenin weekend. Jangan ekspektasi terlalu tinggi.",
            ],
            "rating":[8.0,9.0,5.0,7.5,8.5,6.0,7.0,6.5],
        })
        st.download_button(
            "Download Template CSV",
            data=tpl.to_csv(index=False,encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="template_spoiler_review.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_ul:
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.5rem 0;">Upload File</p>
""", unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV", type=["csv"],
                                    label_visibility="collapsed", key="b_upload")

    if uploaded:
        try:
            df_up = pd.read_csv(uploaded, encoding="utf-8-sig")
        except Exception:
            try:
                uploaded.seek(0)
                df_up = pd.read_csv(uploaded, encoding="utf-8")
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")
                df_up = None

        if df_up is not None:
            if "review_text" not in df_up.columns:
                st.error(f"Kolom 'review_text' tidak ditemukan. Kolom tersedia: {list(df_up.columns)}")
            else:
                has_rating = "rating" in df_up.columns
                n_rows = len(df_up)

                st.markdown(f"""<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:0.6rem 1.1rem;margin:0.8rem 0;display:flex;gap:1rem;align-items:center;font-family:'Plus Jakarta Sans',sans-serif;font-size:0.76rem;color:#9db8d8;">
    <span><b style="color:#f0f4ff;">{n_rows}</b> baris ditemukan</span>
    <span style="color:#3a5070;">·</span>
    <span>Kolom rating {'ditemukan' if has_rating else 'tidak ada (default 0.0)'}</span>
</div>
""", unsafe_allow_html=True)

                if st.button(
                    f"Classify {n_rows} Reviews",
                    disabled=not models_ready,
                    use_container_width=True, key="b_btn"
                ):
                    texts       = df_up["review_text"].fillna("").tolist()
                    ratings_lst = df_up["rating"].fillna(0.0).tolist() if has_rating else [0.0]*n_rows
                    pb = st.progress(0, text="Memproses...")
                    with st.spinner(f"Memproses {n_rows} review..."):
                        rows = predict_batch(texts, ratings_lst, models_tuple)
                    pb.progress(100, text="Selesai")
                    time.sleep(0.4)
                    pb.empty()

                    if rows:
                        df_res = pd.DataFrame(rows)
                        df_res.insert(0,"id",range(1,len(df_res)+1))

                        n_sp  = int((df_res["prediction"]=="Spoiler").sum())
                        n_ns  = int((df_res["prediction"]=="Non-Spoiler").sum())
                        n_lc  = int(df_res["low_confidence"].sum())
                        n_sh  = int(df_res["short_review"].sum())
                        avg_c = df_res["confidence"].dropna().mean()

                        st.markdown(f"""<div class="anim-fade-up" style="display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:1.6rem 0 1.6rem 0;">
    <div style="background:rgba(240,92,110,0.12);border:1px solid rgba(240,92,110,0.25);border-radius:14px;padding:1rem 1.1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.7rem;font-weight:800;color:#f05c6e;margin:0;line-height:1;">{n_sp}</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:700;color:#f05c6e;margin:5px 0 0;letter-spacing:0.8px;text-transform:uppercase;">Spoiler</p>
    </div>
    <div style="background:rgba(62,207,142,0.10);border:1px solid rgba(62,207,142,0.25);border-radius:14px;padding:1rem 1.1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.7rem;font-weight:800;color:#3ecf8e;margin:0;line-height:1;">{n_ns}</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:700;color:#3ecf8e;margin:5px 0 0;letter-spacing:0.8px;text-transform:uppercase;">Non-Spoiler</p>
    </div>
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:1rem 1.1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.7rem;font-weight:800;color:#f0f4ff;margin:0;line-height:1;">{avg_c:.0%}</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:700;color:#8fa3c0;margin:5px 0 0;letter-spacing:0.8px;text-transform:uppercase;">Avg Conf</p>
    </div>
    <div style="background:rgba(240,180,41,0.10);border:1px solid rgba(240,180,41,0.25);border-radius:14px;padding:1rem 1.1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.7rem;font-weight:800;color:#f0b429;margin:0;line-height:1;">{n_lc}</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:700;color:#f0b429;margin:5px 0 0;letter-spacing:0.8px;text-transform:uppercase;">Low Conf</p>
    </div>
    <div style="background:rgba(77,158,246,0.08);border:1px solid rgba(77,158,246,0.20);border-radius:14px;padding:1rem 1.1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.7rem;font-weight:800;color:#4d9ef6;margin:0;line-height:1;">{n_rows}</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:700;color:#4d9ef6;margin:5px 0 0;letter-spacing:0.8px;text-transform:uppercase;">Total</p>
    </div>
</div>
""", unsafe_allow_html=True)

                        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.5rem 0;">Hasil Prediksi</p>
""", unsafe_allow_html=True)
                        st.dataframe(
                            df_res[["id","review_original","review_clean","prediction",
                                    "confidence","conf_spoiler","conf_non_spoiler",
                                    "low_confidence","short_review"]],
                            use_container_width=True, height=340,
                        )

                        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
                        st.download_button(
                            "Download Hasil CSV",
                            data=df_res.to_csv(index=False,encoding="utf-8-sig").encode("utf-8-sig"),
                            file_name="spoiler_predictions.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INFO (REVISED: hanya data relevan)
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:

    st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)

    # ── Hasil Evaluasi Final (Test Set) ─────────────────────────────────────
    st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.8rem 0;">Hasil Evaluasi Final — Test Set (400 sampel)</p>
""", unsafe_allow_html=True)

    st.markdown("""<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:1.2rem;">
    <div style="background:linear-gradient(135deg,rgba(77,158,246,0.18),rgba(124,106,247,0.12));border:1.5px solid rgba(77,158,246,0.35);border-radius:16px;padding:1.2rem 1.4rem;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;font-weight:800;color:#f0f4ff;margin:0;line-height:1;">80.80%</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#4d9ef6;margin:6px 0 0;letter-spacing:0.8px;text-transform:uppercase;">F1-Macro · Metrik Utama</p>
    </div>
    <div style="background:rgba(240,92,110,0.12);border:1px solid rgba(240,92,110,0.30);border-radius:16px;padding:1.2rem 1.4rem;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;font-weight:800;color:#f05c6e;margin:0;line-height:1;">64.15%</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#f05c6e;margin:6px 0 0;letter-spacing:0.8px;text-transform:uppercase;">F1-Spoiler · Kelas Target</p>
    </div>
    <div style="background:rgba(62,207,142,0.10);border:1px solid rgba(62,207,142,0.28);border-radius:16px;padding:1.2rem 1.4rem;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;font-weight:800;color:#3ecf8e;margin:0;line-height:1;">97.46%</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#3ecf8e;margin:6px 0 0;letter-spacing:0.8px;text-transform:uppercase;">F1-Non-Spoiler</p>
    </div>
</div>
<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:2.4rem;">
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:1rem 1.2rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.5rem;font-weight:800;color:#f0f4ff;margin:0;">58.62%</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:600;color:#8fa3c0;margin:5px 0 0;text-transform:uppercase;letter-spacing:0.6px;">Recall-Spoiler</p>
    </div>
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:1rem 1.2rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.5rem;font-weight:800;color:#f0f4ff;margin:0;">70.83%</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:600;color:#8fa3c0;margin:5px 0 0;text-transform:uppercase;letter-spacing:0.6px;">Precision-Spoiler</p>
    </div>
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:1rem 1.2rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.5rem;font-weight:800;color:#f0f4ff;margin:0;">0.6195</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:600;color:#8fa3c0;margin:5px 0 0;text-transform:uppercase;letter-spacing:0.6px;">MCC</p>
    </div>
    <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:1rem 1.2rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.5rem;font-weight:800;color:#f0f4ff;margin:0;">0.8608</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.60rem;font-weight:600;color:#8fa3c0;margin:5px 0 0;text-transform:uppercase;letter-spacing:0.6px;">ROC-AUC</p>
    </div>
</div>
""", unsafe_allow_html=True)

    # ── Confusion Matrix ─────────────────────────────────────────────────────
    st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.7rem 0;">Confusion Matrix — Test Set</p>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;max-width:360px;margin-bottom:2.4rem;">
    <div style="background:rgba(62,207,142,0.15);border:1px solid rgba(62,207,142,0.30);border-radius:12px;padding:1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;font-weight:800;color:#3ecf8e;margin:0;">364</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#3ecf8e;margin:4px 0 0;">TN — Benar Non-Spoiler</p>
    </div>
    <div style="background:rgba(240,92,110,0.12);border:1px solid rgba(240,92,110,0.28);border-radius:12px;padding:1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;font-weight:800;color:#f05c6e;margin:0;">7</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#f05c6e;margin:4px 0 0;">FP — Salah Spoiler</p>
    </div>
    <div style="background:rgba(240,92,110,0.12);border:1px solid rgba(240,92,110,0.28);border-radius:12px;padding:1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;font-weight:800;color:#f05c6e;margin:0;">12</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#f05c6e;margin:4px 0 0;">FN — Spoiler Lolos</p>
    </div>
    <div style="background:rgba(62,207,142,0.15);border:1px solid rgba(62,207,142,0.30);border-radius:12px;padding:1rem;text-align:center;">
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;font-weight:800;color:#3ecf8e;margin:0;">17</p>
        <p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:700;color:#3ecf8e;margin:4px 0 0;">TP — Benar Spoiler</p>
    </div>
</div>
""", unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        # Konfigurasi Model
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">Konfigurasi Model</p>
""", unsafe_allow_html=True)
        cfg = [
            ("Algoritma",        "LinearSVC"),
            ("Best C",           "10 (dari grid [0.01, 0.1, 1, 10, 100])"),
            ("class_weight",     "balanced"),
            ("CV Tuning",        "StratifiedKFold-5, f1_macro"),
            ("CV F1-Macro",      "95.97% (pada train)"),
            ("Probability",      "CalibratedClassifierCV (sigmoid)"),
        ]
        for k, v in cfg:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:0.55rem 0;border-bottom:1px solid rgba(255,255,255,0.06);">
    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.74rem;color:#9db8d8;">{k}</span>
    <span style="font-family:'DM Sans',sans-serif;font-size:0.78rem;color:#f0f4ff;font-weight:600;text-align:right;max-width:60%;">{v}</span>
</div>
""", unsafe_allow_html=True)

        # Top Fitur Spoiler
        st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">Top Fitur — Indikator Spoiler (koef. positif)</p>
""", unsafe_allow_html=True)
        top_spoiler = [
            ("+9.43", "plot twist"),
            ("+9.32", "spoiler"),
            ("+6.37", "bingung pas"),
            ("+6.37", "arwah"),
            ("+5.75", "meninggal"),
            ("+5.54", "mati"),
        ]
        for coef, feat in top_spoiler:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:0.45rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">
    <span style="font-family:'DM Sans',monospace;font-size:0.80rem;color:#f0f4ff;">"{feat}"</span>
    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#f05c6e;">{coef}</span>
</div>
""", unsafe_allow_html=True)

        # Top Fitur Non-Spoiler
        st.markdown("<div style='margin-top:1.2rem'></div>", unsafe_allow_html=True)
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">Top Fitur — Indikator Non-Spoiler (koef. negatif)</p>
""", unsafe_allow_html=True)
        top_nonspoiler = [
            ("-3.60", "visualnya"),
            ("-2.58", "akting"),
            ("-2.36", "plotnya"),
            ("-2.00", "cakep"),
            ("-1.95", "imperfect"),
            ("-1.90", "bergenre"),
        ]
        for coef, feat in top_nonspoiler:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:0.45rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">
    <span style="font-family:'DM Sans',monospace;font-size:0.80rem;color:#f0f4ff;">"{feat}"</span>
    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.72rem;font-weight:700;color:#3ecf8e;">{coef}</span>
</div>
""", unsafe_allow_html=True)

    with col_b:
        # Feature Engineering
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">Feature Engineering</p>
""", unsafe_allow_html=True)
        feat = [
            ("Vectorizer",          "TfidfVectorizer (1,2)-gram"),
            ("max_features",        "15.000 → seleksi Chi2 k=1.000"),
            ("Fitur Metadata ANOVA","8 dari 11 (3 dibuang: rating, tanda_tanya, titik_beruntun)"),
            ("Total fitur final",   "1.008 (1.000 TF-IDF + 8 Metadata)"),
            ("Reduksi fitur",       "15.011 → 1.008 (93.3%)"),
        ]
        for k, v in feat:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:flex-start;padding:0.55rem 0;border-bottom:1px solid rgba(255,255,255,0.06);gap:12px;">
    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.74rem;color:#9db8d8;flex-shrink:0;">{k}</span>
    <span style="font-family:'DM Sans',sans-serif;font-size:0.78rem;color:#f0f4ff;font-weight:600;text-align:right;">{v}</span>
</div>
""", unsafe_allow_html=True)

        # 8 Fitur Metadata Terpilih (ANOVA)
        st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">8 Fitur Metadata Terpilih (ANOVA f_classif)</p>
""", unsafe_allow_html=True)
        meta_selected = [
            ("panjang_kata_rata_rata",  "F=1265.99", "Terkuat"),
            ("punya_emoji",             "F=147.51",  "Sangat kuat"),
            ("rasio_huruf_kapital",     "F=146.50",  "Sangat kuat"),
            ("jumlah_karakter",         "F=141.60",  "Sangat kuat"),
            ("jumlah_kata",             "F=109.08",  "Sangat kuat"),
            ("jumlah_emoji",            "F=33.73",   "Moderat"),
            ("sentence_count",          "F=30.09",   "Moderat"),
            ("jumlah_tanda_seru",       "F=16.45",   "Moderat"),
        ]
        for name, fscore, label in meta_selected:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;padding:0.42rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">
    <span style="font-family:'DM Sans',monospace;font-size:0.76rem;color:#f0f4ff;">{name}</span>
    <div style="display:flex;gap:8px;align-items:center;">
        <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;color:#4d9ef6;font-weight:600;">{fscore}</span>
    </div>
</div>
""", unsafe_allow_html=True)

        # Keputusan Teknis
        st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
        st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.6rem 0;">Keputusan Teknis Kunci</p>
""", unsafe_allow_html=True)
        for title, body in [
            ("Mengapa TF-IDF, bukan BERT?",
             "TF-IDF + LinearSVC lebih ringan dan deployable tanpa GPU. Untuk binary classification review pendek Bahasa Indonesia, menghasilkan Val F1-Macro 80.80%."),
            ("Mengapa tanpa Stemming?",
             "Sastrawi error rate ~15-20% pada teks informal. Bentuk berimbuhan membawa sinyal spoiler kuat: 'terbunuh' ≠ 'bunuh'. Reduksi vocabulary ditangani min_df di TF-IDF."),
            ("Mengapa LinearSVC, bukan SVC RBF?",
             "TF-IDF menghasilkan sparse matrix berdimensi tinggi. LinearSVC jauh lebih efisien secara komputasi dan memori pada data sparse."),
        ]:
            with st.expander(title):
                st.markdown(f"""<p style="font-family:'DM Sans',sans-serif;font-size:0.84rem;color:#c0d0e8;line-height:1.75;padding:0.4rem 0;margin:0;">{body}</p>
""", unsafe_allow_html=True)

    # ── Pipeline Steps ───────────────────────────────────────────────────────
    st.markdown("<div style='margin-top:2rem'></div>", unsafe_allow_html=True)
    st.markdown("""<p style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:700;color:#8fa3c0;text-transform:uppercase;letter-spacing:1px;margin:0 0 0.8rem 0;">Pipeline Lengkap</p>
""", unsafe_allow_html=True)

    steps = [
        ("01", "Data Sanity",        "DataSanity.py",
         "Structural cleaning + ensemble spoiler relabeling: Keyword + Heuristic + LLM Gemma batch 5. Input: 12.194 baris raw Letterboxd."),
        ("02", "NLP Preprocessing",  "NLPPreprocessing.py",
         "Normalisasi huruf berulang & slang, noise cleaning, case fold, tokenisasi, stopword removal. SPOILER_KEYWORDS diprotect dari removal."),
        ("03", "Data Splitting",     "DataSplitting.py",
         "Stratified 80/10/10 · random_state=42. Augmentasi HANYA pada train set."),
        ("04", "Data Augmentasi",    "DataAugmentasi.py",
         "SMOTE + paraphrase (IndoT5) + BERT fill-mask pada train only. Menyeimbangkan distribusi kelas spoiler:non-spoiler."),
        ("05", "Ekstraksi TF-IDF",   "EkstraksiTFIDFNGRAM.py",
         "TF-IDF (1,2)-gram, max_features=15k, StandardScaler metadata. fit_transform train, transform saja val/test."),
        ("06", "Seleksi Fitur",      "TFIDF-NGRAMSelection.py",
         "VarianceThreshold → Chi2 k=1.000 (TF-IDF) + ANOVA k=8 (Metadata) = 1.008 fitur final. Reduksi 93.3%."),
        ("07", "Modeling SVM",       "SVM-TFIDF.py",
         "LinearSVC C=10 (best) via GridSearchCV. CalibratedClassifierCV untuk probability. Simpan 8 artifact .joblib."),
        ("08", "Evaluasi Final",     "Evaluasi.py",
         "Test set (400 sampel, 29 spoiler, 371 non-spoiler): F1-Macro=80.80%, F1-Spoiler=64.15%, MCC=0.62, ROC-AUC=0.86."),
        ("09", "Deployment",         "app_spoiler.py",
         "Streamlit app. 8-step transform chain identik dengan predict.py. Single review + Batch CSV prediction."),
    ]
    for num, title, fname, desc in steps:
        st.markdown(f"""<div style="display:flex;gap:16px;align-items:flex-start;padding:0.9rem 1rem;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:12px;margin-bottom:6px;">
    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.68rem;font-weight:800;color:#4d9ef6;background:rgba(77,158,246,0.12);border:1px solid rgba(77,158,246,0.22);border-radius:8px;padding:3px 8px;flex-shrink:0;margin-top:1px;letter-spacing:0.5px;">{num}</span>
    <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;">
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.88rem;font-weight:700;color:#f0f4ff;">{title}</span>
            <span style="font-family:'DM Sans',monospace;font-size:0.68rem;color:#5a7890;flex-shrink:0;">{fname}</span>
        </div>
        <p style="font-family:'DM Sans',sans-serif;font-size:0.76rem;color:#7a9abf;margin:4px 0 0;line-height:1.55;">{desc}</p>
    </div>
</div>
""", unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""<div style="margin-top:3rem;padding-top:1.5rem;border-top:1px solid rgba(255,255,255,0.07);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
    <div style="display:flex;align-items:center;gap:10px;">
        <div style="width:28px;height:28px;background:linear-gradient(135deg,#4d9ef6,#7c6af7);border-radius:7px;display:flex;align-items:center;justify-content:center;">
            <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.62rem;font-weight:800;color:#fff;">SC</span>
        </div>
        <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.88rem;font-weight:700;color:#f0f4ff;">SpoilerCheck</span>
    </div>
    <span style="font-family:'DM Sans',sans-serif;font-size:0.72rem;color:#4a6080;">
        Dodi Bahari · 10123316 · Letterboxd Indonesia
    </span>
</div>
""", unsafe_allow_html=True)
