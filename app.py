import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, classification_report,
                             confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="INSIGHTLY", page_icon="📊", layout="wide")

# ====================== EDIT TIM DI SINI ======================
TEAM = [("Eka Dila Pratiwi", "Data Scientist"), ("Aulia Rahma", "Data Analyst"),
        ("Muhammad Rizky", "ML Engineer"), ("Nayla Putri", "UI/UX Designer")]
MAX_MB, MAX_ROWS, MAX_COLS = 5, 5000, 30
# ===============================================================

PAGES = {":material/home: Home": "Home", ":material/cloud_upload: Upload Data": "Upload",
         ":material/psychology: Supervised Learning": "Sup", ":material/hub: Unsupervised Learning": "Uns",
         ":material/bar_chart: Results": "Results", ":material/info: About": "About"}
LABELS = list(PAGES)
ss = st.session_state
ss.setdefault("page", LABELS[0]); ss.setdefault("df", None); ss.setdefault("entered", False); ss.setdefault("fname", "dataset.csv")

import base64, pathlib
from PIL import Image
AD = pathlib.Path(__file__).parent / "assets"

@st.cache_data
def img(n):
    p = next(AD.glob(n + ".*"))
    return f"data:image/{'jpeg' if p.suffix == '.jpg' else 'png'};base64," + base64.b64encode(p.read_bytes()).decode()

def dim(n): return Image.open(next(AD.glob(n + ".*"))).size

TEAM_HOME = TEAM
TEAM_ABOUT = [("Eka Dila", "Data Scientist"), ("Bima Pratama", "Machine Learning Engineer"),
              ("Salsabila Putri", "Data Analyst"), ("Raka Aditya", "Fullstack Developer")]

qp = st.query_params
if "enter" in qp: ss.entered = True
if "p" in qp:
    ss.page = next((l for l in LABELS if PAGES[l] == qp["p"]), ss.page)
    del st.query_params["p"]
if "demo" in qp and ss.df is None and pathlib.Path("sample_dataset.csv").exists(): ss.df = pd.read_csv("sample_dataset.csv")

st.markdown("""<style>
:root{--navy:#102957;--blue:#2463D6;--teal:#27B7B0;--ink:#172B4D;--muted:#687A99;--line:#E1E9F6;--canvas:#F3F7FD}
#MainMenu,footer,[data-testid=stToolbar],[data-testid=stDecoration]{display:none}
header[data-testid=stHeader]{background:transparent}
.block-container{padding:1.35rem 2.1rem 2.5rem;max-width:1480px}
.stApp{background:var(--canvas);color:var(--ink)}
h1,h2,h3,h4,p,label{color:var(--ink)}
[data-testid=stSidebar]{background:var(--navy) url(WAVE) 0 calc(100% - 145px)/100% auto no-repeat;min-width:218px!important;width:218px!important;border-right:1px solid #0C2146}
[data-testid=stSidebar] *{color:#E7EEFC!important}
[data-testid=stSidebar] [role=radiogroup]{gap:7px}
[data-testid=stSidebar] [role=radiogroup] label{padding:11px 14px;border-radius:11px;width:100%;margin:0;transition:background .18s ease,transform .18s ease}
[data-testid=stSidebar] [role=radiogroup] label:hover{background:#ffffff16;transform:translateX(2px)}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:linear-gradient(100deg,#3479EA,#245CC5);box-shadow:0 5px 14px #071B3D55}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked) *{color:#fff!important;font-weight:650}
[data-testid=stSidebar] [data-testid=stRadioOption]>div>div:first-child{display:none}
[data-testid=stSidebar] [role=radiogroup]>div:last-child{margin-top:25px;position:relative}
[data-testid=stSidebar] [role=radiogroup]>div:last-child:before{content:"";position:absolute;top:-13px;left:0;right:0;border-top:1px solid #ffffff25}
[data-baseweb=tag]{background:#E5EEFF!important;border-radius:9px!important}[data-baseweb=tag] span{color:#1E438E!important}
div[class*=st-key-c_],.st-key-c_team{background:#fff;border:1px solid var(--line);border-radius:17px;box-shadow:0 5px 18px #183B7110;padding:19px 21px}
.st-key-c_team{background:#EDF3FD!important;box-shadow:none}
.sec{display:flex;align-items:center;gap:11px;font-weight:750;font-size:19px;color:var(--ink);margin:0 0 13px}
.num{background:linear-gradient(135deg,#3479E8,#2057C4);color:#fff;border-radius:9px;width:29px;height:29px;display:inline-flex;align-items:center;justify-content:center;font-size:14px;box-shadow:0 3px 8px #2463D633}
.bar{width:5px;height:23px;background:var(--teal);border-radius:5px;display:inline-block}
.m{border-radius:14px;padding:15px 17px;display:flex;gap:13px;align-items:center;border:1px solid #E0E9F7;min-height:82px;transition:transform .18s ease,box-shadow .18s ease}
.m:hover{transform:translateY(-2px);box-shadow:0 7px 17px #1E3A8A12}
.m .v{font-size:25px;font-weight:800;color:var(--navy);line-height:1.12}.m .l{color:#536987;font-size:13px;font-weight:600;margin-top:4px}
.mod{display:flex;gap:14px;align-items:flex-start}.tm{display:flex;align-items:center;gap:10px;min-width:0}.tm b{display:block;font-size:14px;line-height:1.35}.tm span{font-size:12px;color:#687A99;display:block;margin-top:3px}
.tm img{width:48px;height:48px;border-radius:50%;object-fit:cover;object-position:50% 35%;border:2px solid #fff;box-shadow:0 2px 8px #14284B20}
.abt{text-align:center;padding:8px 4px}.abt img{width:82px;height:82px;border-radius:50%;margin-bottom:9px;object-fit:cover;border:3px solid #fff;box-shadow:0 3px 12px #14284B20}
.pill{display:inline-block;padding:5px 12px;border-radius:999px;font-size:12px;margin-top:7px;color:#29436A}
.note{background:#EAF2FF;border:1px solid #D9E6FA;border-radius:12px;padding:13px 15px;color:#244B8E;font-size:14px}
.info,.info td,.info tr{border:0!important;background:transparent!important}.info td{padding:6px 9px 6px 0;font-size:14px;vertical-align:top}
[data-baseweb=select]>div,[data-baseweb=input]>div,.stNumberInput input,[data-testid=stFileUploaderDropzone]{background:#fff!important;border-radius:10px!important;border-color:#D5E0F1!important}
[data-baseweb=select]>div:focus-within,[data-baseweb=input]>div:focus-within,.stNumberInput input:focus{border-color:#4B83E8!important;box-shadow:0 0 0 2px #3479E81A!important}
.st-key-q [data-baseweb=input]>div{border-radius:999px!important;padding-left:8px}
[data-testid=stFileUploaderDropzone]{border:1.5px dashed #9AB5E5!important;background:#F9FBFF!important}
[data-testid=stFileUploaderDropzone]:hover{border-color:#3978E8!important;background:#F1F6FF!important}
label[data-testid=stWidgetLabel] p{font-weight:650;color:#263E64;font-size:13px}
.stMain [role=radiogroup] label{background:#F1F5FC;border-radius:10px;padding:8px 13px;border:1px solid #E1E9F6}
.stMain [role=radiogroup] label:has(input:checked){background:#E4EEFF;border-color:#8FB1EE}.stMain [role=radiogroup] label>div:first-child{display:none}
.stTabs [data-baseweb=tab-list]{gap:8px;border:0!important;box-shadow:none!important;padding:3px 0 10px}
.stTabs [data-baseweb=tab-highlight],.stTabs [data-baseweb=tab-border]{display:none!important}
.stTabs [role=tab]{background:#EAF0FA!important;border:1px solid #E0E8F5;border-radius:10px;padding:9px 17px;height:auto}
.stTabs [role=tab][aria-selected=true]{background:#2463D6!important;border-color:#2463D6!important}.stTabs [aria-selected=true] p{color:#fff!important;font-weight:650}
div.stButton>button[kind=primary],div.stDownloadButton>button{background:linear-gradient(100deg,#2868D9,#2056BD);border:0;border-radius:10px;color:#fff;font-weight:650;padding:10px 19px;min-height:42px;box-shadow:0 3px 9px #245CC52B;transition:transform .18s ease,box-shadow .18s ease}
div.stButton>button[kind=primary]:hover,div.stDownloadButton>button:hover{background:linear-gradient(100deg,#3479EA,#245FCB);transform:translateY(-1px);box-shadow:0 6px 14px #245CC533}
div.stDownloadButton>button p{color:#fff!important}
[data-testid=stDataFrame],.stPlotlyChart{border:1px solid #E4EBF6;border-radius:12px;overflow:hidden;background:#fff}
[data-testid=stDataFrame]{padding:4px}hr{border-color:#E3EAF5!important}.stAlert{border-radius:12px}
@media(max-width:900px){.block-container{padding:1rem 1rem 2rem}div[class*=st-key-c_]{padding:15px}}
</style>""".replace("WAVE", img("wave")), unsafe_allow_html=True)

_n = [0]
def box(key=None):
    _n[0] += 1
    return st.container(key=key or f"c_{_n[0]}")

def go(label): ss.page = label

def hot(name, key, cb, args, rect=(0, 0, 1, 1), rad=14):
    """Gambar desain + area klik transparan (tombol Streamlit asli) di atasnya."""
    w, h = dim(name); x0, y0, x1, y1 = rect; H = h / w * 100
    st.markdown(f"<img src='{img(name)}' style='width:100%;display:block;border-radius:{rad}px'><style>.st-key-{key}{{margin-top:calc(-{(1-y0)*H:.3f}% - 1rem);margin-left:{x0*100:.3f}%;width:{(x1-x0)*100:.3f}%;aspect-ratio:{(x1-x0)*w:.1f}/{(y1-y0)*h:.1f};position:relative;z-index:3}}.st-key-{key} div,.st-key-{key} button{{height:100%;width:100%;opacity:0;min-height:0;cursor:pointer}}</style>", unsafe_allow_html=True)
    st.button("go", key=key, on_click=cb, args=args)

HEADS = {"Upload Dataset": "h_up", "Supervised Learning": "h_sup", "Unsupervised Learning": "h_uns", "Results": "h_res", "About INSIGHTLY": "h_abt"}
def head(icon, title, sub, deco=""):
    n = HEADS[title]
    if n == "h_up":
        st.markdown(f"<div style='background:#EDF5FD;border-radius:18px;margin-bottom:14px'><img src='{img(n)}' style='width:74%;display:block'></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<img src='{img(n)}' style='width:100%;display:block;border-radius:18px;margin-bottom:14px'>", unsafe_allow_html=True)

def sec(n, t):
    st.markdown(f"<div class='sec'><span class='num'>{n}</span>{t}</div>", unsafe_allow_html=True)

def title(t, bar=False):
    st.markdown(f"<div class='sec'>{'<span class=bar></span>' if bar else ''}{t}</div>", unsafe_allow_html=True)

ICON = {"🗄️": "u1", "▦": "u2", "❗": "u3", "🎯": "s1", "✅": "s2", "👥": "s3", "⭐": "s4", "⚖️": "s2", "🔄": "s3", "📈": "k2", "k1": "k1", "k2": "k2", "k3": "k3"}
def metric(icon, label, val, bg):
    n = ICON.get(icon)
    ic = f"<img src='{img(n)}' style='width:46px;height:46px;object-fit:contain;border-radius:10px'>" if n else ""
    st.markdown(f"<div class='m' style='background:{bg}'>{ic}<div><div class='v'>{val}</div><div class='l'>{label}</div></div></div>", unsafe_allow_html=True)

def team_row(about=False):
    T = TEAM_ABOUT if about else TEAM_HOME
    pills = ["#DCEBFF", "#D9F5EE", "#F5F1FE", "#FFEBD2"]
    for i, (c, (n, r)) in enumerate(zip(st.columns(len(T)), T), 1):
        if about: c.markdown(f"<div class='abt'><img src='{img(f'b{i}')}'><br><b>{n}</b><br><span class='pill' style='background:{pills[i-1]}'>{r}</span></div>", unsafe_allow_html=True)
        else: c.markdown(f"<div class='tm'><img src='{img(f'av{i}')}'><div><b>{n}</b><span>{r}</span></div></div>", unsafe_allow_html=True)

def need_data():
    if ss.df is None:
        st.warning("Silakan upload dataset terlebih dahulu di menu **Upload Data**.")
        st.button("Ke halaman Upload", on_click=go, args=(LABELS[1],)); st.stop()
    return ss.df

def csv_bytes(df): return df.to_csv(index=False).encode("utf-8")
def theme_icon(): st.markdown("<div style='text-align:right;font-size:22px'>☀️</div>", unsafe_allow_html=True)

CL = ["#3B6FE0", "#F59E0B", "#22A06B", "#8B5CF6", "#EF4444", "#06B6D4", "#EC4899", "#64748B"]
def scat(pdf, lab):
    pdf = pdf.assign(Cluster=[("Noise" if l == -1 else f"Cluster {l+1}") for l in lab])
    return px.scatter(pdf, x="PC1", y="PC2", color="Cluster", symbol="Cluster", color_discrete_sequence=CL,
                      symbol_sequence=["circle", "triangle-up", "square", "diamond", "cross", "x", "star", "pentagon"],
                      labels={"PC1": "Fitur 1", "PC2": "Fitur 2"}).update_layout(margin=dict(t=18,b=18,l=12,r=12),plot_bgcolor="#FFFFFF",paper_bgcolor="#FFFFFF",font=dict(color="#263E64"),legend=dict(title="Kelompok",orientation="h",y=-0.18),xaxis=dict(gridcolor="#EDF1F8",zerolinecolor="#DCE5F2"),yaxis=dict(gridcolor="#EDF1F8",zerolinecolor="#DCE5F2"))

# ============ LANDING ============
if not ss.entered:
    css = ("<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl]{display:none}"
           ".block-container{padding:0!important;max-width:100%!important}.stApp{background:#F3F7FD}"
           ".lp{position:relative;margin:0 auto;width:min(100vw,calc(100vh*1.7778))}.lp img{width:100%;display:block}"
           ".lp a{position:absolute;left:6.7%;top:69.6%;width:20.3%;height:7.3%;border-radius:999px}</style>")
    st.markdown(css + f"<div class='lp'><img src='{img('landing')}'><a href='?enter=1' target='_self'></a></div>", unsafe_allow_html=True)
    st.stop()

# ============ SIDEBAR ============
with st.sidebar:
    st.markdown(f"<img src='{img('logo')}' style='width:170px;margin:-24px 0 22px;border-radius:6px'>", unsafe_allow_html=True)
    st.radio("Menu", LABELS, key="page", label_visibility="collapsed")
    st.markdown(f"<div class='sbteam'><img src='{img('av1')}' style='width:34px;height:34px;border-radius:50%;object-fit:cover;object-position:50% 30%'><div>Our Team<br><span style='font-size:12px'>{TEAM_HOME[0][0]}</span></div></div>", unsafe_allow_html=True)
page = PAGES[ss.page]

# ============ HOME ============
if page == "Home":
    def srch():
        q = ss.get("q", "").lower().strip()
        m = [l for l in LABELS if q and q in l.lower()]
        if m: ss.page = m[0]
    a, _, b = st.columns([3.2, 8.5, 0.6])
    a.text_input("s", key="q", placeholder="🔍  Search...", label_visibility="collapsed", on_change=srch)
    with b: theme_icon()
    hot("hero", "gs", go, (LABELS[1],), rect=(0.0339, 0.7553, 0.1671, 0.9043), rad=20)
    st.write(""); title("Mulai Analisis Sekarang", True)
    st.caption("Pilih modul untuk memulai analisis data Anda.")
    for i, c in enumerate(st.columns([281, 279, 311, 290]), start=1):
        with c: hot(f"card{i}", f"arr{i}", go, (LABELS[i],), rad=14)
    st.write("")
    with box("c_team"):
        a, b = st.columns([3.3, 1])
        with a:
            title("Our Team", True); st.caption("Dikembangkan oleh kelompok kami:"); team_row()
        b.markdown(f"<img src='{img('tag')}' style='width:100%;margin-top:8px;-webkit-mask-image:radial-gradient(ellipse at center,#000 45%,transparent 95%);mask-image:radial-gradient(ellipse at center,#000 45%,transparent 95%)'>", unsafe_allow_html=True)

# ============ UPLOAD ============
elif page == "Upload":
    theme_icon()
    head("📁", "Upload Dataset", f"Unggah dataset berformat CSV. Dataset dibatasi maksimal {MAX_MB} MB, {MAX_ROWS:,} baris, dan {MAX_COLS} variabel.")
    f = st.file_uploader("Pilih file CSV", type=["csv"])
    if f is not None:
        try:
            if f.size > MAX_MB * 1024 * 1024: raise ValueError(f"Ukuran file melebihi {MAX_MB} MB.")
            try: d = pd.read_csv(f)
            except Exception:
                f.seek(0); d = pd.read_csv(f, sep=None, engine="python")
            if len(d) > MAX_ROWS: raise ValueError(f"Jumlah observasi ({len(d):,}) melebihi {MAX_ROWS:,} baris.")
            if d.shape[1] > MAX_COLS: raise ValueError(f"Jumlah variabel ({d.shape[1]}) melebihi {MAX_COLS}.")
            ss.df = d; ss.fname = f"{f.name} ({f.size/1024:.0f} KB)"
            ss.pop("sup", None); ss.pop("uns", None)
        except Exception as e:
            st.error(f"Gagal memuat file: {e}")
    d = ss.df
    if d is not None:
        st.markdown(f"<div class='m' style='background:#fff;justify-content:space-between;margin:8px 0 14px'><span>📄 <b>{ss.fname}</b></span><span style='color:#16A34A'>✔ File berhasil diunggah!</span></div>", unsafe_allow_html=True)
        c = st.columns(4)
        with c[0]: metric("🗄️", "Jumlah Observasi", f"{len(d):,}", "#DCEBFF")
        with c[1]: metric("▦", "Jumlah Variabel", d.shape[1], "#F5F1FE")
        with c[2]: metric("❗", "Missing Values", int(d.isna().sum().sum()), "#D9F5EE")
        with c[3]: metric("📑", "Duplikat", int(d.duplicated().sum()), "#FFDDF3")
        title("Preview data"); st.dataframe(d.head(20), width="stretch")
        a, b = st.columns(2)
        with a:
            title("Tipe data")
            st.dataframe(pd.DataFrame({"Variabel": d.columns, "Tipe": d.dtypes.astype(str).values, "Missing": d.isna().sum().values}), hide_index=True, width="stretch")
        with b:
            title("Statistik deskriptif"); st.dataframe(d.describe().T.round(4), width="stretch")
    else:
        st.info("Belum ada dataset. Contoh: `sample_dataset.csv`.")

# ============ SUPERVISED ============
elif page == "Sup":
    d = need_data(); theme_icon()
    head("🧠", "Supervised Learning", "Lakukan prediksi menggunakan algoritma Machine Learning.", "line")
    cols = list(d.columns)
    with box():
        sec(1, "Pengaturan Analisis")
        c1, c2, c3 = st.columns([1.1, 1.3, 2])
        task = c1.radio("Jenis Permasalahan", ["Klasifikasi", "Regresi"], horizontal=True)
        target = c2.selectbox("Variabel Target", cols, index=len(cols) - 1)
        preds = c3.multiselect("Variabel Prediktor", [c for c in cols if c != target], default=[c for c in cols if c != target][:3])
        c1, c2, c3, c4 = st.columns(4)
        algo = c1.selectbox("Algoritma", ["Random Forest", "Decision Tree", "KNN", "Logistic Regression" if task == "Klasifikasi" else "Linear Regression"])
        rs = c2.number_input("Random State", 0, 9999, 42)
        md = c3.number_input("Max Depth (0 = none)", 0, 50, 0)
        split = c4.selectbox("Proporsi Data", ["70% Training | 30% Testing", "80% Training | 20% Testing", "60% Training | 40% Testing"])
        test_size = int(split.split("|")[1].strip().split("%")[0]) / 100
        run = st.button("▶  Jalankan Analisis", type="primary", width="stretch")
    if run:
        if not preds: st.error("Pilih minimal 1 variabel prediktor.")
        else:
            try:
                data = d[preds + [target]].dropna(subset=[target]).copy()
                X, y = data[preds], data[target]
                clf = task == "Klasifikasi"
                if clf:
                    y = y.astype(str)
                    if y.nunique() > 20: raise ValueError("Target memiliki >20 kelas; gunakan Regresi atau target lain.")
                else: y = pd.to_numeric(y, errors="raise")
                num = X.select_dtypes("number").columns.tolist(); cat = [c for c in preds if c not in num]
                pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                                         ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
                depth = None if md == 0 else int(md)
                M = {"Random Forest": (RandomForestClassifier if clf else RandomForestRegressor, dict(n_estimators=100, max_depth=depth, random_state=int(rs))),
                     "Decision Tree": (DecisionTreeClassifier if clf else DecisionTreeRegressor, dict(max_depth=depth, random_state=int(rs))),
                     "KNN": (KNeighborsClassifier if clf else KNeighborsRegressor, dict(n_neighbors=5)),
                     "Logistic Regression": (LogisticRegression, dict(C=1.0, max_iter=1000)), "Linear Regression": (LinearRegression, {})}
                cls, kw = M[algo]
                strat = y if clf and y.value_counts().min() >= 2 else None
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=int(rs), stratify=strat)
                yp = Pipeline([("p", pre), ("m", cls(**kw))]).fit(Xtr, ytr).predict(Xte)
                idc = next((c for c in d.columns if d[c].dtype == object), None)
                ids = d.loc[Xte.index, idc].values if idc else [f"Data {i:03d}" for i in range(1, len(Xte) + 1)]
                table = pd.DataFrame({"No.": range(1, len(Xte) + 1), idc or "Data": ids, "Aktual": yte.values, "Prediksi": yp})
                res = {"task": task, "algo": algo, "split": split, "rs": int(rs), "md": depth, "target": target, "table": table, "test": Xte.assign(Aktual=yte, Prediksi=yp)}
                if clf:
                    lab = sorted(y.unique()); res["labels"] = lab
                    res["cm"] = confusion_matrix(yte, yp, labels=lab)
                    res["report"] = pd.DataFrame(classification_report(yte, yp, output_dict=True, zero_division=0)).T.round(3)
                    res["metrics"] = {"Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp, average="weighted", zero_division=0),
                                      "Recall": recall_score(yte, yp, average="weighted", zero_division=0), "F1-Score": f1_score(yte, yp, average="weighted", zero_division=0)}
                else:
                    mse = mean_squared_error(yte, yp)
                    res["metrics"] = {"R²": r2_score(yte, yp), "RMSE": np.sqrt(mse), "MAE": mean_absolute_error(yte, yp), "MSE": mse}
                ss.sup = res
            except Exception as e:
                st.error(f"Analisis gagal: {e}")
    if "sup" in ss:
        r = ss.sup; clf = r["task"] == "Klasifikasi"
        st.write("")
        with box():
            sec(2, "Hasil Analisis")
            for c, (k, v), bg, ic in zip(st.columns(4), r["metrics"].items(), ["#EAF2FD", "#EAF7F4", "#F5F1FE", "#FDF5EF"], ["🎯", "✅", "👥", "⭐"]):
                with c: metric(ic, k, f"{v:.2f}", bg)
            st.write("")
            t1, t2, t3 = st.tabs(["Confusion Matrix" if clf else "Ringkasan", "Classification Report" if clf else "Residual", "Visualisasi"])
            with t1:
                a, b = st.columns(2)
                with a:
                    title("Confusion Matrix" if clf else "Aktual vs Prediksi")
                    if clf: st.plotly_chart(px.imshow(r["cm"], x=r["labels"], y=r["labels"], text_auto=True, color_continuous_scale="Blues", labels=dict(x="Prediksi", y="Aktual")), width="stretch")
                    else: st.plotly_chart(px.scatter(r["table"], x="Aktual", y="Prediksi"), width="stretch")
                with b:
                    x1, x2 = st.columns([2, 1]); x1.markdown("<div class='sec'>Prediction Results</div>", unsafe_allow_html=True)
                    x2.download_button("⬇ Download CSV", csv_bytes(r["test"].reset_index()), "hasil_prediksi.csv", "text/csv", key="dl_s1")
                    st.dataframe(r["table"], hide_index=True, width="stretch", height=330)
            with t2:
                if clf: st.dataframe(r["report"], width="stretch")
                else: st.plotly_chart(px.histogram(r["table"].assign(Residual=r["table"].Aktual - r["table"].Prediksi), x="Residual", nbins=30), width="stretch")
            with t3:
                t = r["table"]
                if clf:
                    dd = pd.DataFrame({"Aktual": t["Aktual"].value_counts(), "Prediksi": t["Prediksi"].value_counts()}).fillna(0).rename_axis("Kelas").reset_index().melt("Kelas", var_name="Jenis", value_name="Jumlah")
                    st.plotly_chart(px.bar(dd, x="Kelas", y="Jumlah", color="Jenis", barmode="group", color_discrete_map={"Aktual": "#1D4ED8", "Prediksi": "#2FB5AD"}), width="stretch")
                else: st.plotly_chart(px.scatter(t, x="Aktual", y="Prediksi"), width="stretch")

# ============ UNSUPERVISED ============
elif page == "Uns":
    d = need_data(); theme_icon()
    head("🕸️", "Unsupervised Learning", "Temukan pola dan kelompok data dengan Clustering.", "dots")
    numc = d.select_dtypes("number").columns.tolist()
    if len(numc) < 2: st.error("Dataset membutuhkan minimal 2 kolom numerik."); st.stop()
    with box():
        sec(1, "Pengaturan Analisis")
        c1, c2, c3, c4 = st.columns([2, 1.3, 1, 2])
        feats = c1.multiselect("Fitur Clustering", numc, default=numc[:3])
        algo = c2.selectbox("Algoritma Clustering", ["K-Means", "Agglomerative", "DBSCAN", "Gaussian Mixture (GMM)"])
        kw = {}
        if algo != "DBSCAN": kw["k"] = c3.number_input("Jumlah Cluster (k)", 2, 15, 3)
        with c4:
            st.markdown("<div style='font-weight:600;margin-bottom:4px'>Pengaturan Lainnya</div>", unsafe_allow_html=True)
            a, b = st.columns(2)
            if algo == "K-Means": kw["it"] = a.number_input("Max Iterations", 10, 1000, 300); kw["tol"] = b.number_input("Tolerance", 1e-8, 1.0, 1e-4, format="%.5f")
            elif algo == "Agglomerative": kw["link"] = a.selectbox("Linkage", ["ward", "complete", "average", "single"])
            elif algo == "DBSCAN": kw["eps"] = a.number_input("Epsilon (eps)", 0.05, 10.0, 0.8); kw["ms"] = b.number_input("Min Samples", 2, 50, 5)
            else: kw["it"] = a.number_input("Max Iterations", 10, 1000, 100)
        run = st.button("▶  Jalankan Clustering", type="primary", width="stretch")
    if run:
        if len(feats) < 2: st.error("Pilih minimal 2 fitur.")
        else:
            try:
                X = d[feats]; X = X[~X.isna().all(axis=1)]
                Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
                if algo == "K-Means": lab = KMeans(int(kw["k"]), max_iter=int(kw["it"]), tol=kw["tol"], n_init=10, random_state=42).fit_predict(Xs)
                elif algo == "Agglomerative": lab = AgglomerativeClustering(int(kw["k"]), linkage=kw["link"]).fit_predict(Xs)
                elif algo == "DBSCAN": lab = DBSCAN(eps=kw["eps"], min_samples=int(kw["ms"])).fit_predict(Xs)
                else: lab = GaussianMixture(int(kw["k"]), max_iter=int(kw["it"]), random_state=42).fit(Xs).predict(Xs)
                m = lab != -1; met = None
                if len(set(lab[m])) >= 2 and m.sum() > len(set(lab[m])):
                    met = {"Silhouette Score": silhouette_score(Xs[m], lab[m]), "Calinski-Harabasz Index": calinski_harabasz_score(Xs[m], lab[m]), "Davies-Bouldin Index": davies_bouldin_score(Xs[m], lab[m])}
                out = d.loc[X.index].copy(); out["Cluster"] = lab
                ss.uns = {"algo": algo, "feats": feats, "out": out, "met": met, "pca": PCA(2).fit_transform(Xs), "lab": lab, "noise": int((lab == -1).sum())}
            except Exception as e:
                st.error(f"Clustering gagal: {e}")
    if "uns" in ss:
        r = ss.uns; st.write("")
        with box():
            sec(2, "Hasil Clustering")
            if r["met"]:
                for c, (k, v), ic, bg in zip(st.columns(3), r["met"].items(), ["k1", "k2", "k3"], ["#EAF2FD", "#EAF7F4", "#F5F1FE"]):
                    with c: metric(ic, k, f"{v:.2f}", bg)
                st.caption("Silhouette Score yang mendekati 1 menunjukkan hasil clustering yang semakin baik.")
            else:
                st.warning("Metrik tidak dapat dihitung karena jumlah cluster kurang dari 2. Coba ubah parameter.")
            if r["noise"]: st.caption(f"Noise (cluster -1): {r['noise']} titik")
            st.write("")
            t1, t2 = st.tabs(["Visualisasi", "Keanggotaan Cluster"])
            with t1:
                title("Scatter Plot Clustering")
                st.plotly_chart(scat(pd.DataFrame(r["pca"], columns=["PC1", "PC2"]), r["lab"]), width="stretch")
            with t2:
                a, b = st.columns([3, 1])
                with a: title("Tabel Keanggotaan Cluster")
                with b: st.download_button("⬇ Download CSV", csv_bytes(r["out"]), "hasil_clustering.csv", "text/csv", key="dl_u1")
                st.dataframe(r["out"], width="stretch", height=380)

# ============ RESULTS ============
elif page == "Results":
    theme_icon()
    head("📑", "Results", "Lihat dan evaluasi hasil analisis Machine Learning Anda.", "bars")
    ts, tu = st.tabs(["Supervised Learning", "Unsupervised Learning"])
    with ts:
        if "sup" not in ss: st.info("Belum ada hasil. Jalankan analisis di menu Supervised Learning.")
        else:
            r = ss.sup; clf = r["task"] == "Klasifikasi"; t = r["table"]
            a, b = st.columns([3, 1.2])
            with a, box():
                title("🏆 Ringkasan Evaluasi Model")
                for c, (k, v), bg, ic in zip(st.columns(4), r["metrics"].items(), ["#EAF2FD", "#EAF7F4", "#F5F1FE", "#FDF5EF"], ["🎯", "⚖️", "🔄", "⭐"]):
                    with c: metric(ic, k, f"{v:.2f}", bg)
            with b, box():
                st.markdown(f"<div class='sec'>⚙️ Informasi Analisis</div><table class='info'><tr><td>Algoritma</td><td>: {r['algo']}</td></tr><tr><td>Jenis Masalah</td><td>: {r['task']}</td></tr><tr><td>Proporsi Data</td><td>: {r['split']}</td></tr><tr><td>Random State</td><td>: {r['rs']}</td></tr><tr><td>Max Depth</td><td>: {r['md'] or 'None'}</td></tr></table>", unsafe_allow_html=True)
            st.write(""); x, y = st.columns(2)
            with x, box():
                title("Confusion Matrix" if clf else "Aktual vs Prediksi")
                if clf: st.plotly_chart(px.imshow(r["cm"], x=r["labels"], y=r["labels"], text_auto=True, color_continuous_scale="Blues", labels=dict(x="Prediksi", y="Aktual")), width="stretch")
                else: st.plotly_chart(px.scatter(t, x="Aktual", y="Prediksi"), width="stretch")
            with y, box():
                title("Distribusi Prediksi")
                if clf:
                    dd = pd.DataFrame({"Aktual": t["Aktual"].value_counts(), "Prediksi": t["Prediksi"].value_counts()}).fillna(0).rename_axis("Kelas").reset_index().melt("Kelas", var_name="Jenis", value_name="Jumlah")
                    st.plotly_chart(px.bar(dd, x="Kelas", y="Jumlah", color="Jenis", barmode="group", color_discrete_map={"Aktual": "#1D4ED8", "Prediksi": "#2FB5AD"}), width="stretch")
                else: st.plotly_chart(px.histogram(t.assign(Residual=t.Aktual - t.Prediksi), x="Residual"), width="stretch")
            st.write(""); p, q = st.columns([2, 1.3])
            with p, box(): title("📋 Tabel Hasil Prediksi"); st.dataframe(t, hide_index=True, width="stretch", height=260)
            with q, box():
                st.markdown(f"<div style='display:flex;gap:18px;align-items:center'><img src='{img('xlsx')}' style='width:80px'><div><div class='sec' style='margin:0'>Download Hasil</div><span style='color:#334B7A'>Unduh hasil prediksi dalam format CSV.</span></div></div>", unsafe_allow_html=True)
                st.write(""); st.download_button("⬇ Download CSV", csv_bytes(r["test"].reset_index()), "hasil_prediksi.csv", "text/csv", key="dl_r1")
    with tu:
        if "uns" not in ss: st.info("Belum ada hasil. Jalankan clustering di menu Unsupervised Learning.")
        else:
            r = ss.uns
            with box():
                st.markdown(f"**Algoritma:** {r['algo']} &nbsp;|&nbsp; **Fitur:** {', '.join(r['feats'])}")
                if r["met"]:
                    for c, (k, v) in zip(st.columns(3), r["met"].items()):
                        with c: metric("📈", k, f"{v:.2f}", "#ECF2FD")
            st.write(""); a, b = st.columns([1.2, 1])
            with a, box(): title("Scatter Plot Clustering"); st.plotly_chart(scat(pd.DataFrame(r["pca"], columns=["PC1", "PC2"]), r["lab"]), width="stretch")
            with b, box(): title("Keanggotaan Cluster"); st.dataframe(r["out"], width="stretch", height=380)
            st.download_button("⬇ Download CSV", csv_bytes(r["out"]), "hasil_clustering.csv", "text/csv", key="dl_r2")

# ============ ABOUT ============
else:
    theme_icon()
    head("ℹ️", "About INSIGHTLY", "")
    a, b = st.columns([2, 1])
    with a, box():
        c1, c2 = st.columns([1.2, 1])
        c1.markdown("<div style='font-size:46px;font-weight:800;color:#14284B'>📊 INSIGHTLY</div><i style='color:#1E3A8A'>Explore. Analyze. Discover.</i><hr style='width:90px;border:2px solid #3B82F6;margin:10px 0'><p>INSIGHTLY adalah aplikasi analisis data berbasis <b>Machine Learning</b> yang dirancang untuk membantu Anda <b>mengolah data, membangun model prediksi,</b> dan <b>menemukan pola penting</b> dengan mudah dan interaktif.</p>", unsafe_allow_html=True)
        c2.markdown(f"<img src='{img('ill')}' style='width:100%;border-radius:16px'>", unsafe_allow_html=True)
    with b, box():
        st.markdown("<div class='sec'>⭐ Fitur Utama</div>", unsafe_allow_html=True)
        for i, (t, dsc) in enumerate([("Analisis Data", "Jelajahi data dengan visualisasi interaktif dan statistik deskriptif."), ("Machine Learning", "Bangun model klasifikasi, regresi, dan clustering."), ("Hasil Lengkap", "Lihat hasil analisis secara detail dan unduh dalam format CSV.")], 1):
            st.markdown(f"<div class='mod' style='margin-bottom:12px'><img src='{img(f'f{i}')}' style='width:52px;height:52px;border-radius:12px'><div><b>{t}</b><p style='margin:3px 0 0;color:#5B6B8C;font-size:14px'>{dsc}</p></div></div>", unsafe_allow_html=True)
    st.write(""); c, e = st.columns([2, 1])
    with c, box(): title("👥 Tim Pengembang"); team_row(True)
    with e, box():
        st.markdown("<div class='sec'>💡 Tentang Aplikasi</div><p>INSIGHTLY dikembangkan sebagai proyek analisis data untuk mempermudah eksplorasi, pemodelan, dan interpretasi data menggunakan berbagai algoritma Machine Learning.</p><p style='text-align:center;color:#2563EB'><i>— Turning Data into Actionable Insights —</i></p>", unsafe_allow_html=True)
    st.markdown("<div style='display:flex;justify-content:space-between;background:#E6EEFC;border-radius:10px;padding:14px 22px;margin-top:18px;font-size:14px'><span><b>INSIGHTLY</b> © 2026. All rights reserved.</span><span>Data Science • Machine Learning • Better Decision</span></div>", unsafe_allow_html=True)
