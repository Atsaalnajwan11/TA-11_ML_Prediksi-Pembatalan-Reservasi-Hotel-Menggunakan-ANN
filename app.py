import importlib.metadata
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import altair as alt
import h5py
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

_SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
BASE_DIR = _SCRIPT_DIR if (_SCRIPT_DIR / "model").exists() else Path.cwd()
MODEL_PATH = BASE_DIR / "model" / "model.keras"
PREP_PATH = BASE_DIR / "model" / "preprocess.joblib"
REPORT_PATH = BASE_DIR / "model" / "report.json"
AUTO_PATH = BASE_DIR / "model" / "report_auto.json"
NOTEBOOK_PATH = BASE_DIR / "TA11_ANN_Hotel.ipynb"
DATA_PATHS = [BASE_DIR / "data" / "hotel_bookings.csv", BASE_DIR / "hotel_bookings.csv"]

if __name__ == "__main__" and "__file__" in globals() and not st.runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    sys.exit(stcli.main())

st.set_page_config(
    page_title="Prediksi Pembatalan Hotel · ANN",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BIRU, HIJAU, KUNING, MERAH = "#2563eb", "#10b981", "#f59e0b", "#ef4444"
UNGU, ORANYE, SLATE = "#8b5cf6", "#f97316", "#94a3b8"
ABU = "#e2e8f0"

# ----------------------------------------------------------------------------
# Gaya Tampilan (CSS)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    footer {visibility: hidden;}

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 52%, #0284c7 100%);
        border-radius: 24px;
        padding: 2.1rem 2.4rem;
        color: #ffffff;
        margin-bottom: 1.35rem;
        box-shadow: 0 18px 40px -12px rgba(2, 132, 199, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }
    .hero-top {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #7dd3fc;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.18;
        color: #ffffff;
    }
    .hero p {
        margin: 0.55rem 0 0 0;
        font-size: 1rem;
        color: rgba(255, 255, 255, 0.9);
        max-width: 780px;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1.1rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        font-size: 0.82rem;
        font-weight: 600;
        color: #f8fafc;
    }

    .card {
        border-radius: 18px;
        padding: 1.05rem 1.15rem;
        text-align: center;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: linear-gradient(180deg, rgba(148, 163, 184, 0.08) 0%, rgba(148, 163, 184, 0.03) 100%);
        height: 100%;
    }
    .card .label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        opacity: 0.72;
        font-weight: 700;
    }
    .card .value {
        font-size: 1.75rem;
        font-weight: 800;
        margin-top: 0.2rem;
        line-height: 1.2;
    }
    .card .sub {
        font-size: 0.78rem;
        opacity: 0.7;
        margin-top: 0.2rem;
    }

    .verdict {
        border-radius: 18px;
        padding: 1.05rem 1.3rem;
        font-size: 1.12rem;
        font-weight: 800;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 10px 24px -10px rgba(15, 23, 42, 0.4);
    }
    .panel {
        border-radius: 18px;
        padding: 1.1rem 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.26);
        background: rgba(148, 163, 184, 0.05);
        margin-bottom: 0.9rem;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 800;
        margin: 0.25rem 0 0.6rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .note {
        border-left: 4px solid #2563eb;
        background: rgba(37, 99, 235, 0.08);
        padding: 0.8rem 1.05rem;
        border-radius: 10px;
        font-size: 0.92rem;
        margin: 0.5rem 0 1rem 0;
    }
    .arch-flow {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        align-items: center;
        margin: 0.6rem 0 1rem 0;
    }
    .arch-node {
        border-radius: 14px;
        padding: 0.75rem 1rem;
        border: 1px solid rgba(37, 99, 235, 0.35);
        background: rgba(37, 99, 235, 0.08);
        text-align: center;
        min-width: 135px;
    }
    .arch-node .t {font-weight: 800; font-size: 0.92rem;}
    .arch-node .s {font-size: 0.78rem; opacity: 0.75; margin-top: 0.15rem;}
    .arch-arrow {font-size: 1.2rem; font-weight: 800; opacity: 0.55;}

    button[data-baseweb="tab"] {
        font-size: 0.98rem;
        font-weight: 700;
        padding: 0.55rem 0.9rem;
    }
    div[data-testid="stForm"] {
        border-radius: 20px;
        border: 1px solid rgba(148, 163, 184, 0.3);
        padding: 1.1rem 1.2rem;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helper Tampilan
# ----------------------------------------------------------------------------
def tampil(chart):
    chart = (
        chart.configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=12, titleFontSize=12, gridOpacity=0.22)
        .configure_title(fontSize=14, anchor="start", fontWeight="bold")
    )
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def tampil_tabel(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


def tombol_penuh(label, **kwargs):
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def kartu(label, value, warna=None, sub=""):
    style = f' style="color:{warna}"' if warna else ""
    return (
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value"{style}>{value}</div><div class="sub">{sub}</div></div>'
    )


def judul(teks):
    st.markdown(f'<div class="section-title">{teks}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Model Loader (Kompatibel Keras 3 & NumPy fallback)
# ----------------------------------------------------------------------------
class _NumpySequentialModel:
    """Wrapper inferensi ringan untuk model Sequential Dense Keras 3."""

    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def from_keras_file(cls, path: Path):
        with zipfile.ZipFile(path, "r") as zf:
            config = json.loads(zf.read("config.json"))
            weights_bytes = zf.read("model.weights.h5")

        layers = []
        with h5py.File(io.BytesIO(weights_bytes), "r") as h5:
            for layer in config["config"]["layers"]:
                class_name = layer["class_name"]
                if class_name in ("InputLayer", "Dropout"):
                    continue
                if class_name != "Dense":
                    raise ValueError(f"Unsupported layer type: {class_name}")
                lcfg = layer["config"]
                name = lcfg["name"]
                w = h5[f"layers/{name}/vars/0"][:]
                b = h5[f"layers/{name}/vars/1"][:] if lcfg.get("use_bias", True) else None
                layers.append((w, b, lcfg.get("activation", "linear")))
        return cls(layers)

    def predict(self, x, verbose=0):
        a = np.asarray(x, dtype=np.float32)
        for w, b, activation in self.layers:
            a = a @ w
            if b is not None:
                a = a + b
            if activation == "relu":
                a = np.maximum(a, 0.0)
            elif activation == "sigmoid":
                a = 1.0 / (1.0 + np.exp(-np.clip(a, -88.0, 88.0)))
            elif activation == "tanh":
                a = np.tanh(a)
            elif activation != "linear":
                raise ValueError(f"Unsupported activation: {activation}")
        return a


def _load_model(path: Path):
    try:
        major = int(importlib.metadata.version("keras").split(".")[0])
        if major >= 3:
            import keras

            return keras.models.load_model(path)
    except Exception:
        pass
    return _NumpySequentialModel.from_keras_file(path)


@st.cache_resource
def load():
    return _load_model(MODEL_PATH), joblib.load(PREP_PATH)


model, prep = load()

BULAN = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
BULAN_PENDEK = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def pilihan(prefix):
    return [c[len(prefix) + 1:] for c in prep["columns"] if c.startswith(prefix + "_")]


def make_row(p):
    m = p["bulan"]
    row = {
        "lead_time": p["lead_time"],
        "stays_in_weekend_nights": p["weekend"],
        "stays_in_week_nights": p["week"],
        "adults": p["adults"],
        "children": p["children"],
        "babies": p["babies"],
        "is_repeated_guest": int(p["repeated"]),
        "previous_cancellations": p["prev_cancel"],
        "previous_bookings_not_canceled": p["prev_ok"],
        "adr": p["adr"],
        "total_of_special_requests": p["requests"],
        "has_agent": int(p["agent"]),
        "has_company": int(p["company"]),
        "month_sin": np.sin(2 * np.pi * m / 12),
        "month_cos": np.cos(2 * np.pi * m / 12),
    }
    for name, key in [
        ("hotel", "hotel"),
        ("meal", "meal"),
        ("country", "country"),
        ("market_segment", "segment"),
        ("deposit_type", "deposit"),
        ("customer_type", "customer"),
    ]:
        row[f"{name}_{p[key]}"] = 1
    return row


def predict_many(list_params):
    rows = [make_row(p) for p in list_params]
    X = pd.DataFrame(rows).reindex(columns=prep["columns"], fill_value=0)
    out = model.predict(prep["scaler"].transform(X), verbose=0)
    return np.asarray(out).reshape(len(rows), -1)[:, 0].astype(float)


def warna(p):
    return MERAH if p > 0.5 else (KUNING if p >= 0.3 else HIJAU)


def level(p):
    return "Tinggi" if p > 0.5 else ("Sedang" if p >= 0.3 else "Rendah")


# ----------------------------------------------------------------------------
# Ekstraksi History Training dari Notebook & Evaluasi Dataset
# ----------------------------------------------------------------------------
def extract_notebook_history():
    if not NOTEBOOK_PATH.exists():
        return None, None
    try:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        pattern = re.compile(
            r"accuracy:\s*([0-9.]+)\s*-\s*loss:\s*([0-9.]+)\s*-\s*val_accuracy:\s*([0-9.]+)\s*-\s*val_loss:\s*([0-9.]+)"
        )
        acc, loss, val_acc, val_loss = [], [], [], []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for out in cell.get("outputs", []):
                text = "".join(out.get("text", []))
                for a, l, va, vl in pattern.findall(text):
                    acc.append(float(a))
                    loss.append(float(l))
                    val_acc.append(float(va))
                    val_loss.append(float(vl))
        if not loss:
            return None, None
        best_epoch = int(np.argmin(val_loss)) + 1
        return {
            "loss": loss,
            "val_loss": val_loss,
            "accuracy": acc,
            "val_accuracy": val_acc,
        }, best_epoch
    except Exception:
        return None, None


def build_report():
    csv = next((p for p in DATA_PATHS if p.exists()), None)
    if csv is None:
        return None

    df = pd.read_csv(csv)
    num = [
        "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies", "is_repeated_guest",
        "previous_cancellations", "previous_bookings_not_canceled", "adr",
        "total_of_special_requests", "has_agent", "has_company",
    ]
    cat = ["hotel", "meal", "country", "market_segment", "deposit_type", "customer_type"]

    d = df.copy()
    d["has_agent"] = d["agent"].notna().astype(int)
    d["has_company"] = d["company"].notna().astype(int)
    d["children"] = d["children"].fillna(0)
    m = d["arrival_date_month"].map({b: i + 1 for i, b in enumerate(BULAN)})
    d["month_sin"] = np.sin(2 * np.pi * m / 12)
    d["month_cos"] = np.cos(2 * np.pi * m / 12)

    X = d[num + ["month_sin", "month_cos"] + cat].copy()
    y = d["is_canceled"].astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_test = X_train.copy(), X_test.copy()

    mode_country = X_train["country"].mode()[0]
    for x in (X_train, X_test):
        x["country"] = x["country"].fillna(mode_country)
    top = X_train["country"].value_counts().head(10).index.tolist()
    for x in (X_train, X_test):
        x["country"] = x["country"].where(x["country"].isin(top), "Other")

    X_train = pd.get_dummies(X_train, columns=cat, dtype=int).reindex(columns=prep["columns"], fill_value=0)
    X_test = pd.get_dummies(X_test, columns=cat, dtype=int).reindex(columns=prep["columns"], fill_value=0)

    p = np.asarray(model.predict(prep["scaler"].transform(X_test), verbose=0)).ravel()
    pred = (p > 0.5).astype(int)

    names = ["Tidak batal", "Batal"]
    fpr, tpr, _ = roc_curve(y_test, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
    bins = np.linspace(0, 1, 21)
    h0, _ = np.histogram(p[y_test == 0], bins=bins)
    h1, _ = np.histogram(p[y_test == 1], bins=bins)

    def rep(yt, yp):
        return classification_report(yt, yp, target_names=names, output_dict=True, zero_division=0)

    train_rows = set(map(tuple, X_train.values))
    unik = np.array([tuple(r) not in train_rows for r in X_test.values])
    history, best_epoch = extract_notebook_history()
    top_countries = df["country"].fillna(mode_country).where(df["country"].isin(top), "Other")

    return {
        "n_baris": int(len(df)),
        "n_latih": int(len(y_train)),
        "n_uji": int(len(y_test)),
        "n_fitur": int(len(prep["columns"])),
        "target_counts": df["is_canceled"].value_counts().sort_index().tolist(),
        "hotel_rate": df.groupby("hotel")["is_canceled"].mean().to_dict(),
        "deposit_rate": df.groupby("deposit_type")["is_canceled"].mean().to_dict(),
        "bulan_rate": df.groupby("arrival_date_month")["is_canceled"].mean().to_dict(),
        "segmen_rate": df.groupby("market_segment")["is_canceled"].mean().to_dict(),
        "country_rate": df.assign(country_grp=top_countries).groupby("country_grp")["is_canceled"].mean().to_dict(),
        "lead_sample": df[["is_canceled", "lead_time"]].sample(min(5000, len(df)), random_state=42).values.tolist(),
        "confusion": confusion_matrix(y_test, pred).tolist(),
        "report": rep(y_test, pred),
        "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist(), "auc": float(roc_auc_score(y_test, p))},
        "prob_hist": {"bins": bins.tolist(), "tidak_batal": h0.tolist(), "batal": h1.tolist()},
        "unique": {"n": int(unik.sum()), "report": rep(y_test[unik], pred[unik])} if unik.sum() > 0 else None,
        "history": history,
        "best_epoch": best_epoch,
    }


@st.cache_data(show_spinner="Menyiapkan evaluasi model & grafik dari dataset...")
def get_report():
    required_keys = {"hotel_rate", "country_rate", "history"}
    for path in (REPORT_PATH, AUTO_PATH):
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if required_keys.issubset(data.keys()):
                    if data.get("history") is None:
                        hist, best = extract_notebook_history()
                        if hist:
                            data["history"] = hist
                            data["best_epoch"] = best
                    return data
            except Exception:
                pass
    r = build_report()
    if r is not None:
        try:
            AUTO_PATH.write_text(json.dumps(r, ensure_ascii=False, default=float), encoding="utf-8")
        except Exception:
            pass
    return r


report = get_report()


# ----------------------------------------------------------------------------
# Grafik Prediksi & Simulasi
# ----------------------------------------------------------------------------
def grafik_gauge(p):
    data = pd.DataFrame({"label": ["Batal", "Tidak batal"], "nilai": [p, 1 - p]})
    arc = (
        alt.Chart(data)
        .mark_arc(innerRadius=74, outerRadius=108, cornerRadius=6)
        .encode(
            theta=alt.Theta("nilai:Q", stack=True),
            color=alt.Color(
                "label:N",
                legend=None,
                scale=alt.Scale(domain=["Batal", "Tidak batal"], range=[warna(p), ABU]),
            ),
            order=alt.Order("label:N", sort="descending"),
            tooltip=[
                alt.Tooltip("label:N", title="Status"),
                alt.Tooltip("nilai:Q", title="Peluang", format=".1%"),
            ],
        )
    )
    teks = (
        alt.Chart(pd.DataFrame({"t": [f"{p:.0%}"]}))
        .mark_text(size=36, fontWeight="bold", dy=-6, color=warna(p))
        .encode(text="t:N")
    )
    sub = (
        alt.Chart(pd.DataFrame({"t": ["Peluang Batal"]}))
        .mark_text(size=12, dy=20, color=SLATE)
        .encode(text="t:N")
    )
    return (arc + teks + sub).properties(height=245)


def grafik_garis(df, x, y, x_title, posisi_user, y_user):
    base = alt.Chart(df)
    area = base.mark_area(opacity=0.16, color=BIRU).encode(
        x=alt.X(f"{x}:Q", title=x_title),
        y=alt.Y(f"{y}:Q", title="Peluang batal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    )
    garis = base.mark_line(color=BIRU, strokeWidth=3).encode(
        x=f"{x}:Q",
        y=f"{y}:Q",
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title), alt.Tooltip(f"{y}:Q", title="Peluang", format=".1%")],
    )
    ambang = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[6, 4], color=MERAH, strokeWidth=1.8).encode(y="y:Q")
    titik = (
        alt.Chart(pd.DataFrame({"x": [posisi_user], "y": [y_user]}))
        .mark_point(size=220, filled=True, color=warna(y_user), stroke="white", strokeWidth=2.5)
        .encode(
            x="x:Q",
            y="y:Q",
            tooltip=[alt.Tooltip("x:Q", title="Input Anda"), alt.Tooltip("y:Q", title="Peluang", format=".1%")],
        )
    )
    return (area + garis + ambang + titik).properties(height=300)


def grafik_batang(df, kategori, nilai, tandai, urut=None, horizontal=False):
    df = df.copy()
    df["warna"] = np.where(df[kategori] == tandai, "Input Anda", "Alternatif")
    skala = alt.Scale(domain=["Input Anda", "Alternatif"], range=[BIRU, SLATE])
    if horizontal:
        enc = dict(
            y=alt.Y(f"{kategori}:N", sort="-x", title=None),
            x=alt.X(f"{nilai}:Q", title="Peluang batal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        )
    else:
        enc = dict(
            x=alt.X(f"{kategori}:N", sort=urut, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{nilai}:Q", title="Peluang batal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        )
    chart = alt.Chart(df).mark_bar(cornerRadius=6).encode(
        color=alt.Color("warna:N", scale=skala, legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[
            alt.Tooltip(f"{kategori}:N", title="Kategori"),
            alt.Tooltip(f"{nilai}:Q", title="Peluang", format=".1%"),
        ],
        **enc,
    )
    return chart.properties(height=300 if not horizontal else max(220, 34 * len(df)))


# ----------------------------------------------------------------------------
# Grafik Evaluasi & Eksplorasi Data
# ----------------------------------------------------------------------------
def grafik_kurva(h, metrik, nama, best_epoch=None):
    rows = []
    for split, key in [("Train", metrik), ("Validation", "val_" + metrik)]:
        for i, v in enumerate(h[key], 1):
            rows.append({"epoch": i, "data": split, "nilai": v})
    df = pd.DataFrame(rows)
    garis = alt.Chart(df).mark_line(strokeWidth=2.5).encode(
        x=alt.X("epoch:Q", title="Epoch"),
        y=alt.Y("nilai:Q", title=nama, scale=alt.Scale(zero=False)),
        color=alt.Color(
            "data:N",
            scale=alt.Scale(domain=["Train", "Validation"], range=[BIRU, ORANYE]),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("epoch:Q", title="Epoch"),
            alt.Tooltip("data:N", title="Split"),
            alt.Tooltip("nilai:Q", title=nama, format=".4f"),
        ],
    )
    if best_epoch:
        marker = alt.Chart(pd.DataFrame({"epoch": [best_epoch]})).mark_rule(
            strokeDash=[5, 4], color=HIJAU, strokeWidth=1.5
        ).encode(x="epoch:Q")
        garis = garis + marker
    return garis.properties(title=f"Kurva {nama} per Epoch", height=290)


def grafik_confusion(cm, names):
    rows = []
    for i, a in enumerate(names):
        total = sum(cm[i])
        for j, b in enumerate(names):
            rows.append({
                "aktual": a,
                "prediksi": b,
                "jumlah": cm[i][j],
                "persen": cm[i][j] / total if total else 0,
            })
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("prediksi:N", sort=names, title="Prediksi Model", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("aktual:N", sort=names, title="Status Aktual"),
    )
    kotak = base.mark_rect(cornerRadius=8).encode(
        color=alt.Color("persen:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None),
        tooltip=[
            alt.Tooltip("aktual:N", title="Aktual"),
            alt.Tooltip("prediksi:N", title="Prediksi"),
            alt.Tooltip("jumlah:Q", title="Jumlah", format=","),
            alt.Tooltip("persen:Q", title="% dari kelas aktual", format=".1%"),
        ],
    )
    warna_teks = alt.condition(alt.datum.persen > 0.5, alt.value("white"), alt.value("#0f172a"))
    angka = base.mark_text(dy=-10, fontSize=24, fontWeight="bold").encode(
        text=alt.Text("jumlah:Q", format=","), color=warna_teks
    )
    persen = base.mark_text(dy=16, fontSize=13).encode(
        text=alt.Text("persen:Q", format=".1%"), color=warna_teks
    )
    return (kotak + angka + persen).properties(height=300, title="Confusion Matrix (Data Uji)")


def grafik_roc(roc):
    df = pd.DataFrame({"fpr": roc["fpr"], "tpr": roc["tpr"]})
    area = alt.Chart(df).mark_area(opacity=0.16, color=BIRU).encode(
        x=alt.X("fpr:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("tpr:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
    )
    garis = alt.Chart(df).mark_line(color=BIRU, strokeWidth=3).encode(
        x="fpr:Q",
        y="tpr:Q",
        tooltip=[alt.Tooltip("fpr:Q", format=".3f"), alt.Tooltip("tpr:Q", format=".3f")],
    )
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[6, 4], color=SLATE
    ).encode(x="x:Q", y="y:Q")
    return (area + garis + diag).properties(height=300, title=f"Kurva ROC (AUC = {roc['auc']:.3f})")


def grafik_prob(ph):
    rows = []
    for i in range(len(ph["bins"]) - 1):
        for kelas, key in [("Tidak batal", "tidak_batal"), ("Batal", "batal")]:
            rows.append({
                "awal": ph["bins"][i],
                "akhir": ph["bins"][i + 1],
                "kelas": kelas,
                "jumlah": ph[key][i],
            })
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(opacity=0.72)
        .encode(
            x=alt.X("awal:Q", bin="binned", title="Probabilitas batal prediksi model", axis=alt.Axis(format="%")),
            x2="akhir:Q",
            y=alt.Y("jumlah:Q", stack=None, title="Jumlah data uji"),
            color=alt.Color(
                "kelas:N",
                scale=alt.Scale(domain=["Tidak batal", "Batal"], range=[HIJAU, MERAH]),
                legend=alt.Legend(title="Kelas aktual", orient="bottom"),
            ),
            tooltip=[alt.Tooltip("kelas:N", title="Kelas"), alt.Tooltip("jumlah:Q", title="Jumlah", format=",")],
        )
        .properties(height=290, title="Distribusi Probabilitas Prediksi pada Data Uji")
    )


def grafik_target(counts):
    df = pd.DataFrame({"kelas": ["Tidak batal", "Batal"], "jumlah": counts})
    df["persen"] = df["jumlah"] / df["jumlah"].sum()
    base = alt.Chart(df).encode(
        x=alt.X("kelas:N", sort=["Tidak batal", "Batal"], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("jumlah:Q", title="Jumlah reservasi"),
    )
    bar = base.mark_bar(cornerRadius=8, size=72).encode(
        color=alt.Color("kelas:N", scale=alt.Scale(domain=["Tidak batal", "Batal"], range=[HIJAU, MERAH]), legend=None),
        tooltip=[
            alt.Tooltip("kelas:N", title="Kelas"),
            alt.Tooltip("jumlah:Q", title="Jumlah", format=","),
            alt.Tooltip("persen:Q", title="Persentase", format=".1%"),
        ],
    )
    label = base.mark_text(dy=-8, fontSize=13, fontWeight="bold").encode(text=alt.Text("persen:Q", format=".1%"))
    return (bar + label).properties(height=290, title="Distribusi Target Pembatalan")


def grafik_rate(dict_rate, judul_chart, urut=None, horizontal=False):
    df = pd.DataFrame({"kategori": list(dict_rate.keys()), "rate": list(dict_rate.values())})
    if horizontal:
        enc = dict(
            y=alt.Y("kategori:N", sort="-x", title=None),
            x=alt.X("rate:Q", title="Tingkat batal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        )
        tinggi = max(240, 32 * len(df))
    else:
        enc = dict(
            x=alt.X("kategori:N", sort=urut, title=None, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("rate:Q", title="Tingkat batal", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        )
        tinggi = 290
    return (
        alt.Chart(df)
        .mark_bar(cornerRadius=6)
        .encode(
            color=alt.Color("rate:Q", scale=alt.Scale(scheme="orangered", domain=[0, 1]), legend=None),
            tooltip=[
                alt.Tooltip("kategori:N", title="Kategori"),
                alt.Tooltip("rate:Q", title="Tingkat batal", format=".1%"),
            ],
            **enc,
        )
        .properties(height=tinggi, title=judul_chart)
    )


def grafik_leadtime(sample):
    df = pd.DataFrame(sample, columns=["is_canceled", "lead_time"])
    df["kelas"] = np.where(df["is_canceled"] == 1, "Batal", "Tidak batal")
    return (
        alt.Chart(df)
        .mark_boxplot(extent=1.5, size=65)
        .encode(
            x=alt.X("kelas:N", sort=["Tidak batal", "Batal"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("lead_time:Q", title="Lead time (hari)"),
            color=alt.Color("kelas:N", scale=alt.Scale(domain=["Tidak batal", "Batal"], range=[HIJAU, MERAH]), legend=None),
        )
        .properties(height=290, title="Sebaran Lead Time menurut Status")
    )


def tabel_report(rp):
    rows = []
    for k in ["Tidak batal", "Batal", "macro avg", "weighted avg"]:
        rows.append({
            "Kelas": k,
            "Presisi": rp[k]["precision"],
            "Recall": rp[k]["recall"],
            "F1-score": rp[k]["f1-score"],
            "Jumlah data": int(rp[k]["support"]),
        })
    return pd.DataFrame(rows).style.format(
        {"Presisi": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}", "Jumlah data": "{:,}"}
    )


# ----------------------------------------------------------------------------
# Header / Hero Banner
# ----------------------------------------------------------------------------
badge_metrik = ""
if report:
    badge_metrik = (
        f'<span class="badge">🎯 Akurasi Uji {report["report"]["accuracy"]:.1%}</span>'
        f'<span class="badge">📈 ROC AUC {report["roc"]["auc"]:.3f}</span>'
        f'<span class="badge">📦 {report["n_baris"]:,} Reservasi</span>'
    )

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-top">Dashboard Prediksi &amp; Evaluasi · Artificial Neural Network</div>
        <h1>🏨 Prediksi Pembatalan Reservasi Hotel</h1>
        <p>Simulasikan peluang pembatalan tamu secara real-time, analisis faktor pemicu risiko,
        serta telusuri performa model dan grafik eksplorasi dataset hotel Portugal.</p>
        <div class="badge-row">
            <span class="badge">🧠 Keras ANN (64 → 32 → 1)</span>
            <span class="badge">🇵🇹 2 Hotel Portugal (2015–2017)</span>
            {badge_metrik}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_perf, tab_eda, tab_info = st.tabs(
    ["🔮 Prediksi & Simulasi", "📊 Performa & Grafik Model", "🔎 Eksplorasi Data (EDA)", "ℹ️ Arsitektur Model"]
)

NOTE_DATA = (
    '<div class="note">Grafik pada tab ini membutuhkan dataset. Letakkan <b>hotel_bookings.csv</b> '
    'di folder <b>data/</b> (sebelah app.py), lalu muat ulang halaman.</div>'
)

# ----------------------------------------------------------------------------
# TAB 1: Prediksi & Simulasi
# ----------------------------------------------------------------------------
with tab_pred:
    opt_hotel = pilihan("hotel")
    opt_meal = pilihan("meal")
    opt_country = pilihan("country")
    opt_segment = pilihan("market_segment")
    opt_deposit = pilihan("deposit_type")
    opt_customer = pilihan("customer_type")

    PRESETS = {
        "Contoh Tidak Batal": dict(
            hotel=opt_hotel[-1], lead_time=7, bulan=11, weekend=0, week=2,
            adults=1, children=0, babies=0, adr=85.0, meal=opt_meal[0],
            country="GBR" if "GBR" in opt_country else opt_country[0],
            segment="Direct" if "Direct" in opt_segment else opt_segment[0],
            deposit="No Deposit" if "No Deposit" in opt_deposit else opt_deposit[0],
            customer="Transient" if "Transient" in opt_customer else opt_customer[0],
            requests=2, repeated=True, prev_cancel=0, prev_ok=4, agent=False, company=True,
        ),
        "Contoh Risiko Sedang": dict(
            hotel=opt_hotel[0], lead_time=60, bulan=7, weekend=1, week=2,
            adults=2, children=0, babies=0, adr=105.0, meal=opt_meal[0],
            country="PRT" if "PRT" in opt_country else opt_country[0],
            segment="Online TA" if "Online TA" in opt_segment else opt_segment[0],
            deposit="No Deposit" if "No Deposit" in opt_deposit else opt_deposit[0],
            customer="Transient" if "Transient" in opt_customer else opt_customer[0],
            requests=1, repeated=False, prev_cancel=0, prev_ok=0, agent=True, company=False,
        ),
        "Contoh Batal": dict(
            hotel=opt_hotel[0], lead_time=210, bulan=8, weekend=2, week=4,
            adults=2, children=1, babies=0, adr=165.0, meal=opt_meal[0],
            country="PRT" if "PRT" in opt_country else opt_country[0],
            segment="Groups" if "Groups" in opt_segment else opt_segment[0],
            deposit="Non Refund" if "Non Refund" in opt_deposit else opt_deposit[0],
            customer="Transient" if "Transient" in opt_customer else opt_customer[0],
            requests=0, repeated=False, prev_cancel=2, prev_ok=0, agent=True, company=False,
        ),
    }

    def apply_preset(preset_data):
        st.session_state["params"] = dict(preset_data)
        st.session_state["w_hotel"] = preset_data["hotel"]
        st.session_state["w_lead_time"] = int(preset_data["lead_time"])
        st.session_state["w_bulan"] = BULAN[int(preset_data["bulan"]) - 1]
        st.session_state["w_weekend"] = int(preset_data["weekend"])
        st.session_state["w_week"] = int(preset_data["week"])
        st.session_state["w_meal"] = preset_data["meal"]
        st.session_state["w_adults"] = int(preset_data["adults"])
        st.session_state["w_children"] = int(preset_data["children"])
        st.session_state["w_babies"] = int(preset_data["babies"])
        st.session_state["w_adr"] = float(preset_data["adr"])
        st.session_state["w_requests"] = int(preset_data["requests"])
        st.session_state["w_country"] = preset_data["country"]
        st.session_state["w_segment"] = preset_data["segment"]
        st.session_state["w_deposit"] = preset_data["deposit"]
        st.session_state["w_customer"] = preset_data["customer"]
        st.session_state["w_prev_cancel"] = int(preset_data["prev_cancel"])
        st.session_state["w_prev_ok"] = int(preset_data["prev_ok"])
        st.session_state["w_repeated"] = bool(preset_data["repeated"])
        st.session_state["w_agent"] = bool(preset_data["agent"])
        st.session_state["w_company"] = bool(preset_data["company"])

    if "params" not in st.session_state:
        apply_preset(PRESETS["Contoh Risiko Sedang"])

    p_contoh = predict_many([
        PRESETS["Contoh Tidak Batal"],
        PRESETS["Contoh Risiko Sedang"],
        PRESETS["Contoh Batal"],
    ])

    judul("⚡ Contoh Data Prediksi: Batal vs Tidak Batal")
    st.caption("Klik salah satu tombol contoh di bawah untuk langsung mengisi form dan melihat hasil prediksinya.")
    ex1, ex2, ex3 = st.columns(3, gap="medium")
    with ex1:
        st.markdown(
            f'<div class="panel" style="border-left:4px solid {HIJAU};margin-bottom:0.5rem;">'
            f'<b>✅ Contoh Tidak Batal ({p_contoh[0]:.1%})</b><br>'
            f'<span style="font-size:0.84rem;opacity:0.85;">Resort Hotel · Lead time 7 hari · Direct · '
            f'No Deposit · Tamu langganan (GBR)</span></div>',
            unsafe_allow_html=True,
        )
        tombol_penuh(
            "🟢 Muat Contoh Tidak Batal",
            key="preset_tidak_batal",
            on_click=apply_preset,
            args=(PRESETS["Contoh Tidak Batal"],),
        )
    with ex2:
        st.markdown(
            f'<div class="panel" style="border-left:4px solid {KUNING};margin-bottom:0.5rem;">'
            f'<b>🟡 Contoh Risiko Sedang ({p_contoh[1]:.1%})</b><br>'
            f'<span style="font-size:0.84rem;opacity:0.85;">City Hotel · Lead time 60 hari · Online TA · '
            f'No Deposit · 1 permintaan khusus (PRT)</span></div>',
            unsafe_allow_html=True,
        )
        tombol_penuh(
            "🟡 Muat Contoh Risiko Sedang",
            key="preset_sedang",
            on_click=apply_preset,
            args=(PRESETS["Contoh Risiko Sedang"],),
        )
    with ex3:
        st.markdown(
            f'<div class="panel" style="border-left:4px solid {MERAH};margin-bottom:0.5rem;">'
            f'<b>⚠️ Contoh Batal ({p_contoh[2]:.1%})</b><br>'
            f'<span style="font-size:0.84rem;opacity:0.85;">City Hotel · Lead time 210 hari · Groups · '
            f'Non Refund · 2x batal sebelumnya (PRT)</span></div>',
            unsafe_allow_html=True,
        )
        tombol_penuh(
            "🔴 Muat Contoh Batal",
            key="preset_batal",
            on_click=apply_preset,
            args=(PRESETS["Contoh Batal"],),
        )

    with st.expander("📋 Lihat Rincian Data Contoh Prediksi (Batal vs Tidak Batal)", expanded=False):
        df_contoh = pd.DataFrame([
            {
                "Skenario": nama,
                "Hotel": d["hotel"],
                "Lead Time": f"{d['lead_time']} hari",
                "Bulan": BULAN_PENDEK[d["bulan"] - 1],
                "Segmen": d["segment"],
                "Deposit": d["deposit"],
                "ADR": f"€{d['adr']:.0f}",
                "Batal Sebelumnya": d["prev_cancel"],
                "Permintaan Khusus": d["requests"],
                "Peluang Batal": f"{prob:.1%}",
                "Prediksi Model": "BATAL" if prob > 0.5 else "TIDAK BATAL",
            }
            for (nama, d), prob in zip(PRESETS.items(), p_contoh)
        ])
        tampil_tabel(df_contoh)

    col_form, col_res = st.columns([1.05, 1.15], gap="large")

    with col_form:
        with st.form("form_prediksi"):
            judul("📝 Data Reservasi")
            t1, t2, t3 = st.tabs(["🛏️ Menginap", "👨‍👩‍👧 Tamu & Tarif", "📋 Pemesanan & Riwayat"])

            with t1:
                c1, c2 = st.columns(2)
                with c1:
                    hotel = st.selectbox("Hotel", opt_hotel, key="w_hotel")
                    lead_time = st.number_input("Jarak pesan ke kedatangan (hari)", 0, 800, key="w_lead_time")
                    bulan = st.selectbox("Bulan kedatangan", BULAN, key="w_bulan")
                with c2:
                    weekend = st.number_input("Malam akhir pekan", 0, 20, key="w_weekend")
                    week = st.number_input("Malam hari kerja", 0, 50, key="w_week")
                    meal = st.selectbox("Paket makan", opt_meal, key="w_meal")

            with t2:
                c1, c2 = st.columns(2)
                with c1:
                    adults = st.number_input("Dewasa", 0, 10, key="w_adults")
                    children = st.number_input("Anak", 0, 10, key="w_children")
                    babies = st.number_input("Bayi", 0, 10, key="w_babies")
                with c2:
                    adr = st.number_input("Tarif rata-rata per malam (EUR)", 0.0, 1000.0, key="w_adr")
                    requests = st.number_input("Jumlah permintaan khusus", 0, 5, key="w_requests")
                    country = st.selectbox("Negara asal", opt_country, key="w_country")

            with t3:
                c1, c2 = st.columns(2)
                with c1:
                    segment = st.selectbox("Segmen pasar", opt_segment, key="w_segment")
                    deposit = st.selectbox("Jenis deposit", opt_deposit, key="w_deposit")
                    customer = st.selectbox("Tipe pelanggan", opt_customer, key="w_customer")
                with c2:
                    prev_cancel = st.number_input("Pembatalan sebelumnya", 0, 30, key="w_prev_cancel")
                    prev_ok = st.number_input("Pesanan tidak batal sebelumnya", 0, 80, key="w_prev_ok")
                    repeated = st.checkbox("Tamu langganan", key="w_repeated")
                    agent = st.checkbox("Dipesan lewat agen", key="w_agent")
                    company = st.checkbox("Atas nama perusahaan", key="w_company")

            try:
                kirim = st.form_submit_button("🔮 Prediksi Sekarang", type="primary", width="stretch")
            except TypeError:
                kirim = st.form_submit_button("🔮 Prediksi Sekarang", type="primary", use_container_width=True)

        if kirim:
            if adults + children + babies == 0:
                st.error("Isi minimal satu tamu.")
            else:
                st.session_state["params"] = dict(
                    hotel=hotel,
                    lead_time=lead_time,
                    bulan=BULAN.index(bulan) + 1,
                    weekend=weekend,
                    week=week,
                    adults=adults,
                    children=children,
                    babies=babies,
                    adr=adr,
                    meal=meal,
                    country=country,
                    segment=segment,
                    deposit=deposit,
                    customer=customer,
                    requests=requests,
                    repeated=repeated,
                    prev_cancel=prev_cancel,
                    prev_ok=prev_ok,
                    agent=agent,
                    company=company,
                )

    params = st.session_state["params"]
    p = float(predict_many([params])[0])
    batal = p > 0.5

    with col_res:
        judul("📊 Hasil Prediksi")
        st.markdown(
            f'<div class="verdict" style="background:{MERAH if batal else HIJAU};">'
            f'{"⚠️ Diprediksi BATAL" if batal else "✅ Diprediksi TIDAK BATAL"}</div>',
            unsafe_allow_html=True,
        )
        tampil(grafik_gauge(p))

        malam = params["weekend"] + params["week"]
        total = params["adr"] * malam
        sub_rata = ""
        if report:
            tc = report["target_counts"]
            sub_rata = f"Rata-rata dataset: {tc[1] / sum(tc):.1%}"

        k1, k2, k3 = st.columns(3)
        k1.markdown(kartu("Peluang Batal", f"{p:.1%}", warna(p), sub_rata), unsafe_allow_html=True)
        k2.markdown(kartu("Tingkat Risiko", level(p), warna(p), "Rendah <30% · Tinggi >50%"), unsafe_allow_html=True)
        k3.markdown(
            kartu("Estimasi Nilai", f"€{total:,.0f}", None, f"{malam} malam × €{params['adr']:,.0f}"),
            unsafe_allow_html=True,
        )

        if batal and total > 0:
            st.write("")
            st.warning(
                f"Perkiraan nilai pendapatan berisiko: sekitar **€{total * p:,.0f}** "
                "(estimasi nilai × peluang batal)."
            )

    st.markdown("---")
    judul('📈 Simulasi Faktor ("Bagaimana Jika")')
    st.caption(
        "Grafik di bawah mensimulasikan perubahan satu faktor terhadap peluang pembatalan, "
        "sementara input lainnya dipertahankan sesuai data reservasi aktif."
    )

    g1, g2 = st.tabs(["⏳ Jarak Pesan & 📅 Bulan", "💳 Deposit, Segmen, Tarif & Permintaan"])

    with g1:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            lt_vals = list(range(0, 401, 10))
            probs = predict_many([{**params, "lead_time": v} for v in lt_vals])
            df_lt = pd.DataFrame({"lead_time": lt_vals, "peluang": probs})
            tampil(
                grafik_garis(
                    df_lt, "lead_time", "peluang", "Jarak pesan ke kedatangan (hari)",
                    min(params["lead_time"], 400), p,
                )
            )
            st.caption("Garis putus-putus merah = ambang batas 50%. Titik besar = posisi input Anda.")
        with c2:
            probs_m = predict_many([{**params, "bulan": m} for m in range(1, 13)])
            df_m = pd.DataFrame({"bulan": BULAN_PENDEK, "peluang": probs_m})
            tampil(grafik_batang(df_m, "bulan", "peluang", BULAN_PENDEK[params["bulan"] - 1], urut=BULAN_PENDEK))
            st.caption("Pola musiman: perbandingan peluang batal di tiap bulan kedatangan.")

    with g2:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Pengaruh Jenis Deposit**")
            probs_d = predict_many([{**params, "deposit": v} for v in opt_deposit])
            tampil(
                grafik_batang(
                    pd.DataFrame({"deposit": opt_deposit, "peluang": probs_d}),
                    "deposit", "peluang", params["deposit"], horizontal=True,
                )
            )

            st.markdown("**Pengaruh Jumlah Permintaan Khusus**")
            req_vals = list(range(0, 6))
            probs_r = predict_many([{**params, "requests": v} for v in req_vals])
            tampil(
                grafik_batang(
                    pd.DataFrame({"permintaan": [str(v) for v in req_vals], "peluang": probs_r}),
                    "permintaan", "peluang", str(params["requests"]),
                )
            )
        with c2:
            st.markdown("**Pengaruh Segmen Pasar**")
            probs_s = predict_many([{**params, "segment": v} for v in opt_segment])
            tampil(
                grafik_batang(
                    pd.DataFrame({"segmen": opt_segment, "peluang": probs_s}),
                    "segmen", "peluang", params["segment"], horizontal=True,
                )
            )

            st.markdown("**Pengaruh Tarif per Malam (EUR)**")
            adr_vals = list(range(0, 401, 10))
            probs_a = predict_many([{**params, "adr": float(v)} for v in adr_vals])
            tampil(
                grafik_garis(
                    pd.DataFrame({"adr": adr_vals, "peluang": probs_a}),
                    "adr", "peluang", "Tarif per malam (EUR)", min(params["adr"], 400), p,
                )
            )

# ----------------------------------------------------------------------------
# TAB 2: Performa & Grafik Model
# ----------------------------------------------------------------------------
with tab_perf:
    if not report:
        st.markdown(NOTE_DATA, unsafe_allow_html=True)
    else:
        rp = report["report"]
        names = ["Tidak batal", "Batal"]

        judul("🎯 Ringkasan Evaluasi pada Data Uji (20%)")
        m = st.columns(5)
        m[0].markdown(kartu("Akurasi Uji", f"{rp['accuracy']:.1%}", BIRU, f"{report['n_uji']:,} data uji"), unsafe_allow_html=True)
        m[1].markdown(kartu("Presisi (Batal)", f"{rp['Batal']['precision']:.1%}", UNGU), unsafe_allow_html=True)
        m[2].markdown(kartu("Recall (Batal)", f"{rp['Batal']['recall']:.1%}", ORANYE), unsafe_allow_html=True)
        m[3].markdown(kartu("F1-Score (Batal)", f"{rp['Batal']['f1-score']:.1%}", HIJAU), unsafe_allow_html=True)
        m[4].markdown(kartu("ROC AUC", f"{report['roc']['auc']:.3f}", MERAH), unsafe_allow_html=True)

        st.markdown("---")
        judul("📉 Kurva Training: Loss & Accuracy")
        h = report.get("history")
        if h:
            best_ep = report.get("best_epoch") or (int(np.argmin(h["val_loss"])) + 1)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                tampil(grafik_kurva(h, "loss", "Loss", best_ep))
            with c2:
                tampil(grafik_kurva(h, "accuracy", "Accuracy", best_ep))
            b = best_ep - 1
            st.caption(
                f"Total epoch: {len(h['loss'])} · Epoch terbaik (garis hijau putus-putus): {best_ep} · "
                f"Loss train {h['loss'][b]:.4f} / val {h['val_loss'][b]:.4f} · "
                f"Accuracy train {h['accuracy'][b]:.4f} / val {h['val_accuracy'][b]:.4f}"
            )
        else:
            st.info("Riwayat training per epoch belum tersedia di report.json maupun output notebook.")

        st.markdown("---")
        judul("🧩 Confusion Matrix & Kurva ROC")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            tampil(grafik_confusion(report["confusion"], names))
        with c2:
            tampil(grafik_roc(report["roc"]))

        st.markdown("---")
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            judul("📶 Sebaran Probabilitas Prediksi")
            tampil(grafik_prob(report["prob_hist"]))
            st.caption("Semakin terpisah sebaran hijau (kiri) dan merah (kanan), semakin baik pemisahan model.")
        with c2:
            judul("📋 Classification Report")
            tampil_tabel(tabel_report(rp))

            if report.get("unique"):
                judul("🧪 Evaluasi Baris Unik (Non-Duplikat)")
                ru = report["unique"]["report"]
                df_cmp = pd.DataFrame([
                    {
                        "Subset Data Uji": "Seluruh data uji",
                        "Jumlah": report["n_uji"],
                        "Akurasi": rp["accuracy"],
                        "Recall (Batal)": rp["Batal"]["recall"],
                        "F1 (Batal)": rp["Batal"]["f1-score"],
                    },
                    {
                        "Subset Data Uji": "Baris tidak ada di data latih",
                        "Jumlah": report["unique"]["n"],
                        "Akurasi": ru["accuracy"],
                        "Recall (Batal)": ru["Batal"]["recall"],
                        "F1 (Batal)": ru["Batal"]["f1-score"],
                    },
                ]).style.format({"Jumlah": "{:,}", "Akurasi": "{:.3f}", "Recall (Batal)": "{:.3f}", "F1 (Batal)": "{:.3f}"})
                tampil_tabel(df_cmp)

# ----------------------------------------------------------------------------
# TAB 3: Eksplorasi Data (EDA)
# ----------------------------------------------------------------------------
with tab_eda:
    if not report:
        st.markdown(NOTE_DATA, unsafe_allow_html=True)
    else:
        tc = report["target_counts"]
        e = st.columns(4)
        e[0].markdown(kartu("Total Reservasi", f"{report['n_baris']:,}", None, "2015–2017"), unsafe_allow_html=True)
        e[1].markdown(kartu("Status Batal", f"{tc[1]:,}", MERAH, f"{tc[1] / sum(tc):.1%} dari dataset"), unsafe_allow_html=True)
        e[2].markdown(kartu("Tidak Batal", f"{tc[0]:,}", HIJAU, f"{tc[0] / sum(tc):.1%} dari dataset"), unsafe_allow_html=True)
        e[3].markdown(kartu("Fitur Input ANN", f"{report['n_fitur']}", BIRU, "Setelah one-hot encoding"), unsafe_allow_html=True)

        st.markdown("---")
        judul("🔍 Grafik EDA Utama (Sesuai Notebook)")
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            tampil(grafik_target(tc))
        with c2:
            tampil(grafik_rate(report["deposit_rate"], "Tingkat Batal per Jenis Deposit", horizontal=True))
        with c3:
            tampil(grafik_leadtime(report["lead_sample"]))
        st.caption("Boxplot lead time menggunakan sampel acak 5.000 reservasi dari dataset.")

        st.markdown("---")
        judul("🗓️ Pola Musiman & Segmen Pemesanan")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            bulan_rate = {
                BULAN_PENDEK[i]: report["bulan_rate"][b]
                for i, b in enumerate(BULAN)
                if b in report["bulan_rate"]
            }
            tampil(grafik_rate(bulan_rate, "Tingkat Batal per Bulan Kedatangan", urut=BULAN_PENDEK))
        with c2:
            tampil(grafik_rate(report["segmen_rate"], "Tingkat Batal per Segmen Pasar", horizontal=True))

        if report.get("hotel_rate") and report.get("country_rate"):
            st.markdown("---")
            judul("🌍 Tingkat Pembatalan per Tipe Hotel & Negara Asal")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                tampil(grafik_rate(report["hotel_rate"], "Tingkat Batal per Tipe Hotel"))
            with c2:
                tampil(grafik_rate(report["country_rate"], "Tingkat Batal per Negara Asal (Top 10 + Other)", horizontal=True))

# ----------------------------------------------------------------------------
# TAB 4: Arsitektur & Tentang Model
# ----------------------------------------------------------------------------
with tab_info:
    judul("🧠 Alur Arsitektur Artificial Neural Network (ANN)")
    st.markdown(
        f"""
        <div class="arch-flow">
            <div class="arch-node"><div class="t">Input Layer</div><div class="s">{len(prep["columns"])} Fitur (Scaled)</div></div>
            <div class="arch-arrow">→</div>
            <div class="arch-node"><div class="t">Dense 64</div><div class="s">Aktivasi ReLU</div></div>
            <div class="arch-arrow">→</div>
            <div class="arch-node"><div class="t">Dropout 0.3</div><div class="s">Anti-Overfitting</div></div>
            <div class="arch-arrow">→</div>
            <div class="arch-node"><div class="t">Dense 32</div><div class="s">Aktivasi ReLU</div></div>
            <div class="arch-arrow">→</div>
            <div class="arch-node"><div class="t">Output Dense 1</div><div class="s">Sigmoid (0–1)</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(
            """
            **⚙️ Konfigurasi Training**
            - **Optimizer:** Adam (`lr = 0.001`)
            - **Loss Function:** Binary Cross-Entropy
            - **Batch Size:** 256 · **Max Epoch:** 100
            - **Validasi:** 20% dari data latih dengan *EarlyStopping* (`patience = 10`, restore bobot terbaik)
            - **Seed:** 42 untuk reprodusibilitas pembagian data
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(
            """
            **🧹 Ringkasan Preprocessing**
            - Pembagian data **80% latih : 20% uji** (*stratified*) dilakukan sebelum imputasi & scaling agar bebas *data leakage*.
            - `children` kosong diisi `0`; `country` kosong diisi modus data latih lalu diambil 10 negara terbanyak + `Other`.
            - `agent` & `company` dikonversi menjadi fitur biner `has_agent` dan `has_company`.
            - Bulan kedatangan memakai *cyclic encoding* (`sin` & `cos`).
            - Seluruh fitur numerik & hasil *one-hot encoding* distandarkan dengan `StandardScaler`.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="note"><b>Fitur yang sengaja tidak dipakai:</b> <code>reservation_status</code> dan '
        '<code>reservation_status_date</code> (mengandung kebocoran target), serta <code>assigned_room_type</code>, '
        '<code>booking_changes</code>, dan <code>required_car_parking_spaces</code> (baru tercatat setelah pemesanan).</div>',
        unsafe_allow_html=True,
    )
