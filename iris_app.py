import streamlit as st
import pickle
import numpy as np
from tensorflow import keras

# ==========================
# Page Config
# ==========================
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ==========================
# Custom Styling
# ==========================
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(160deg, #f7f9fc 0%, #eef2f7 100%);
        }
        .hero {
            text-align: center;
            padding: 1.2rem 0 0.4rem 0;
        }
        .hero h1 {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
            background: linear-gradient(90deg, #6a5acd, #4b7bec);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero p {
            color: #6b7280;
            font-size: 0.95rem;
        }
        .result-card {
            background: white;
            border-radius: 16px;
            padding: 1.5rem;
            text-align: center;
            box-shadow: 0 6px 24px rgba(75, 123, 236, 0.15);
            border: 1px solid #eef0f5;
        }
        .result-card .species {
            font-size: 1.8rem;
            font-weight: 800;
            color: #4b7bec;
            margin: 0.3rem 0;
        }
        .conf-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: #374151;
            margin-bottom: 2px;
        }
        div.stButton > button {
            width: 100%;
            background: linear-gradient(90deg, #6a5acd, #4b7bec);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.6rem;
            font-weight: 700;
            font-size: 1rem;
            transition: 0.2s;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(75, 123, 236, 0.35);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================
# Load deployment bundle (cached)
# ==========================
@st.cache_resource
def load_bundle():
    with open("iris_deployment_bundle.pkl", "rb") as file:
        bundle = pickle.load(file)
    model = keras.models.model_from_json(bundle["model_json"])
    model.set_weights(bundle["model_weights"])
    return model, bundle["scaler"], bundle["label_encoder"]


model, scaler, label_encoder = load_bundle()

# Emoji per spesies (fallback ke 🌸 kalau nama tak dikenal)
SPECIES_META = {
    "setosa": {"emoji": "🌱", "desc": "Kelopak kecil, mudah dibedakan"},
    "versicolor": {"emoji": "🌸", "desc": "Ukuran menengah, warna ungu-biru"},
    "virginica": {"emoji": "🌺", "desc": "Kelopak besar dan lebar"},
}


def species_meta(name):
    key = name.lower().replace("iris-", "").strip()
    return SPECIES_META.get(key, {"emoji": "🌸", "desc": ""})


# ==========================
# Prediction Function
# ==========================
def make_prediction(features):
    input_array = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(input_array)
    probability = model.predict(X_scaled, verbose=0)[0]
    class_index = int(np.argmax(probability))
    prediction = label_encoder.inverse_transform([class_index])[0]
    return prediction, probability


# ==========================
# Sidebar
# ==========================
with st.sidebar:
    st.markdown("### ℹ️ Tentang Aplikasi")
    st.write(
        "Model neural network untuk mengklasifikasikan bunga Iris "
        "berdasarkan 4 ukuran morfologinya."
    )
    st.divider()
    st.markdown("#### 📏 Panduan Ukuran")
    st.caption(
        "- **Sepal**: kelopak pelindung bagian luar\n"
        "- **Petal**: mahkota bunga bagian dalam\n\n"
        "Semua ukuran dalam sentimeter (cm)."
    )
    st.divider()
    st.markdown("#### 🎯 Contoh Cepat")
    if st.button("Isi contoh Setosa"):
        st.session_state.update(
            {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2}
        )
    if st.button("Isi contoh Virginica"):
        st.session_state.update(
            {"sl": 6.7, "sw": 3.3, "pl": 5.7, "pw": 2.5}
        )

# ==========================
# Main Interface
# ==========================
st.markdown(
    """
    <div class="hero">
        <h1>🌸 Iris Flower Classifier</h1>
        <p>Masukkan ukuran bunga untuk memprediksi spesiesnya</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Default values via session_state
for k, v in {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2}.items():
    st.session_state.setdefault(k, v)

st.markdown("#### 🌿 Sepal")
c1, c2 = st.columns(2)
with c1:
    sepal_length = st.slider(
        "Sepal Length (cm)", 0.0, 10.0, key="sl", step=0.1
    )
with c2:
    sepal_width = st.slider(
        "Sepal Width (cm)", 0.0, 10.0, key="sw", step=0.1
    )

st.markdown("#### 🌸 Petal")
c3, c4 = st.columns(2)
with c3:
    petal_length = st.slider(
        "Petal Length (cm)", 0.0, 10.0, key="pl", step=0.1
    )
with c4:
    petal_width = st.slider(
        "Petal Width (cm)", 0.0, 10.0, key="pw", step=0.1
    )

st.write("")
predict = st.button("🔮 Prediksi Spesies")

# ==========================
# Result
# ==========================
if predict:
    features = [sepal_length, sepal_width, petal_length, petal_width]
    prediction, probability = make_prediction(features)
    meta = species_meta(str(prediction))
    confidence = float(np.max(probability)) * 100

    st.write("")
    st.markdown(
        f"""
        <div class="result-card">
            <div style="font-size:3rem;">{meta['emoji']}</div>
            <div style="color:#6b7280;font-size:0.85rem;">Prediksi Spesies</div>
            <div class="species">{prediction}</div>
            <div style="color:#9ca3af;font-size:0.85rem;">{meta['desc']}</div>
            <div style="margin-top:0.6rem;color:#4b7bec;font-weight:700;">
                Confidence: {confidence:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("##### 📊 Probabilitas per Kelas")
    classes = label_encoder.inverse_transform(np.arange(len(probability)))
    ranked = sorted(zip(classes, probability), key=lambda x: x[1], reverse=True)
    for cls, prob in ranked:
        st.markdown(
            f"<div class='conf-label'><span>{cls}</span>"
            f"<span>{prob*100:.1f}%</span></div>",
            unsafe_allow_html=True,
        )
        st.progress(float(prob))
