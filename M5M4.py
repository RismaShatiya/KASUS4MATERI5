import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score

# ===============================
# LOAD DATA
# ===============================

@st.cache_data
def load_data():
    df = pd.read_csv("Crop_recommendation.csv")
    return df

df = load_data()

# ===============================
# PREPROCESSING
# ===============================

def remove_outliers(df, columns):
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        df = df[
            (df[col] >= Q1 - 1.5 * IQR)
            & (df[col] <= Q3 + 1.5 * IQR)
        ]

    return df

num_cols = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

df = remove_outliers(df, num_cols)

# ===============================
# TRAIN MODEL
# ===============================

X = df.drop("label", axis=1)
y = df["label"]

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(
    max_iter=1000,
)

model.fit(X_train, y_train)

# ===============================
# EVALUATION
# ===============================

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

# ===============================
# HARGA DAN BIAYA
# ===============================

price_dict = {
    'rice': 5000,
    'maize': 4000,
    'chickpea': 6000,
    'kidneybeans': 5500,
    'pigeonpeas': 4500,
    'mothbeans': 4200,
    'mungbean': 4800,
    'blackgram': 4700,
    'lentil': 5200,
    'pomegranate': 7000,
    'banana': 6500,
    'mango': 8000,
    'grapes': 9000,
    'watermelon': 3000,
    'muskmelon': 3200,
    'apple': 10000,
    'orange': 7500,
    'papaya': 6000,
    'coconut': 8500,
    'cotton': 4000,
    'jute': 3500,
    'coffee': 12000
}

cost_dict = {
    'rice': 2500,
    'maize': 2000,
    'chickpea': 3000,
    'kidneybeans': 2800,
    'pigeonpeas': 2200,
    'mothbeans': 2100,
    'mungbean': 2300,
    'blackgram': 2400,
    'lentil': 2600,
    'pomegranate': 3500,
    'banana': 3300,
    'mango': 4000,
    'grapes': 4500,
    'watermelon': 1800,
    'muskmelon': 1900,
    'apple': 5000,
    'orange': 3700,
    'papaya': 3000,
    'coconut': 4200,
    'cotton': 2200,
    'jute': 2000,
    'coffee': 6000
}

# ===============================
# SAW FUNCTION
# ===============================

def run_simulation(
    sample_input,
    w_prob=0.5,
    w_price=0.3,
    w_cost=0.2
):

    input_scaled = scaler_X.transform(sample_input)

    probs = model.predict_proba(input_scaled)

    crops = model.classes_

    prob_df = pd.DataFrame({
        "crop": crops,
        "probability": probs[0]
    })

    prob_df["price"] = (
        prob_df["crop"]
        .map(price_dict)
        .fillna(3000)
    )

    prob_df["cost"] = (
        prob_df["crop"]
        .map(cost_dict)
        .fillna(1500)
    )

    scaler_benefit = MinMaxScaler()

    prob_df[
        ["prob_norm", "price_norm"]
    ] = scaler_benefit.fit_transform(
        prob_df[
            ["probability", "price"]
        ]
    )

    scaler_cost = MinMaxScaler()

    prob_df["cost_norm"] = (
        1 -
        scaler_cost.fit_transform(
            prob_df[["cost"]]
        ).ravel()
    )

    prob_df["score"] = (
        w_prob * prob_df["prob_norm"]
        + w_price * prob_df["price_norm"]
        + w_cost * prob_df["cost_norm"]
    )

    ranking = prob_df.sort_values(
        by="score",
        ascending=False
    )

    return ranking

# ===============================
# STREAMLIT UI
# ===============================

st.set_page_config(
    page_title="Smart Farming Advisor",
    layout="wide"
)

st.title("🌱 Smart Farming Advisor")

st.markdown("""
### Sistem Pendukung Keputusan Tanaman

Input:
- Nitrogen (N)
- Fosfor (P)
- Kalium (K)
- pH tanah
- Suhu
- Kelembapan
- Curah Hujan

Output:
- Probabilitas keberhasilan tumbuh (%)
- Ranking komoditas terbaik
""")

# ===============================
# SIDEBAR INPUT
# ===============================

st.sidebar.header("Input Kondisi Lahan")

N = st.sidebar.slider("Nitrogen (N)", 0, 150, 90)
P = st.sidebar.slider("Phosphorus (P)", 0, 150, 40)
K = st.sidebar.slider("Potassium (K)", 0, 150, 40)

temperature = st.sidebar.slider(
    "Temperature",
    0.0,
    50.0,
    25.0
)

humidity = st.sidebar.slider(
    "Humidity",
    0.0,
    100.0,
    80.0
)

ph = st.sidebar.slider(
    "pH",
    0.0,
    14.0,
    6.5
)

rainfall = st.sidebar.slider(
    "Rainfall",
    0.0,
    400.0,
    200.0
)

# ===============================
# PREDIKSI
# ===============================

sample_input = pd.DataFrame([{
    "N": N,
    "P": P,
    "K": K,
    "temperature": temperature,
    "humidity": humidity,
    "ph": ph,
    "rainfall": rainfall
}])

ranking = run_simulation(sample_input)

# ===============================
# METRIK MODEL
# ===============================

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Accuracy",
        f"{acc:.4f}"
    )

with col2:
    st.metric(
        "F1 Score",
        f"{f1:.4f}"
    )

# ===============================
# TOP 5 REKOMENDASI
# ===============================

st.subheader("🏆 Top 5 Komoditas")

top5 = ranking.head(5)

st.dataframe(
    top5[
        [
            "crop",
            "probability",
            "price",
            "cost",
            "score"
        ]
    ]
)

# ===============================
# CHART
# ===============================

chart_data = top5.copy()

chart_data["Success (%)"] = (
    chart_data["probability"] * 100
)

st.bar_chart(
    chart_data.set_index("crop")[
        "Success (%)"
    ]
)

# ===============================
# REKOMENDASI UTAMA
# ===============================

best_crop = ranking.iloc[0]

st.success(
    f"""
    Tanaman yang paling direkomendasikan:
    
    🌾 {best_crop['crop'].upper()}
    
    Probabilitas Keberhasilan:
    {best_crop['probability']*100:.2f}%
    """
)

# ===============================
# TABEL SEMUA TANAMAN
# ===============================

st.subheader("Semua Ranking Tanaman")

st.dataframe(
    ranking[
        [
            "crop",
            "probability",
            "price",
            "cost",
            "score"
        ]
    ]
)



# # ===============================
# # REKOMENDASI UTAMA
# # ===============================

# best_crop = ranking.iloc[0]

# st.success(
#     f"""
#     Tanaman yang paling direkomendasikan:

#     🌾 {best_crop['crop'].upper()}

#     Probabilitas Keberhasilan:
#     {best_crop['probability']*100:.2f}%
#     """
# )

# # ===============================
# # PENGUJIAN 5 PROFIL TANAH
# # ===============================

# st.subheader("🧪 Pengujian 5 Profil Tanah")

# test_cases = [
#     {'N':90,'P':40,'K':40,'temperature':25,'humidity':80,'ph':6.5,'rainfall':200},
#     {'N':50,'P':30,'K':20,'temperature':30,'humidity':60,'ph':5.5,'rainfall':100},
#     {'N':20,'P':20,'K':20,'temperature':35,'humidity':40,'ph':4.5,'rainfall':50},
#     {'N':100,'P':80,'K':60,'temperature':22,'humidity':90,'ph':7,'rainfall':300},
#     {'N':10,'P':10,'K':10,'temperature':40,'humidity':30,'ph':8,'rainfall':20}
# ]

# if st.button("Jalankan Pengujian"):

#     for i, case in enumerate(test_cases):

#         input_df = pd.DataFrame([case])

#         hasil = run_simulation(input_df)

#         st.write(f"### Test Case {i+1}")

#         st.write("Input Tanah:")

#         st.dataframe(pd.DataFrame([case]))

#         st.write("Top 5 Rekomendasi Tanaman:")

#         st.dataframe(
#             hasil[
#                 [
#                     "crop",
#                     "probability",
#                     "price",
#                     "cost",
#                     "score"
#                 ]
#             ].head(5)
#         )

# # ===============================
# # TABEL SEMUA TANAMAN
# # ===============================

# st.subheader("Semua Ranking Tanaman")

# st.dataframe(
#     ranking[
#         [
#             "crop",
#             "probability",
#             "price",
#             "cost",
#             "score"
#         ]
#     ]
# )