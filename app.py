from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI()

# Load model dan encoder
model = joblib.load("model_kelulusan.pkl")
le = joblib.load("label_encoder.pkl")

@app.get("/")
def home():
    return {
        "message": "API Prediksi Kelulusan Mahasiswa"
    }

@app.post("/predict")
def predict(data: dict):

    data_baru = pd.DataFrame({
        'kehadiran': [data['kehadiran']],
        'tugas': [data['tugas']],
        'uts': [data['uts']],
        'uas': [data['uas']]
    })

    hasil = model.predict(data_baru)

    prediksi = le.inverse_transform(hasil)

    return {
        "prediksi": prediksi[0]
    }