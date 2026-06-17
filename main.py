from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd
import joblib

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="API de Machine Learning para prever a sobrevivência de passageiros do Titanic.",
    version="1.0.0"
)

# Carrega o modelo treinado
model = joblib.load("model.pkl")


class Passenger(BaseModel):
    pclass: int
    sex: str
    age: float
    fare: float


@app.get(
    "/",
    summary="Health Check",
    description="Verifica se a API está funcionando."
)
def home():
    return {
        "message": "Titanic ML API Online"
    }


@app.post(
    "/predict",
    summary="Predict Survival",
    description="Prevê se um passageiro sobreviveria ao desastre do Titanic."
)
def predict(passenger: Passenger):

    sex = 1 if passenger.sex.lower() == "female" else 0

    data = pd.DataFrame(
        [[
            passenger.pclass,
            sex,
            passenger.age,
            passenger.fare
        ]],
        columns=[
            "Pclass",
            "Sex",
            "Age",
            "Fare"
        ]
    )

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0]

    return {
        "prediction": (
            "Passenger would likely survive"
            if prediction == 1
            else "Passenger would likely not survive"
        ),
        "survived": bool(prediction),
        "probability_dead": round(float(probability[0]), 2),
        "probability_survived": round(float(probability[1]), 2)
    }