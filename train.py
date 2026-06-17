import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Carrega dataset
df = pd.read_csv("data/titanic.csv")

# Seleciona colunas
df = df[
    [
        "Pclass",
        "Sex",
        "Age",
        "Fare",
        "Survived"
    ]
]

# Remove linhas com dados faltando
df = df.dropna()

# Converte sexo para número
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

# Variáveis de entrada
X = df[
    [
        "Pclass",
        "Sex",
        "Age",
        "Fare"
    ]
]

# Variável alvo
y = df["Survived"]

# Divide treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Cria modelo
model = RandomForestClassifier(
    random_state=42
)

# Treina
model.fit(X_train, y_train)

# Testa
predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Acurácia: {accuracy:.2%}")

# Salva modelo
joblib.dump(
    model,
    "model.pkl"
)

print("Modelo salvo em model.pkl")