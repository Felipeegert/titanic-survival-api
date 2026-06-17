# Titanic Survival Prediction API

## About the Project

This project is a Machine Learning API developed with FastAPI and Scikit-Learn that predicts whether a passenger would likely survive the Titanic disaster.

The model was trained using the Titanic dataset and uses the following passenger information:

* Passenger Class (Pclass)
* Sex
* Age
* Fare

The trained model is exposed through a REST API that allows users to submit passenger data and receive a survival prediction.

---

## Technologies Used

* Python
* FastAPI
* Pandas
* Scikit-Learn
* Joblib
* Uvicorn

---

## Project Structure

```text
api-titanic-ml/
│
├── data/
│   └── titanic.csv
│
├── main.py
├── train.py
├── test_dataset.py
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Machine Learning Model

The model was trained using the Random Forest Classifier algorithm.

Training process:

1. Load Titanic dataset
2. Select relevant features
3. Handle missing values
4. Convert categorical data into numerical values
5. Split data into training and testing sets
6. Train the model
7. Evaluate accuracy
8. Save the trained model using Joblib

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd api-titanic-ml
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the API

Start the server:

```bash
python -m uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## API Endpoints

### GET /

Checks whether the API is running.

Response:

```json
{
  "message": "Titanic ML API Online"
}
```

---

### POST /predict

Predicts whether a passenger would survive.

Request:

```json
{
  "pclass": 1,
  "sex": "female",
  "age": 25,
  "fare": 100
}
```

Response:

```json
{
  "prediction": "Passenger would likely survive",
  "survived": true,
  "probability_dead": 0.08,
  "probability_survived": 0.92
}
```

---

## Training the Model

To retrain the model:

```bash
python train.py
```

This will generate a new:

```text
model.pkl
```

which will automatically be used by the API.

---

## Learning Objectives

This project was developed to practice:

* Data preprocessing
* Machine Learning fundamentals
* Classification models
* REST API development
* Model serialization
* API documentation with Swagger

---

## Author

Felipe Costa

Computer Science Student | Backend Development | Machine Learning Enthusiast
