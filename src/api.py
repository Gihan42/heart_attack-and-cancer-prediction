# api.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from src.cancer_predictor import CancerPredictor
from src.heart_attack_prediction import HeartAttackPredictor

app = FastAPI()

# Allow CORS for frontend applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PatientData(BaseModel):
    Age: int
    Gender: int
    BMI: float
    Smoking: int
    GeneticRisk: int
    PhysicalActivity: float
    AlcoholIntake: float
    CancerHistory: int

class HeartPatient(BaseModel):
    age: int
    sex: int
    cp: int  #Chest Pain Type
    trtbps: int #Resting Blood Pressure in mmHg
    chol: int #Serum Cholesterol in mg/d
    fbs: int #Fasting Blood Sugar > 120 mg/dl
    restecg: int #Resting Electrocardiographic results
    thalach: int  #Maximum Heart Rate Achieved
    exang: int    # Exercise Induced Angina
    oldpeak: float # ST depression induced
    slope: int    # Slope of the peak exercise ST segment
    ca: int       # Number of Major Vessels Colored by Fluoroscopy
    thal: int     # Thalassemia Stress Test Result

# Initialize predictors
try:
    cancer_predictor = CancerPredictor(
        data_path='src/cancer_dataset/The_Cancer_data_1500_V2.csv')
    heart_predictor = HeartAttackPredictor(
        data_path='src/heart_attack_dataset/heart.csv')
except Exception as e:
    print(f"Error initializing predictors: {e}")

@app.get("/")
def read_root():
    return {"status": "Cancer & Heart Attack Prediction API is running"}

@app.post("/predict/cancer")
async def predict_cancer_risk(patient: PatientData):
    try:
        input_features = {
            'Age': patient.Age,
            'Gender': patient.Gender,
            'BMI': patient.BMI,
            'Smoking': patient.Smoking,
            'GeneticRisk': patient.GeneticRisk,
            'PhysicalActivity': patient.PhysicalActivity,
            'AlcoholIntake': patient.AlcoholIntake,
            'CancerHistory': patient.CancerHistory
        }
        result = cancer_predictor.predict(input_features)
        return {
            "status": "success",
            "prediction": result['prediction'],
            "probability": result['probability'],
            "interpretation": result['interpretation']
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.post("/predict/heart-attack")
async def predict_heart_attack(patient: HeartPatient):
    try:
        input_features = {
            'age': patient.age,
            'sex': patient.sex,
            'cp': patient.cp,
            'trtbps': patient.trtbps,
            'chol': patient.chol,
            'fbs': patient.fbs,
            'restecg': patient.restecg,
            'thalachh': patient.thalach,  # Map to internal name
            'exng': patient.exang,         # Map to internal name
            'oldpeak': patient.oldpeak,
            'slp': patient.slope,          # Map to internal name
            'caa': patient.ca,             # Map to internal name
            'thall': patient.thal          # Map to internal name
        }
        result = heart_predictor.predict(input_features)
        return {
            "status": "success",
            "prediction": result['prediction'],
            "probability": result['probability'],
            "interpretation": result['interpretation']
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }