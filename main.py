import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title='Iris ML API')

model = joblib.load('model.joblib')
CLASS_NAMES = ['setosa', 'versicolor', 'virginica']


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get('/')
def root():
    return {'message': 'ML API is running'}


@app.post('/predict')
def predict(features: IrisFeatures):
    x = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])
    pred = int(model.predict(x)[0])
    proba = model.predict_proba(x)[0]
    return {
        'prediction': CLASS_NAMES[pred],
        'probabilities': {name: round(float(p), 3) for name, p in zip(CLASS_NAMES, proba)},
    }
