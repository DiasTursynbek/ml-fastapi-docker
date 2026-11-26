# ML system: Iris classifier with FastAPI, Streamlit, MLflow and Docker

Logistic Regression trained on the Iris dataset (scikit-learn). The project covers the full path of the model:

- **Training and tracking** with MLflow: experiment, parameters, metrics, model artifact.
- **Model Registry** in MLflow: the model is registered as `iris-logreg` with a version number.
- **API** with FastAPI: `GET /` and `POST /predict`.
- **Frontend** with Streamlit: a form that calls the API.
- **Docker Compose**: the API and the frontend start together.

## Files

- `train.py` — trains the model, logs it to MLflow, registers it, saves `model.joblib` for the API
- `main.py` — FastAPI application (`GET /`, `POST /predict`)
- `app.py` — Streamlit interface that calls `POST /predict`
- `Dockerfile` — image for the API
- `Dockerfile.frontend` — image for the Streamlit interface
- `docker-compose.yml` — starts both services
- `requirements.txt` — dependencies for the API and training
- `requirements-frontend.txt` — dependencies for the interface

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt -r requirements-frontend.txt
python train.py
uvicorn main:app --reload          # API on http://127.0.0.1:8000
streamlit run app.py               # interface on http://127.0.0.1:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # MLflow on http://127.0.0.1:5000
```

## Run with Docker Compose

```bash
docker compose up --build
```

- API: http://127.0.0.1:8000/docs
- Interface: http://127.0.0.1:8501

Stop with `docker compose down`.

## MLflow

- Experiment: `iris-classification`
- Run: `logreg-baseline` (parameters `C`, `max_iter`; metrics `accuracy`, `f1_macro`; model artifact `model`)
- Registered model: `iris-logreg`, version 1

`mlflow.db` and `mlruns/` are created by `train.py` and are not stored in Git.

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Response:

```json
{"prediction": "setosa", "probabilities": {"setosa": 0.98, "versicolor": 0.02, "virginica": 0.0}}
```
