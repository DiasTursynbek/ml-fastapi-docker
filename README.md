# ML API: Iris classifier with FastAPI and Docker

Logistic Regression trained on the Iris dataset (scikit-learn), served as a REST API with FastAPI and packaged in Docker.

## Files

- `train.py` — trains the model and saves it to `model.joblib`
- `main.py` — FastAPI application (`GET /`, `POST /predict`)
- `requirements.txt` — Python dependencies
- `Dockerfile` — container instructions

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs (Swagger UI).

## Run in Docker

```bash
docker build -t ml-fastapi-docker .
docker run -p 8000:8000 ml-fastapi-docker
```

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Response:

```json
{"prediction": "setosa", "probabilities": {"setosa": 0.97, "versicolor": 0.03, "virginica": 0.0}}
```
