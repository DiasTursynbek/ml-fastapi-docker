import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Где MLflow хранит эксперименты (файл SQLite в папке проекта)
mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('iris-classification')

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

params = {'C': 1.0, 'max_iter': 1000}

with mlflow.start_run(run_name='logreg-baseline'):
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(C=params['C'], max_iter=params['max_iter'])),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mlflow.log_params(params)
    mlflow.log_metric('accuracy', accuracy_score(y_test, y_pred))
    mlflow.log_metric('f1_macro', f1_score(y_test, y_pred, average='macro'))

    # Сохраняем модель в MLflow и регистрируем её под именем iris-logreg
    mlflow.sklearn.log_model(model, name='model', registered_model_name='iris-logreg')

# Файл для API остаётся таким же, как раньше
joblib.dump(model, 'model.joblib')
print('Готово: эксперимент записан, модель зарегистрирована.')
