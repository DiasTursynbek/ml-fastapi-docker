import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y = True)

model = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000)),
])
model.fit(X, y)

joblib.dump(model, 'model.joblib')
print('Модель сохранена, accuracy на обучении:', round(model.score(X, y), 3))