import os

import requests
import streamlit as st

# Адрес API. Локально это localhost, в Docker Compose будет имя сервиса api
API_URL = os.getenv('API_URL', 'http://127.0.0.1:8000')

st.set_page_config(page_title='Iris classifier', page_icon='🌸')
st.title('Iris classifier')
st.write('Введите размеры цветка и нажмите кнопку. Предсказание делает API на FastAPI.')

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input('Sepal length (см)', min_value=0.0, max_value=10.0, value=5.1, step=0.1)
    sepal_width = st.number_input('Sepal width (см)', min_value=0.0, max_value=10.0, value=3.5, step=0.1)
with col2:
    petal_length = st.number_input('Petal length (см)', min_value=0.0, max_value=10.0, value=1.4, step=0.1)
    petal_width = st.number_input('Petal width (см)', min_value=0.0, max_value=10.0, value=0.2, step=0.1)

if st.button('Предсказать'):
    payload = {
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width,
    }
    try:
        response = requests.post(f'{API_URL}/predict', json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        st.error(f'Не удалось получить ответ от API: {error}')
    else:
        st.success(f"Вид цветка: {result['prediction']}")
        st.json(result['probabilities'])
