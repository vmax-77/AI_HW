# Car Price Predictor

Веб-приложение для предсказания рыночной стоимости автомобилей на основе их характеристик.

**ВАЖНО!**: \
Проект носит учебный характер.

## Описание

Сервис помогает предсказывать рыночную стоимость автомобилей (предположительно для индийского рынка) на основе их технических характеристик.

## Быстрый старт

### Установка

1. Клонируйте репозиторий:
```bash
git clone <your-repo-url>
cd car_price_predictor
```

2. Создайте виртуальное окружение:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# или
.venv\Scripts\activate     # Windows
```

3. Установите зависимости:
```bash
pip install -r requirements.txt
```

4. Запустите приложение:
```bash
streamlit run app.py
```

Приложение откроется в браузере по адресу: `http://localhost:8501`

## Структура проекта

```
car_price_predictor/
├── AI_HW1.ipynb                # Ноутбук с анализом и обучением модели
├── app.py                      # Главная страница сервиса
├── config.py                   # Конфигурационный файл
├── requirements.txt            # Зависимости Python
├── README.md                   # Документация
├── data/                       # Данные
│   ├── cars_train.csv          # Исходные данные для обучения
│   └── preprocessing.py        # Модуль предобработки данных
├── models/                     # Модели машинного обучения
│   └── car_price_model.pickle  # Обученная модель Ridge Regression (pipeline)
└── pages/                      # Страницы Streamlit приложения
    ├── data_loading.py         # Загрузка данных
    ├── eda.py                  # Exploratory Data Analysis
    ├── model_info.py           # Информация о модели
    └── prediction.py           # Прогнозирование цены
```