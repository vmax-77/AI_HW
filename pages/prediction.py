import streamlit as st

import pandas as pd
import numpy as np

import pickle
import joblib

from config import MODEL_PATH

@st.cache_resource
def load_model(model_path=MODEL_PATH):
    """Загрузка модели"""
    try:
        model = joblib.load(model_path)
        return model
    except:
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            return model
        except:
            st.error(f"Модель не найдена по пути: {model_path}")
            return None
        
@st.cache_data
def make_predictions(_model, data):
    """Предсказание цен с использованием загруженной модели"""
    try:
        # Предсказание
        predictions = _model.predict(data)
        predictions = np.maximum(predictions, 0)
        
        # Возвращаем DataFrame с предсказаниями
        result_df = data.copy()
        result_df['predicted_price'] = predictions
        result_df['predicted_price'] = result_df['predicted_price'].round(2)
        
        return result_df
    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")
        return None

st.header("Прогноз цены авто")

def main():

    # Загрузка или создание модели
    model = load_model()

    if model is None:
        st.warning("Модель не загружена. Пожалуйста, проверьте путь к файлу модели.")
    else:
        # Получаем данные из session_state или запрашиваем загрузку
        if 'cars_data' in st.session_state and st.session_state.cars_data:
            data = pd.DataFrame(st.session_state.cars_data)
            
            st.write("### Данные для предсказания:")
            st.dataframe(data)
            
            if st.button("Сделать прогноз"):
                with st.spinner("Выполняется предсказание..."):
                    predictions_df = make_predictions(model, data)
                    
                    if predictions_df is not None:
                        st.success("Прогноз выполнен успешно!")
                        
                        # Показываем результаты
                        st.write("### Результаты прогноза:")
                        st.dataframe(predictions_df[['predicted_price']])
                        
                        # Кнопка скачивания
                        csv = predictions_df.to_csv(index=False, encoding='utf-8-sig')
                        st.download_button(
                            label="Скачать результаты",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
        else:
            st.warning("Нет данных для предсказания. Перейдите на страницу 'Загрузка данных' и добавьте автомобили.")

    with st.sidebar:
        # Статус
        if 'cars_data' in st.session_state:
            st.caption(f"📊 {len(st.session_state.cars_data)} авто")
        
        # Действия
        if st.button("🔄 Обновить"):
            st.rerun()

    # Подпись
    st.caption("ML HW1")

if __name__ == "__main__":
    main()