import streamlit as st

import pandas as pd
import numpy as np

from data import preprocessing

st.header("Загрузка данных")

# Выбор способа ввода
input_method = st.radio(
    "Выберите способ ввода данных:",
    ["Загрузить CSV файл", "Ввести данные вручную"]
)

if input_method == "Загрузить CSV файл":
    # Загрузка данных
    uploaded_file = st.file_uploader("Загрузите CSV файл", type=['csv'])

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Исходные данные из CSV:")
        st.dataframe(data.head())

        # Предобработка
        data = preprocessing.preprocess_data(data)

        st.write("### Данные после предобработки:")
        st.dataframe(data.head())

        # Сохраняем в session_state
        if 'cars_data' not in st.session_state:
            st.session_state.cars_data = []
    
        # Добавляем все строки
        for _, row in data.iterrows():
            # Берем только нужные колонки для модели
            car_dict = {
                "brand": row.get('brand', 'Unknown'),
                "year": row.get('year', 0),
                "km_driven": row.get('km_driven', 0),
                "fuel": row.get('fuel', 'Unknown'),
                "seller_type": row.get('seller_type', 'Unknown'),
                "transmission": row.get('transmission', 'Unknown'),
                "owner": row.get('owner', 'Unknown'),
                "mileage": row.get('mileage', 0),
                "engine": row.get('engine', 0),
                "max_power": row.get('max_power', 0),
                "torque_value": row.get('torque_value', 0),
                "rpm": row.get('rpm', 0),
                "seats": row.get('seats', 5)
            }
            st.session_state.cars_data.append(car_dict)
    
        st.success(f"Загружено {len(data)} автомобилей из CSV!")
    else:
        st.write("Пожалуйста, загрузите CSV-файл.")

else:
    # Создаем форму
    with st.form("car_data_form"):

        brand = st.selectbox(
            "Бренд",
            ['Audi', 'BMW', 'Chevrolet', 'Datsun', 'Fiat',
                'Ford', 'Honda', 'Hyundai', 'Jeep', 'Mahindra',
                'Maruti', 'Mercedes-Benz', 'Nissan', 'Renault',
                'Skoda', 'Tata', 'Toyota', 'Volkswagen', 'Other']
        )

        year = st.slider("Год выпуска", 1983, 2020)
        
        km_driven = st.slider("Пробег", 0, 2_360_457)
        
        fuel = st.selectbox(
            "Тип топлива",
            ["Diesel", "Petrol", "LPG", "CNG"]
        )

        seller_type = st.selectbox(
            "Тип продавца",
            ["Individual", "Dealer", "Trustmark Dealer"]
        )

        transmission = st.selectbox(
            "Коробка передач",
            ["Manual", "Automatic"]
        )

        owner = st.selectbox(
            "Количество предыдущих владельцев",
            ["First Owner", "Second Owner", "Third Owner",
                "Fourth & Above Owner", "Test Drive Car"]
        )

        mileage = st.slider("Расход топлива (км/л или км/кг)", 0, 30)

        engine = st.slider("Объем двигателя (см³)", 600, 3700)
        
        max_power = st.slider("Мощность двигателя, л.с.)", 0, 400)
        
        torque_value = st.slider("Крутящий момент (Нм или кгс·м)", 40, 3800)

        rpm = st.slider("Количество оборотов в минуту)", 500, 21800)

        seats = st.selectbox(
            "Количество посадочных мест",
            ["2", "4", "5", "6", "7", "8", "9", "10", "14"]
        )
        
        # Кнопка добавления
        submitted = st.form_submit_button("Добавить автомобиль")
        
        if submitted:
            # Инициализируем список в session_state, если его нет
            if 'cars_data' not in st.session_state:
                st.session_state.cars_data = []
            
            # Добавляем данные
            new_car = {
                "brand": brand,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque_value": torque_value,
                "rpm": rpm,
                "seats": seats,
            }
            
            st.session_state.cars_data.append(new_car)
            st.success(f"Автомобиль добавлен! Всего: {len(st.session_state.cars_data)}")
    
    # Показываем накопленные данные
    if 'cars_data' in st.session_state and st.session_state.cars_data:
        st.write("### Список добавленных автомобилей:")
        data = pd.DataFrame(st.session_state.cars_data)
        st.dataframe(data, use_container_width=True)
        
        # Кнопки управления
        col1, col2, col3 = st.columns(3)
        
        with col1:
            csv_data = data.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                "Скачать CSV",
                csv_data,
                file_name="автомобили.csv",
                mime="text/csv"
            )
        
        with col2:
            if st.button("Очистить список"):
                st.session_state.cars_data = []
                st.rerun()
        
        with col3:
            if st.button("Сделать прогноз"):
                st.success("Для того, чтобы сделать прогноз перейдите на вкладку прогноз")

with st.sidebar:
    # Статус
    if 'cars_data' in st.session_state:
        st.caption(f"📊 {len(st.session_state.cars_data)} авто")
    
    # Действия
    if st.button("🔄 Обновить"):
        st.rerun()

    # Подпись
    st.caption("ML HW1")