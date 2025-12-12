import pandas as pd
import numpy as np

import re

def clean_numeric_column(series, patterns_to_remove=None, default_value=np.nan):
    if patterns_to_remove is None:
        patterns_to_remove = []
    
    def clean_value(value):
        if pd.isna(value):
            return default_value

        if isinstance(value, (int, float)):
            return value
        
        cleaned = str(value).strip()
        for pattern in patterns_to_remove:
            cleaned = cleaned.replace(pattern, '')
        cleaned = cleaned.strip()
        
        try:
            return float(cleaned)
        except (ValueError, TypeError):
            return default_value
    
    return series.apply(clean_value)

# Cделал с помощью DeepSeek
def extract_torque_improved(torque_series):    
    def parse_torque(value):
        if pd.isna(value):
            return {'torque_value': np.nan, 'rpm': np.nan}
        
        if isinstance(value, (int, float)):
            return {'torque_value': float(value), 'rpm': np.nan}
        
        text = str(value)
        
        # Удаляем запятые в числах перед поиском
        text_clean = re.sub(r'(\d),(\d)', r'\1\2', text)  # убираем запятые в числах
        
        # Ищем числа
        numbers = re.findall(r'\d+\.?\d*', text_clean)
        numbers = [float(num) for num in numbers]
        
        if not numbers:
            return {'torque_value': np.nan, 'rpm': np.nan}
        
        torque_val = numbers[0]
        rpm_val = numbers[-1] if len(numbers) > 1 else np.nan
        
        # Конвертируем kgm в Nm
        if 'kgm' in text.lower():
            torque_val = torque_val * 9.80665
        
        return {'torque_value': torque_val, 'rpm': rpm_val}
    
    features = torque_series.apply(parse_torque)
    
    return pd.DataFrame(features.tolist(), index=torque_series.index)

def preprocess_data(df, is_training=False):
    """Предобработка данных"""
    df_processed = df.copy()
    
    for i in range(0, len(df_processed)):
        try:
            ffil_value = float(df_processed.loc[i, 'max_power'][:-4])
            df_processed.loc[i, 'max_power'] = ffil_value

        except:
            if df_processed.loc[i, 'max_power'] in [np.nan, 'nan']:
                continue
            elif df_processed.loc[i, 'max_power'] == '0':
                ffil_value = float(df_processed.loc[i, 'max_power'])
                df_processed.loc[i, 'max_power'] = ffil_value
            else:
                df_processed.loc[i, 'max_power'] = 0

    # Удалим повторяющиеся строки
    features = [col for col in df_processed.columns if col != 'selling_price']
    df_processed = df_processed.drop_duplicates(subset=features, keep='first')

    # Обновим индексы
    df_processed = df_processed.reset_index(drop=True)

    # Обработаем колнки mileage, engine, max_power, torque
    df_processed['mileage'] = clean_numeric_column(df_processed['mileage'], patterns_to_remove=[' kmpl', ' km/kg'])
    df_processed['engine'] = clean_numeric_column(df_processed['engine'], patterns_to_remove=[' CC'])
    df_processed['max_power'] = clean_numeric_column(df_processed['max_power'], patterns_to_remove=[' bhp'])


    if 'torque' in df_processed.columns:
        df_processed = pd.concat([df_processed, extract_torque_improved(df_processed['torque'])], axis=1)

    

    # Вычленим бренд
    if 'name' in df_processed.columns:
        df_processed['brand'] = df_processed['name'].str.split().str[0]
        brand_counts = df_processed['brand'].value_counts()
        rare_brands = brand_counts[brand_counts < 5].index
        # Заменяем редкие бренды на Other
        df_processed['brand'] = df_processed['brand'].apply(lambda x: 'Other' if x in rare_brands else x)
    
    return df_processed