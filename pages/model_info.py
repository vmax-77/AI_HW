import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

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


st.header("Информация о модели")
    
def get_feature_names_after_encoding(model):
    """
    Получить имена признаков после препроцессинга.
    """
    feature_names = []
    
    if hasattr(model, 'named_steps') and 'preprocessor' in model.named_steps:
        preprocessor = model.named_steps['preprocessor']
        
        if hasattr(preprocessor, 'get_feature_names_out'):
            try:
                feature_names = list(preprocessor.get_feature_names_out())
                return feature_names
            except Exception as e:
                st.warning(f"Не удалось получить feature_names: {e}")
    
    return feature_names

def get_model_coefficients(model):
    """
    Получить коэффициенты модели.
    """
    coefficients = None
    
    if hasattr(model, 'named_steps') and 'ridge' in model.named_steps:
        ridge = model.named_steps['ridge']
        if hasattr(ridge, 'coef_'):
            coefficients = ridge.coef_
    elif hasattr(model, 'coef_'):
        coefficients = model.coef_
    
    return coefficients

def plot_top_coefficients(feature_names, coefficients, top_n=30):
    """
    Построить график топ-N коэффициентов.
    """
    if not feature_names or coefficients is None:
        return None, None

    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    })
    
    # Сортируем по абсолютному значению
    coef_df = coef_df.sort_values('abs_coefficient', ascending=False)
    
    # Берем n значений для графика
    top_df = coef_df.head(top_n).copy()
    top_df = top_df.sort_values('coefficient', ascending=True)
    
    # Создаем график
    fig, ax = plt.subplots(figsize=(18, 12))
    
    # Цвета в зависимости от знака
    colors = ['darkred' if coef < 0 else 'grey' for coef in top_df['coefficient']]
    
    # Горизонтальные бары
    y_positions = range(len(top_df))
    bars = ax.barh(y_positions, top_df['coefficient'], 
                   color=colors, height=0.7, edgecolor='black')
    
    # Настройка осей
    ax.set_yticks(y_positions)
    
    # Укорачиваем длинные имена для читаемости
    short_names = []
    for name in top_df['feature']:
        if len(name) > 40:
            short_names.append(name[:37] + '...')
        else:
            short_names.append(name)
    
    ax.set_yticklabels(short_names, fontsize=14)
    ax.set_xlabel('Коэффициент', fontsize=14, fontweight='bold')
    
    # Определяем заголовок
    if top_n < len(coef_df):
        title = f'Топ-{top_n} самых влиятельных признаков (из {len(coef_df)})'
    else:
        title = f'Все коэффициенты модели ({len(coef_df)} признаков)'
    
    ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
    
    # Вертикальная линия на 0
    ax.axvline(x=0, color='black', linewidth=2, alpha=0.7)
    
    # Добавляем значения коэффициентов
    max_abs_coef = max(abs(top_df['coefficient'])) if len(top_df) > 0 else 1
    for i, (coef, orig_name) in enumerate(zip(top_df['coefficient'], top_df['feature'])):
        # Форматируем значение
        value_text = f'{coef:+.2f}'
        
        # Позиция текста
        if coef >= 0:
            x_pos = coef + 0.01 * max_abs_coef
            ha = 'left'
            color = 'darkgrey'
        else:
            x_pos = 0.15 * max_abs_coef
            ha = 'right'
            color = 'darkred'
        
        # Добавляем текст
        ax.text(x_pos, i, value_text,
                va='center', ha=ha,
                color=color, fontweight='bold', fontsize=14)
    
    # Улучшаем читаемость
    ax.tick_params(axis='y', labelsize=9)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Легенда
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='grey', edgecolor='black', label='Увеличивает цену'),
        Patch(facecolor='darkred', edgecolor='black', label='Уменьшает цену')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=18)
    
    plt.tight_layout()
    
    return fig, coef_df

def analyze_feature_groups(feature_names, coefficients):
    """
    Анализировать группы признаков.
    """
    if not feature_names or coefficients is None:
        return None
    
    # Автоматически определяем группы по префиксам
    groups = {}
    
    for feature, coef in zip(feature_names, coefficients):
        # Определяем тип признака
        if '_' in feature:
            # Категориальный признак с OneHotEncoding
            parts = feature.split('_')
            if len(parts) >= 2:
                group_name = parts[0]
                category = '_'.join(parts[1:])
            else:
                group_name = 'other'
                category = feature
        else:
            # Числовой признак
            group_name = 'numeric'
            category = feature
        
        if group_name not in groups:
            groups[group_name] = {
                'features': [],
                'coefficients': [],
                'categories': []
            }
        
        groups[group_name]['features'].append(feature)
        groups[group_name]['coefficients'].append(coef)
        groups[group_name]['categories'].append(category)
    
    # Создаем DataFrame для отображения
    group_data = []
    
    for group_name, data in groups.items():
        coefs = data['coefficients']
        group_data.append({
            'Группа': group_name,
            'Кол-во признаков': len(data['features']),
            'Средний коэф.': np.mean(coefs),
            'Общее влияние': np.sum(np.abs(coefs)),
            'Мин. коэф.': min(coefs),
            'Макс. коэф.': max(coefs),
            'Пример признака': data['features'][0] if data['features'] else ''
        })
    
    return pd.DataFrame(group_data).sort_values('Общее влияние', ascending=False)

def main():
    """Основная функция страницы"""
    
    # Загрузка модели
    with st.spinner("Загружаем модель..."):
        model = load_model()
    
    if model is None:
        st.error("Не удалось загрузить модель.")
        return
    
    # Получаем информацию о модели
    feature_names = get_feature_names_after_encoding(model)
    coefficients = get_model_coefficients(model)
    
    if coefficients is None:
        st.error("Не удалось получить коэффициенты модели.")
        return
    
    # Основная информация
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Всего признаков", len(coefficients))
    
    with col2:
        positive = sum(1 for c in coefficients if c > 0)
        st.metric("Увеличивают цену", positive)
    
    with col3:
        negative = sum(1 for c in coefficients if c < 0)
        st.metric("Уменьшают цену", negative)
    
    with col4:
        zero = sum(1 for c in coefficients if abs(c) < 0.0001)
        st.metric("Нулевые влияния", zero)
    
    # Информация о модели
    st.info(f"""
    **Модель:** Ridge Regression  
    **Коэффициентов:** {len(coefficients)}  
    **OneHotEncoding:** {'Да' if any('_' in name for name in feature_names) else 'Нет'}
    """)
    
    # Настройка отображения
    st.header("Визуализация коэффициентов")
    
    # Выбор количества признаков для отображения
    max_features = len(coefficients)
    default_top_n = min(30, max_features)
    
    top_n = st.slider(
        "Сколько самых влиятельных признаков показать:",
        min_value=10,
        max_value=max_features,
        value=default_top_n,
        step=5,
        help="Выберите количество признаков для отображения на графике"
    )
    
    # Основной график
    fig, coef_df = plot_top_coefficients(feature_names, coefficients, top_n)
    
    if fig:
        st.pyplot(fig)
        
        # Пояснения
        st.markdown("""
        ### 💡 Как интерпретировать график:
        
        - 🟢 **Зеленые бары (справа от нуля)** - признак увеличивает цену автомобиля
        - 🔴 **Красные бары (слева от нуля)** - признак уменьшает цену автомобиля
        - 📏 **Длина бара** - сила влияния на цену
        - 🔤 **Имена признаков**:
          - `brand_BMW`, `fuel_Diesel` - категориальные признаки (OneHotEncoding)
          - `year`, `km_driven` - числовые признаки
        """)
    
    # Таблица со всеми коэффициентами
    st.header("📋 Детальная таблица коэффициентов")
    
    # Сортировка таблицы
    sort_option = st.radio(
        "Сортировать таблицу по:",
        ["Абсолютному влиянию", "Положительному влиянию", "Отрицательному влиянию", "Имени признака"],
        horizontal=True
    )
    
    display_df = coef_df.copy()
    
    if sort_option == "Абсолютному влиянию":
        display_df = display_df.sort_values('abs_coefficient', ascending=False)
    elif sort_option == "Положительному влиянию":
        display_df = display_df.sort_values('coefficient', ascending=False)
    elif sort_option == "Отрицательному влиянию":
        display_df = display_df.sort_values('coefficient', ascending=True)
    else:  # По имени
        display_df = display_df.sort_values('feature')
    
    # Форматируем значения
    display_df['coefficient'] = display_df['coefficient'].round(6)
    
    # Добавляем столбец с описанием влияния
    def get_influence_description(coef):
        if abs(coef) < 0.0001:
            return "🟡 Незначительное"
        elif coef > 0:
            return "🟢 Увеличивает цену"
        else:
            return "🔴 Уменьшает цену"
    
    display_df['Влияние'] = display_df['coefficient'].apply(get_influence_description)
    
    # Показываем таблицу
    st.dataframe(
        display_df[['feature', 'coefficient', 'Влияние']].rename(
            columns={'feature': 'Признак', 'coefficient': 'Коэффициент'}
        ),
        use_container_width=True,
        height=600
    )
    
    # Кнопка скачивания
    csv = display_df[['feature', 'coefficient']].to_csv(index=False)
    st.download_button(
        label="📥 Скачать таблицу коэффициентов (CSV)",
        data=csv,
        file_name="ridge_coefficients.csv",
        mime="text/csv"
    )
    
    # Анализ групп признаков
    with st.expander("🔬 Анализ групп признаков"):
        st.write("### Группировка признаков")
        
        group_df = analyze_feature_groups(feature_names, coefficients)
        
        if group_df is not None:
            st.dataframe(
                group_df,
                use_container_width=True
            )
            
            st.markdown("""
            **Пояснение по группам:**
            - **numeric** - числовые признаки (год, пробег, мощность и т.д.)
            - **brand**, **fuel**, **transmission** и т.д. - категориальные признаки с OneHotEncoding
            - **Общее влияние** - сумма абсолютных значений коэффициентов в группе
            """)
    
    # Техническая информация
    with st.expander("🔧 Технические детали"):
        st.write("### Информация о модели")
        
        # Показываем структуру модели
        if hasattr(model, 'named_steps'):
            st.write("**Структура pipeline:**")
            for name, step in model.named_steps.items():
                st.write(f"- **{name}**: {type(step).__name__}")
        
        # Показываем параметры Ridge
        if hasattr(model, 'named_steps') and 'ridge' in model.named_steps:
            ridge = model.named_steps['ridge']
            st.write("**Параметры Ridge Regression:**")
            
            params_to_show = ['alpha', 'fit_intercept', 'normalize', 'copy_X', 
                            'max_iter', 'tol', 'solver', 'random_state']
            
            for param in params_to_show:
                if hasattr(ridge, param):
                    value = getattr(ridge, param)
                    st.write(f"- {param}: `{value}`")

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
