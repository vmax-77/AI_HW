import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Настройки
plt.style.use('seaborn-v0_8-darkgrid')

def main():
    st.title("EDA - Анализ данных")
    
    try:
        # Загрузка данных
        data = pd.read_csv("data/cars_train.csv")
        data = data.drop('Unnamed: 0', axis=1)
        st.success(f"Загружено {len(data)} записей")
        
        # Предобработка
        try:
            from data import preprocessing
            data = preprocessing.preprocess_data(data)
            st.success("Данные обработаны")
        except:
            st.warning("Предобработка не выполнена")
        
        # Выбор подкатегории 
        analysis = st.selectbox(
            "Выберете подкатегорию",
            ["Обзор данных", "Числовые признаки", "Категориальные признаки", "Корреляции"]
        )
        
        if analysis == "Обзор данных":
            # Показываем первые строки
            st.write("**Первые 5 строк:**")
            st.dataframe(data.head(5))
            
            # Статистики
            st.write("**Статистика числовых признаков:**")
            numeric_data = data.select_dtypes(include='number')
            st.dataframe(numeric_data.describe().round(2).T)

            # Основные числа
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Всего авто", len(data))
            with col2:
                st.metric("Брендов", data['brand'].nunique())
            with col3:
                st.metric("Размах по году", f"{data['year'].min()}-{data['year'].max()}")


            # pairplot
            try:
                st.title("Pair plot")
                selected_cols = st.multiselect("Выберите признаки", numeric_data.columns.tolist())
                if selected_cols:
                    fig = sns.pairplot(data[selected_cols])
                st.pyplot(fig)
            except:
                st.warning("Выберите признаки")
            
            
        
        elif analysis == "Числовые признаки":
            # Выбор признака
            numeric_cols = data.select_dtypes(include='number').columns.tolist()
            col = st.selectbox("Выберите признак", numeric_cols)
            
            # Гистограмма
            fig, ax = plt.subplots(figsize=(10, 5))
            data[col].hist(bins=30, ax=ax, edgecolor='black')
            ax.set_title(f'Распределение {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Количество')
            st.pyplot(fig)
            
            # Box plot
            fig2, ax2 = plt.subplots(figsize=(10, 3))
            ax2.boxplot(data[col].dropna(), vert=False)
            ax2.set_xlabel(col)
            st.pyplot(fig2)
        
        elif analysis == "Категориальные признаки":
            # Выбор признака
            cat_cols = ['brand', 'fuel', 'seller_type', 'transmission', 'owner']
            col = st.selectbox("Выберите категорию", cat_cols)
            
            # Считаем количество
            counts = data[col].value_counts()
            
            # Столбчатая диаграмма (топ-10)
            fig, ax = plt.subplots(figsize=(10, 5))
            counts.head(10).plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title(f'Распределение {col}')
            ax.set_ylabel('Количество')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            # Таблица
            st.write("**Подробно:**")
            st.dataframe(counts)
        
        elif analysis == "Корреляции":
            # Тепловая карта
            numeric_data = data.select_dtypes(include='number')
            
            if len(numeric_data.columns) > 1:
                mask = np.triu(np.ones_like(numeric_data.corr(), dtype=bool))

                # Создаем 2 графика один под другим
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16))

                # Пирсон
                pearson_corr  = numeric_data.corr(method='pearson')

                sns.heatmap(pearson_corr, 
                           mask=mask,
                           annot=True, 
                           fmt='.2f', 
                           cmap='RdBu_r', 
                           center=0, 
                           square=True,
                           linewidths=0.5,
                           cbar_kws={"shrink": .8},
                           ax=ax1)
                ax1.set_title('Корреляция Пирсона (линейная связь)')

                # Спирмен
                spearman_corr = numeric_data.corr(method='spearman')

                sns.heatmap(spearman_corr, 
                   mask=mask,
                   annot=True, 
                   fmt='.2f', 
                   cmap='RdBu_r', 
                   center=0, 
                   square=True,
                   linewidths=0.5,
                   cbar_kws={"shrink": .8},
                   ax=ax2)
                ax2.set_title('Корреляция Спирмена (монотонная связь)')
                plt.tight_layout()
                st.pyplot(fig)

                # Пояснение разницы
                with st.expander("📖 Что означают эти корреляции?"):
                    st.markdown("""
                    **Корреляция Пирсона:**
                    - Показывает **линейную** связь между признаками
                    - Значения от -1 до 1
                    - 1 = идеальная прямая связь
                    - -1 = идеальная обратная связь
                    - 0 = нет линейной связи
                    
                    **Корреляция Спирмена:**
                    - Показывает **монотонную** связь (когда один растет, другой тоже растет/падает)
                    - Не требует линейности
                    - Устойчивее к выбросам
                    - Лучше для нелинейных, но монотонных зависимостей
                    
                    **Пример:**
                    - Если Пирсон низкий, а Спирман высокий → связь есть, но не линейная
                    - Если оба высокие → сильная линейная связь
                    """)

            else:
                st.warning("Мало числовых признаков для анализа корреляций")
    
    except FileNotFoundError:
        st.error("❌ Файл data/cars_train.csv не найден!")
    except Exception as e:
        st.error(f"Ошибка: {e}")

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