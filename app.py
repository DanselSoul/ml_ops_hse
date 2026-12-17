import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Airbnb Price Analysis",
    layout="wide"
)

st.title("Анализ предсказаний стоимости Airbnb")
st.write("Сравнение распределений предсказаний модели.")

# загрузка двух выборок

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader(
        "Базовая выборка (CSV)",
        type="csv"
    )

with col2:
    new_file = st.file_uploader(
        "Новая выборка (CSV)",
        type="csv"
    )


# чтение CSV

def load_predictions(file):
    df = pd.read_csv(file)

    if "prediction" not in df.columns:
        st.error("В CSV должна быть колонка prediction")
        return None

    predictions = pd.to_numeric(
        df["prediction"],
        errors="coerce"
    ).dropna()

    if predictions.empty:
        st.error("В файле нет числовых предсказаний")
        return None

    return predictions


# анализ после загрузки файлов

if baseline_file is not None and new_file is not None:

    baseline = load_predictions(baseline_file)
    new = load_predictions(new_file)

    if baseline is not None and new is not None:

        st.header("Количество объектов")

        col1, col2 = st.columns(2)

        col1.metric("Базовая выборка", len(baseline))
        col2.metric("Новая выборка", len(new))

        st.header("Статистики предсказаний")

        stats = pd.DataFrame({
            "Базовая выборка": baseline.describe(),
            "Новая выборка": new.describe()
        })

        stats = stats.rename(index={
            "count": "Количество",
            "mean": "Среднее",
            "std": "Стандартное отклонение",
            "min": "Минимум",
            "25%": "25%",
            "50%": "Медиана",
            "75%": "75%",
            "max": "Максимум"
        })

        st.dataframe(stats)

        st.header("Распределение предсказаний")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(
            baseline,
            bins=30,
            alpha=0.5,
            density=True,
            label="Базовая выборка"
        )

        ax.hist(
            new,
            bins=30,
            alpha=0.5,
            density=True,
            label="Новая выборка"
        )

        ax.set_xlabel("Предсказанная стоимость")
        ax.set_ylabel("Плотность")
        ax.legend()
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        st.header("Сравнение выборок")

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.boxplot(
            [baseline, new],
            tick_labels=["Базовая", "Новая"]
        )

        ax.set_ylabel("Предсказанная стоимость")
        ax.grid(axis="y", alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Посмотреть предсказания"):
            st.dataframe(pd.DataFrame({
                "Базовая выборка": baseline.reset_index(drop=True),
                "Новая выборка": new.reset_index(drop=True)
            }))


else:
    st.info("Загрузите два CSV-файла для сравнения.")