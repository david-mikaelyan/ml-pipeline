import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Airbnb Price Predictions", layout="wide")
st.title("Airbnb Price Predictions — анализ предсказаний")


with st.sidebar:
    st.header("Загрузка CSV")
    baseline_file = st.file_uploader("Baseline CSV", type="csv", key="baseline")
    new_file = st.file_uploader("New CSV", type="csv", key="new")
    st.caption("Если файлы не загружены — используются examples/.")


def load(uploaded, default):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    path = os.path.join("examples", default)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


df_baseline = load(baseline_file, "predictions_baseline.csv")
df_new = load(new_file, "predictions_new.csv")

if df_baseline is None and df_new is None:
    st.error("Нет данных. Загрузи CSV в сайдбаре или положи файлы в examples/.")
    st.stop()


def show_stats(df, name):
    st.subheader(f"{name} — {len(df)} объектов")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Объектов", len(df))
    col2.metric("Среднее", f"{df['predicted_price'].mean():.2f}")
    col3.metric("Медиана", f"{df['predicted_price'].median():.2f}")
    col4.metric("Максимум", f"{df['predicted_price'].max():.2f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df["predicted_price"], bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("predicted_price")
    ax.set_ylabel("Частота")
    ax.set_title(f"{name}: распределение предсказанных цен")
    st.pyplot(fig)

    if "room_type" in df.columns:
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        df.boxplot(column="predicted_price", by="room_type", ax=ax2)
        ax2.set_title(f"{name}: цены по room_type")
        ax2.set_xlabel("room_type")
        ax2.set_ylabel("predicted_price")
        plt.suptitle("")
        st.pyplot(fig2)


tab1, tab2, tab3 = st.tabs(["Baseline", "New", "Сравнение"])

with tab1:
    if df_baseline is not None:
        show_stats(df_baseline, "Baseline")
    else:
        st.warning("Baseline CSV не найден")

with tab2:
    if df_new is not None:
        show_stats(df_new, "New")
    else:
        st.warning("New CSV не найден")

with tab3:
    if df_baseline is not None and df_new is not None:
        st.subheader("Сравнение распределений")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(df_baseline["predicted_price"], bins=30, alpha=0.5,
                label="Baseline", color="steelblue")
        ax.hist(df_new["predicted_price"], bins=30, alpha=0.5,
                label="New", color="orange")
        ax.set_xlabel("predicted_price")
        ax.set_ylabel("Частота")
        ax.set_title("Baseline vs New")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Статистики")
        stats_df = pd.DataFrame({
            "Baseline": df_baseline["predicted_price"].describe(),
            "New": df_new["predicted_price"].describe(),
        })
        st.dataframe(stats_df)
    else:
        st.warning("Нужны оба CSV для сравнения")
