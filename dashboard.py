"""MedCity Dashboard — Prototipo interactivo en Streamlit.

Uso:
    streamlit run dashboard.py

Requisitos previos:
- Ejecutar primero `python run.py` para generar:
  - data/processed/medcity_empresas_long.csv
  - models/target_log_empresas_model.pkl
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from loguru import logger

from src.trainer import ModelTrainer
from src.medcity_opportunity import score_oportunidad, recomendar_comunas

DATA_TRAIN_PATH = Path("data/processed/medcity_empresas_long.csv")
MODEL_TARGET = "target_log_empresas"


@st.cache_data(show_spinner=False)
def load_training_data() -> pd.DataFrame:
    if not DATA_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró {DATA_TRAIN_PATH}. Ejecuta primero `python run.py` para generarlo."
        )
    df = pd.read_csv(DATA_TRAIN_PATH)
    return df


@st.cache_resource(show_spinner=False)
def load_trainer() -> ModelTrainer:
    return ModelTrainer.load_saved(MODEL_TARGET)


def main():
    st.set_page_config(page_title="MedCity Dashboard", layout="wide")
    st.title("MedCity Dashboard: Oportunidades de negocio por comuna")
    st.caption("Prototipo basado en datos abiertos de estructura empresarial de Medellín.")

    with st.spinner("Cargando datos y modelo..."):
        df_train = load_training_data()
        trainer = load_trainer()
        df_scored = score_oportunidad(df_train, trainer)

    # Barra lateral: selección de año y CIIU
    with st.sidebar:
        st.header("Filtros")
        anos = sorted(df_scored["ano"].unique().tolist())
        ano_sel = st.selectbox("Año", anos, index=len(anos) - 1)

        # Usamos descripción para que sea más legible, pero mantenemos el código
        df_ci = df_scored[["ciiu", "descripcion"]].drop_duplicates().sort_values("descripcion")
        opciones = {
            f"{row['descripcion']} (CIIU {row['ciiu']})": row["ciiu"]
            for _, row in df_ci.iterrows()
        }
        etiqueta_sel = st.selectbox("Actividad económica (CIIU)", list(opciones.keys()))
        ciiu_sel = opciones[etiqueta_sel]

        top_n = st.slider("Número de comunas a recomendar", min_value=1, max_value=10, value=3)

    # Filtrado principal
    df_filtro = df_scored[(df_scored["ano"] == ano_sel) & (df_scored["ciiu"].astype(str) == str(ciiu_sel))]

    if df_filtro.empty:
        st.warning("No hay datos para la combinación seleccionada.")
        return

    # Panel superior: resumen general
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Total de empresas en la ciudad (este CIIU)",
            int(df_filtro["num_empresas"].sum()),
        )
    with col2:
        st.metric(
            "Empresas esperadas por el modelo",
            f"{df_filtro['pred_num_empresas'].sum():.1f}",
        )
    with col3:
        score_medio = df_filtro["oportunidad_score"].mean()
        st.metric("Score medio de oportunidad", f"{score_medio:.3f}")

    # Gráfico de barras: empresas reales vs esperadas por comuna
    st.subheader("Distribución por comuna")
    df_plot = df_filtro.copy()
    df_plot = df_plot.sort_values("num_empresas", ascending=False)
    df_plot.set_index("comuna", inplace=True)
    st.bar_chart(df_plot[["num_empresas", "pred_num_empresas"]])

    # Tabla detallada
    st.subheader("Detalle por comuna")
    st.dataframe(
        df_filtro[[
            "comuna",
            "num_empresas",
            "pred_num_empresas",
            "oportunidad_score",
            "oportunidad_label",
        ]]
        .sort_values("oportunidad_score", ascending=False)
        .reset_index(drop=True),
        use_container_width=True,
    )

    # Agente recomendador
    st.subheader("Agente de recomendación de comunas")
    top, explicacion = recomendar_comunas(df_scored, ciiu=str(ciiu_sel), ano=ano_sel, top_n=top_n)

    st.markdown("**Recomendación generada por el modelo:**")
    st.write(explicacion)

    st.markdown("**Comun as recomendadas (top ordenado por oportunidad):**")
    st.dataframe(
        top[[
            "comuna",
            "num_empresas",
            "pred_num_empresas",
            "oportunidad_score",
            "oportunidad_label",
        ]]
        .reset_index(drop=True),
        use_container_width=True,
    )

    st.caption(
        "Nota: este es un prototipo conceptual. Se pueden integrar más fuentes "
        "(población, estrato, seguridad, etc.) como nuevas features del modelo."
    )


if __name__ == "__main__":
    main()
