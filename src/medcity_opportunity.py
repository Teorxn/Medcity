"""Utilidades para calcular puntajes de oportunidad y generar recomendaciones.

A partir de la tabla de entrenamiento (ano, ciiu, comuna, num_empresas, ...)
 y un modelo entrenado sobre target_log_empresas, calculamos:

- pred_num_empresas: empresas esperadas según el modelo.
- oportunidad_score: (pred - real) / (pred + 1).
- oportunidad_label: categoría Alto / Medio / Bajo / Saturado.

También se proveen funciones para recomendar comunas para un CIIU dado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

from .trainer import ModelTrainer


def score_oportunidad(df_train: pd.DataFrame, trainer: ModelTrainer) -> pd.DataFrame:
    """Añade columnas de predicción y score de oportunidad al DataFrame.

    Args:
        df_train: tabla de entrenamiento generada por build_training_table.
        trainer:  ModelTrainer ya entrenado con target_log_empresas.
    """
    if trainer.best_model is None:
        raise RuntimeError("El modelo no está entrenado. Llama a trainer.fit() primero.")

    df = df_train.copy()

    # Predicción en espacio log y reconversión
    X = df.drop(columns=[trainer.target], errors="ignore")
    log_preds = trainer.predict(X)
    df["pred_num_empresas"] = np.expm1(log_preds.astype(float))

    # Score de oportunidad: positivo = modelo espera más empresas de las que hay
    df["oportunidad_score"] = (
        (df["pred_num_empresas"] - df["num_empresas"].astype(float))
        / (df["pred_num_empresas"] + 1.0)
    )

    # Clasificar oportunidad en categorías legibles
    df = _add_oportunidad_label(df)

    logger.info("🎯 Puntajes de oportunidad calculados para todas las filas.")
    return df


def _add_oportunidad_label(df: pd.DataFrame) -> pd.DataFrame:
    """Crea columna categórica 'oportunidad_label' a partir del score."""
    df = df.copy()
    s = df["oportunidad_score"]

    # Umbrales sobre las filas donde el modelo ve oportunidad (>0)
    positivos = s[s > 0]
    if len(positivos) > 0:
        q1, q2 = positivos.quantile([0.33, 0.66])
    else:
        q1 = q2 = 0.0

    def label(row):
        score = row["oportunidad_score"]
        if score <= 0:
            return "Mercado saturado / maduro"
        if score <= q1:
            return "Oportunidad baja"
        if score <= q2:
            return "Oportunidad media"
        return "Oportunidad alta"

    df["oportunidad_label"] = df.apply(label, axis=1)
    return df


def recomendar_comunas(
    df_scored: pd.DataFrame,
    ciiu: str,
    ano: int | None = None,
    top_n: int = 3,
) -> tuple[pd.DataFrame, str]:
    """Devuelve top comunas recomendadas y un texto explicativo.

    Args:
        df_scored: DataFrame con columnas 'ciiu', 'ano', 'comuna',
                   'num_empresas', 'pred_num_empresas', 'oportunidad_score', 'oportunidad_label'.
        ciiu:      código CIIU como string.
        ano:       año a filtrar (si None, usa el más reciente disponible).
        top_n:     número de comunas a recomendar.
    """
    df = df_scored.copy()
    df["ciiu"] = df["ciiu"].astype(str)

    df_ci = df[df["ciiu"] == str(ciiu)]
    if df_ci.empty:
        return df_ci, f"No se encontraron registros para el código CIIU {ciiu}."

    if ano is None:
        ano = int(df_ci["ano"].max())
    df_ci = df_ci[df_ci["ano"] == ano]
    if df_ci.empty:
        return df_ci, f"No hay datos para CIIU {ciiu} en el año {ano}."

    # Ordenar por mayor oportunidad_score
    df_ci = df_ci.sort_values("oportunidad_score", ascending=False)
    top = df_ci.head(top_n).copy()

    # Construir mensaje tipo "agente"
    recomendaciones = []
    for _, row in top.iterrows():
        comuna = row["comuna"]
        reales = int(row["num_empresas"])
        esperadas = float(row["pred_num_empresas"])
        label = row["oportunidad_label"]
        recomendaciones.append(
            f"- {comuna}: hoy hay {reales} empresas similares, "
            f"el modelo esperaría ≈ {esperadas:.1f} → {label}."
        )

    explicacion = (
        f"Para el código CIIU {ciiu} en el año {ano}, "
        f"las comunas con mayor brecha positiva entre empresas esperadas y actuales son:\n"
        + "\n".join(recomendaciones)
    )

    return top, explicacion
