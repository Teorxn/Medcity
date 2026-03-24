"""Funciones específicas para el dataset de estructura empresarial de Medellín.

- Convierte el dataset original (ancho, una columna por comuna) a formato largo.
- Construye una tabla de entrenamiento con variables agregadas por CIIU y comuna.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte el CSV original (ancho) a formato largo.

    Espera columnas (después de DataCleaner):
    - "ano" (AÑO)
    - "ciiu"
    - "descripcion"
    - resto de columnas = comunas / territorios (incluye "sin_georreferenciar").
    """
    df = df.copy()

    # Identificar columnas clave
    posibles_ano = [c for c in df.columns if c in {"ano", "anio", "year"}]
    if not posibles_ano:
        raise ValueError("No se encontró columna de año (esperaba 'ano' tras limpieza).")
    col_ano = posibles_ano[0]

    if "ciiu" not in df.columns:
        raise ValueError("No se encontró columna 'ciiu' en el DataFrame limpio.")
    if "descripcion" not in df.columns:
        raise ValueError("No se encontró columna 'descripcion' en el DataFrame limpio.")

    id_cols = [col_ano, "ciiu", "descripcion"]
    value_cols = [c for c in df.columns if c not in id_cols]

    df_long = df.melt(
        id_vars=id_cols,
        value_vars=value_cols,
        var_name="comuna",
        value_name="num_empresas",
    )

    # Asegurar tipos correctos
    df_long["num_empresas"] = pd.to_numeric(df_long["num_empresas"], errors="coerce").fillna(0).astype(int)

    # Normalizar tipo de CIIU como texto para visualización/modelo
    df_long["ciiu"] = df_long["ciiu"].astype(str)

    # Filtrar filas sin empresas
    df_long = df_long[df_long["num_empresas"] > 0].reset_index(drop=True)

    # Guardar columna de año con nombre estandarizado
    df_long.rename(columns={col_ano: "ano"}, inplace=True)

    logger.info(
        f"📐 Dataset transformado a largo: {df_long.shape[0]:,} filas × {df_long.shape[1]} columnas"
    )
    return df_long


def build_training_table(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla de entrenamiento para el modelo de regresión.

    Features por fila (ano, ciiu, comuna):
    - num_empresas: número de empresas en esa comuna para ese CIIU.
    - total_ciui_ano: total de empresas de ese CIIU en toda la ciudad ese año.
    - total_comuna_ano: total de empresas en esa comuna (todos los CIIU) ese año.
    - share_ciui_en_comuna: participación del CIIU en la comuna.
    - target_log_empresas: log1p(num_empresas), objetivo de regresión.
    """
    df_long = wide_to_long(df_clean)

    # Agregados por CIIU-año
    grp_ciui = (
        df_long.groupby(["ano", "ciiu"], as_index=False)["num_empresas"]
        .sum()
        .rename(columns={"num_empresas": "total_ciui_ano"})
    )

    # Agregados por comuna-año
    grp_comuna = (
        df_long.groupby(["ano", "comuna"], as_index=False)["num_empresas"]
        .sum()
        .rename(columns={"num_empresas": "total_comuna_ano"})
    )

    df_train = df_long.merge(grp_ciui, on=["ano", "ciiu"], how="left")
    df_train = df_train.merge(grp_comuna, on=["ano", "comuna"], how="left")

    # Participación del CIIU en la comuna
    df_train["share_ciui_en_comuna"] = (
        df_train["num_empresas"] / df_train["total_comuna_ano"].replace(0, np.nan)
    ).fillna(0.0)

    # Objetivo de regresión: log1p del número de empresas
    df_train["target_log_empresas"] = np.log1p(df_train["num_empresas"].astype(float))

    logger.info(
        f"🧩 Tabla de entrenamiento construida: {df_train.shape[0]:,} filas × {df_train.shape[1]} columnas"
    )
    return df_train
