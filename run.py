"""
run.py
======
PUNTO DE ENTRADA — Solo modifica esta sección y corre el script.

    python run.py
"""

import pandas as pd
from pathlib import Path
from loguru import logger
from src.cleaner import DataCleaner
from src.trainer import ModelTrainer
from src.medcity_features import build_training_table

DATASET_PATH = "data/raw/Estructura_empresarial_Medellín_según_comunas_y_actividad_económica_20260324.csv"   # ← Ruta a tu CSV

# Objetivo específico para este reto: predecir log(1 + número de empresas)
TARGET_COL   = "target_log_empresas"

DROP_COLS    = [
    "num_empresas",       # variable original de conteo
]

TASK         = "regression"               # problema de regresión

# ══════════════════════════════════════════════════════════════════════════════


def main():
    logger.info("🚀 MedCity ML Pipeline")
    logger.info("=" * 50)

    # ── 1. Cargar dataset ─────────────────────────────────────────────────────
    logger.info(f"📥 Cargando: {DATASET_PATH}")
    # thousands='.' maneja valores como "3.027" → 3027
    df_raw = pd.read_csv(DATASET_PATH, encoding="utf-8-sig", thousands=".")
    logger.info(f"   Shape original: {df_raw.shape}")

    # ── 2. Limpiar ────────────────────────────────────────────────────────────
    logger.info("\n🧹 Limpiando datos...")
    cleaner = DataCleaner()
    df_clean = cleaner.clean(df_raw)

    # A partir de los datos limpios, construimos la tabla de entrenamiento
    logger.info("\n📐 Construyendo tabla de entrenamiento (ano, ciiu, comuna)...")
    df_train = build_training_table(df_clean)

    # Guardar datos limpios y tabla de entrenamiento
    clean_path = Path("data/processed/dataset_clean.csv")
    train_path = Path("data/processed/medcity_empresas_long.csv")
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    df_train.to_csv(train_path, index=False, encoding="utf-8-sig")
    logger.info(f"💾 Datos limpios guardados en: {clean_path}")
    logger.info(f"💾 Tabla de entrenamiento guardada en: {train_path}")

    # Reporte de limpieza
    reporte = cleaner.report()
    logger.info(f"   Pasos aplicados: {reporte['pasos_aplicados']}")
    logger.info(f"   Nulos restantes: {reporte['nulos_restantes']}")

    # ── 3. Entrenar modelo ────────────────────────────────────────────────────
    logger.info(f"\n🤖 Entrenando modelos | target='{TARGET_COL}'")
    trainer = ModelTrainer(
        target=TARGET_COL,
        task=TASK,
        drop_cols=DROP_COLS,
    )
    trainer.fit(df_train)

    # Tabla comparativa de modelos
    logger.info("\n📊 Comparativa de modelos:")
    print(trainer.rankings().to_string(index=False))

    # ── 4. Guardar el mejor modelo ────────────────────────────────────────────
    model_path = trainer.save()
    logger.info(f"\n✅ Pipeline completo.")
    logger.info(f"   Mejor modelo : {trainer.best_name}")
    logger.info(f"   Score (CV)   : {trainer.best_score:.4f}")
    logger.info(f"   Guardado en  : {model_path}")

    # ── 5. Ejemplo de predicción con nuevos datos ─────────────────────────────
    logger.info("\n🔮 Ejemplo de predicción (primeras 3 filas de la tabla de entrenamiento):")
    df_muestra = df_train.drop(columns=[TARGET_COL], errors="ignore").head(3)
    preds = trainer.predict(df_muestra)
    for i, pred in enumerate(preds):
        logger.info(f"   Fila {i+1}: log_empresas_predicho={pred:.4f}")


if __name__ == "__main__":
    main()
