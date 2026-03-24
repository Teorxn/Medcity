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

# ══════════════════════════════════════════════════════════════════════════════
#  ✏️  CONFIGURA AQUÍ — Solo tienes que tocar esta sección
# ══════════════════════════════════════════════════════════════════════════════

DATASET_PATH = "data/raw/tu_dataset.csv"   # ← Ruta a tu CSV

TARGET_COL   = "columna_objetivo"          # ← Columna que quieres predecir

DROP_COLS    = []                           # ← Columnas a ignorar (IDs, etc.)
                                            #   Ejemplo: ["id", "codigo"]

TASK         = "auto"                      # ← "auto", "classification" o "regression"

# ══════════════════════════════════════════════════════════════════════════════


def main():
    logger.info("🚀 MedCity ML Pipeline")
    logger.info("=" * 50)

    # ── 1. Cargar dataset ─────────────────────────────────────────────────────
    logger.info(f"📥 Cargando: {DATASET_PATH}")
    df_raw = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    logger.info(f"   Shape original: {df_raw.shape}")

    # ── 2. Limpiar ────────────────────────────────────────────────────────────
    logger.info("\n🧹 Limpiando datos...")
    cleaner = DataCleaner()
    df_clean = cleaner.clean(df_raw)

    # Guardar datos limpios
    clean_path = Path("data/processed/dataset_clean.csv")
    df_clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    logger.info(f"💾 Datos limpios guardados en: {clean_path}")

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
    trainer.fit(df_clean)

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
    logger.info("\n🔮 Ejemplo de predicción (primeras 3 filas):")
    df_muestra = df_clean.drop(columns=[TARGET_COL], errors="ignore").head(3)
    preds = trainer.predict(df_muestra)
    for i, pred in enumerate(preds):
        logger.info(f"   Fila {i+1}: {pred}")


if __name__ == "__main__":
    main()
