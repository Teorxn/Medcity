"""
src/trainer.py
==============
Entrenamiento automático de modelos ML.
Auto-detecta si el problema es clasificación o regresión,
entrena varios modelos, elige el mejor y lo guarda.

Uso:
    trainer = ModelTrainer(target="nombre_columna_objetivo")
    trainer.fit(df_clean)
    trainer.save()

    # Predicciones
    predicciones = trainer.predict(df_nuevo)
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Modelos de clasificación
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Modelos de regresión
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

# Métricas
from sklearn.metrics import (
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
)


MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


class ModelTrainer:
    """
    Entrenador automático de modelos ML para MedCity Dashboard.

    Uso básico (el más común en el hackathon):
        trainer = ModelTrainer(target="columna_a_predecir")
        trainer.fit(df_clean)
        trainer.save()

        # Después, para predecir:
        predicciones = trainer.predict(df_nuevo)
        # o
        trainer2 = ModelTrainer.load_saved("columna_a_predecir")
        predicciones = trainer2.predict(df_nuevo)
    """

    def __init__(
        self,
        target: str,
        task: str = "auto",          # "auto", "classification", "regression"
        test_size: float = 0.2,
        random_state: int = 42,
        drop_cols: list = None,       # Columnas a ignorar (ej: IDs, fechas crudas)
    ):
        """
        Args:
            target:       Nombre de la columna que quieres predecir.
            task:         "auto" detecta automáticamente, o especifica manualmente.
            test_size:    Proporción de datos para prueba (default 20%).
            random_state: Semilla de aleatoriedad (para reproducibilidad).
            drop_cols:    Lista de columnas a excluir del entrenamiento.
        """
        self.target = target
        self.task = task
        self.test_size = test_size
        self.random_state = random_state
        self.drop_cols = drop_cols or []

        self.best_model = None
        self.best_name = None
        self.best_score = None
        self.results = {}

        self._label_encoder = None
        self._feature_cols = None
        self._cat_encoders = {}

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "ModelTrainer":
        """
        Entrena múltiples modelos y selecciona el mejor automáticamente.

        Args:
            df: DataFrame limpio con la columna target incluida.

        Returns:
            self (para encadenar métodos)
        """
        logger.info(f"🤖 Iniciando entrenamiento | target='{self.target}'")

        # Preparar datos
        X, y = self._prepare(df)

        # Detectar tipo de tarea
        if self.task == "auto":
            self.task = self._detect_task(y)
        logger.info(f"📋 Tarea detectada: {self.task.upper()}")

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        logger.info(f"📊 Train: {len(X_train):,} | Test: {len(X_test):,}")

        # Elegir modelos
        modelos = self._get_models()

        # Entrenar y evaluar cada modelo
        logger.info("⏳ Entrenando modelos...")
        mejor_score = -np.inf

        for nombre, modelo in modelos.items():
            try:
                pipeline = self._build_pipeline(modelo)
                scores = cross_val_score(
                    pipeline, X_train, y_train, cv=5,
                    scoring="f1_weighted" if self.task == "classification" else "r2",
                    n_jobs=-1,
                )
                score_cv = scores.mean()

                # Entrenar pipeline completo para métricas finales
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)
                score_test = self._score(y_test, y_pred)

                self.results[nombre] = {
                    "cv_score": round(score_cv, 4),
                    "test_score": round(score_test, 4),
                    "pipeline": pipeline,
                }

                logger.info(f"  {nombre:30s} CV={score_cv:.4f}  Test={score_test:.4f}")

                if score_cv > mejor_score:
                    mejor_score = score_cv
                    self.best_model = pipeline
                    self.best_name = nombre
                    self.best_score = score_cv

            except Exception as e:
                logger.warning(f"  ⚠️  {nombre}: {e}")

        logger.success(f"🏆 Mejor modelo: {self.best_name} (CV score={self.best_score:.4f})")

        # Reporte final con el mejor modelo
        self._print_final_report(X_test, y_test)

        return self

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Genera predicciones sobre nuevos datos.

        Args:
            df: DataFrame con las mismas columnas que el de entrenamiento
                (sin necesidad de incluir la columna target).

        Returns:
            Array numpy con las predicciones.
        """
        if self.best_model is None:
            raise RuntimeError("Primero debes llamar a .fit(df)")

        X = self._prepare_predict(df)
        preds = self.best_model.predict(X)

        if self._label_encoder is not None:
            preds = self._label_encoder.inverse_transform(preds)

        return preds

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidades de cada clase (solo clasificación)."""
        if self.task != "classification":
            raise ValueError("predict_proba solo está disponible para clasificación")
        X = self._prepare_predict(df)
        return self.best_model.predict_proba(X)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, filename: str = None) -> Path:
        """
        Guarda el mejor modelo entrenado en models/.

        Args:
            filename: Nombre del archivo (default: models/{target}_model.pkl)

        Returns:
            Path del archivo guardado.
        """
        if self.best_model is None:
            raise RuntimeError("Primero debes llamar a .fit(df)")

        filename = filename or f"{self.target}_model.pkl"
        path = MODELS_DIR / filename

        payload = {
            "model": self.best_model,
            "model_name": self.best_name,
            "task": self.task,
            "target": self.target,
            "feature_cols": self._feature_cols,
            "cat_encoders": self._cat_encoders,
            "label_encoder": self._label_encoder,
            "score": self.best_score,
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "pipeline"}
                        for k, v in self.results.items()},
        }
        joblib.dump(payload, path)
        logger.success(f"💾 Modelo guardado: {path}")
        return path

    @classmethod
    def load_saved(cls, target: str, filename: str = None) -> "ModelTrainer":
        """
        Carga un modelo previamente guardado.

        Args:
            target:   Nombre de la columna target del modelo guardado.
            filename: Nombre del archivo (default: models/{target}_model.pkl)

        Returns:
            Instancia de ModelTrainer lista para predecir.
        """
        filename = filename or f"{target}_model.pkl"
        path = MODELS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"No se encontró el modelo en: {path}")

        payload = joblib.load(path)
        trainer = cls(target=payload["target"])
        trainer.best_model = payload["model"]
        trainer.best_name = payload["model_name"]
        trainer.task = payload["task"]
        trainer.best_score = payload["score"]
        trainer._feature_cols = payload["feature_cols"]
        trainer._cat_encoders = payload["cat_encoders"]
        trainer._label_encoder = payload["label_encoder"]
        trainer.results = payload.get("results", {})

        logger.success(f"📂 Modelo cargado: {payload['model_name']} (score={payload['score']:.4f})")
        return trainer

    # ── Internos ──────────────────────────────────────────────────────────────

    def _prepare(self, df: pd.DataFrame):
        """Prepara X e y para entrenamiento."""
        df = df.copy()

        if self.target not in df.columns:
            raise ValueError(f"La columna target '{self.target}' no existe en el DataFrame.\n"
                             f"Columnas disponibles: {list(df.columns)}")

        y = df[self.target].copy()

        # Columnas a descartar
        exclude = [self.target] + self.drop_cols
        df.drop(columns=[c for c in exclude if c in df.columns], inplace=True)

        # Eliminar columnas datetime (no aptas directamente)
        date_cols = df.select_dtypes("datetime64").columns.tolist()
        df.drop(columns=date_cols, inplace=True)

        # Encodear categóricas con LabelEncoder por columna
        for col in df.select_dtypes(include=["object", "category"]).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._cat_encoders[col] = le

        self._feature_cols = df.columns.tolist()

        # Encodear target si es clasificación con strings
        if y.dtype == object or str(y.dtype) == "category":
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y.astype(str))

        return df, y

    def _prepare_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepara X para predicción (sin target)."""
        df = df.copy()

        # Quitar target si existe
        if self.target in df.columns:
            df.drop(columns=[self.target], inplace=True)

        # Quitar columnas a descartar
        df.drop(columns=[c for c in self.drop_cols if c in df.columns], inplace=True)

        # Quitar datetime
        df.drop(columns=df.select_dtypes("datetime64").columns.tolist(), inplace=True)

        # Encodear categóricas igual que en entrenamiento
        for col, le in self._cat_encoders.items():
            if col in df.columns:
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(lambda v: v if v in known else le.classes_[0])
                df[col] = le.transform(df[col])

        # Asegurar columnas correctas en el mismo orden
        for col in self._feature_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[self._feature_cols]

        return df

    def _detect_task(self, y) -> str:
        """Detecta si es clasificación o regresión por el target."""
        if y.dtype == object or str(y.dtype) == "category":
            return "classification"
        n_unique = len(np.unique(y.dropna()))
        return "classification" if n_unique <= 20 else "regression"

    def _get_models(self) -> dict:
        """Retorna el conjunto de modelos a comparar según la tarea."""
        if self.task == "classification":
            return {
                "RandomForest":        RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1),
                "GradientBoosting":    GradientBoostingClassifier(n_estimators=100, random_state=self.random_state),
                "LogisticRegression":  LogisticRegression(max_iter=1000, random_state=self.random_state),
                "KNN":                 KNeighborsClassifier(n_neighbors=5),
            }
        else:
            return {
                "RandomForest":        RandomForestRegressor(n_estimators=100, random_state=self.random_state, n_jobs=-1),
                "GradientBoosting":    GradientBoostingRegressor(n_estimators=100, random_state=self.random_state),
                "Ridge":               Ridge(),
                "KNN":                 KNeighborsRegressor(n_neighbors=5),
            }

    def _build_pipeline(self, model) -> Pipeline:
        """Construye el pipeline: imputación → escala → modelo."""
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    def _score(self, y_true, y_pred) -> float:
        """Calcula la métrica principal según el tipo de tarea."""
        if self.task == "classification":
            from sklearn.metrics import f1_score
            return f1_score(y_true, y_pred, average="weighted", zero_division=0)
        else:
            return r2_score(y_true, y_pred)

    def _print_final_report(self, X_test, y_test):
        """Imprime métricas del mejor modelo sobre el set de test."""
        y_pred = self.best_model.predict(X_test)
        logger.info("─" * 50)
        logger.info(f"📋 Reporte final — {self.best_name}")

        if self.task == "classification":
            labels = self._label_encoder.classes_ if self._label_encoder else None
            logger.info("\n" + classification_report(y_test, y_pred, target_names=labels, zero_division=0))
        else:
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            logger.info(f"  MAE  = {mae:.4f}")
            logger.info(f"  RMSE = {rmse:.4f}")
            logger.info(f"  R²   = {r2:.4f}")

        logger.info("─" * 50)

    def rankings(self) -> pd.DataFrame:
        """Retorna tabla comparativa de todos los modelos entrenados."""
        rows = [
            {"modelo": k, "cv_score": v["cv_score"], "test_score": v["test_score"]}
            for k, v in self.results.items()
        ]
        df = pd.DataFrame(rows).sort_values("cv_score", ascending=False).reset_index(drop=True)
        return df
