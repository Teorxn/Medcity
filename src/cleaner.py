"""
src/cleaner.py
==============
Limpieza automática de cualquier dataset CSV.
Solo llama a clean(df) y retorna el DataFrame listo.
"""

import re
import numpy as np
import pandas as pd
from loguru import logger


class DataCleaner:
    """
    Pipeline de limpieza automático e inteligente.

    Uso:
        cleaner = DataCleaner()
        df_clean = cleaner.clean(df)

        # O paso a paso:
        df_clean = (
            cleaner
            .load(df)
            .fix_column_names()
            .remove_duplicates()
            .fix_dtypes()
            .handle_nulls()
            .fix_dates()
            .fix_coordinates()
            .remove_outliers()
            .get()
        )
    """

    def __init__(self):
        self.df = None
        self._log = []

    def load(self, df: pd.DataFrame) -> "DataCleaner":
        self.df = df.copy()
        self._log = []
        logger.info(f"📥 Dataset cargado: {self.df.shape[0]:,} filas × {self.df.shape[1]} columnas")
        return self

    # ── Pipeline completo ─────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica todos los pasos de limpieza en orden.
        Retorna el DataFrame limpio directamente.
        """
        return (
            self
            .load(df)
            .fix_column_names()
            .remove_duplicates()
            .fix_dtypes()
            .handle_nulls()
            .fix_dates()
            .fix_coordinates()
            .remove_outliers()
            .get()
        )

    # ── Pasos individuales ────────────────────────────────────────────────────

    def fix_column_names(self) -> "DataCleaner":
        """snake_case, sin tildes, sin espacios ni caracteres raros."""
        mapping = str.maketrans(
            "áéíóúÁÉÍÓÚñÑ",
            "aeiouAEIOUnN",
        )
        new_names = {}
        for col in self.df.columns:
            name = col.translate(mapping).lower().strip()
            name = re.sub(r"[\s\-\.]+", "_", name)
            name = re.sub(r"[^\w]", "", name)
            name = re.sub(r"_+", "_", name).strip("_")
            new_names[col] = name or f"col_{list(self.df.columns).index(col)}"

        self.df.rename(columns=new_names, inplace=True)
        self._step("Nombres de columnas", f"→ {list(new_names.values())}")
        return self

    def remove_duplicates(self) -> "DataCleaner":
        """Elimina filas exactamente iguales."""
        antes = len(self.df)
        self.df.drop_duplicates(inplace=True)
        self._step("Duplicados", f"Eliminados: {antes - len(self.df)}")
        return self

    def fix_dtypes(self) -> "DataCleaner":
        """
        Convierte automáticamente columnas object a numérico o categoría
        según el contenido detectado.
        """
        conversiones = []
        for col in self.df.select_dtypes(include="object").columns:
            # Intentar numérico (acepta coma como decimal)
            serie_num = pd.to_numeric(
                self.df[col].astype(str).str.replace(",", ".").str.strip(),
                errors="coerce"
            )
            ratio = serie_num.notna().sum() / max(self.df[col].notna().sum(), 1)
            if ratio >= 0.7:
                self.df[col] = serie_num
                conversiones.append(f"{col}→numeric")
                continue

            # Baja cardinalidad → categoría
            if self.df[col].nunique() < 50:
                self.df[col] = self.df[col].astype("category")
                conversiones.append(f"{col}→category")

        self._step("Tipos de datos", f"{len(conversiones)} conversiones: {conversiones[:5]}")
        return self

    def handle_nulls(self, null_col_threshold: float = 0.5) -> "DataCleaner":
        """
        Estrategia inteligente de nulos:
        - Columnas con >50% nulos → eliminadas
        - Numéricos → mediana
        - Categóricos / texto → moda o 'Desconocido'
        """
        pct = self.df.isnull().mean()

        # Eliminar columnas casi vacías
        drop_cols = pct[pct > null_col_threshold].index.tolist()
        if drop_cols:
            self.df.drop(columns=drop_cols, inplace=True)
            self._step("Nulos (columnas eliminadas)", drop_cols)

        # Imputar el resto
        for col in self.df.columns:
            n_null = self.df[col].isnull().sum()
            if n_null == 0:
                continue
            if pd.api.types.is_numeric_dtype(self.df[col]):
                fill = self.df[col].median()
                self.df[col].fillna(fill, inplace=True)
                self._step(f"Nulos {col}", f"{n_null} → mediana({fill:.2f})")
            else:
                fill = self.df[col].mode().iloc[0] if not self.df[col].mode().empty else "Desconocido"
                self.df[col] = self.df[col].fillna(fill)
                self._step(f"Nulos {col}", f"{n_null} → '{fill}'")

        return self

    def fix_dates(self) -> "DataCleaner":
        """
        Parsea columnas de fechas y extrae año / mes / día como columnas extra.
        Detecta columnas por nombre (fecha, date, tiempo, periodo, año).
        """
        candidates = [
            c for c in self.df.columns
            if any(k in c for k in ["fecha", "date", "tiempo", "periodo", "ano", "year"])
        ]
        # También columnas ya en datetime
        candidates += list(self.df.select_dtypes("datetime64").columns)
        candidates = list(dict.fromkeys(candidates))

        for col in candidates:
            try:
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce", dayfirst=True)
                self.df[f"{col}_year"] = self.df[col].dt.year
                self.df[f"{col}_month"] = self.df[col].dt.month
                self.df[f"{col}_day"] = self.df[col].dt.day
                self._step("Fecha parseada", col)
            except Exception:
                pass

        return self

    def fix_coordinates(self) -> "DataCleaner":
        """
        Valida coordenadas geográficas dentro del rango de Colombia.
        Lat: 1–12  /  Lon: -82 a -66
        """
        lat_cols = [c for c in self.df.columns if any(k in c for k in ["lat", "latitud"])]
        lon_cols = [c for c in self.df.columns if any(k in c for k in ["lon", "lng", "longitud"])]

        for col in lat_cols:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
            self.df.loc[(self.df[col] < 1) | (self.df[col] > 12), col] = np.nan

        for col in lon_cols:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
            self.df.loc[(self.df[col] < -82) | (self.df[col] > -66), col] = np.nan

        if lat_cols or lon_cols:
            self._step("Coordenadas validadas", lat_cols + lon_cols)
        return self

    def remove_outliers(self, cols: list = None, multiplier: float = 3.0) -> "DataCleaner":
        """
        Elimina outliers usando IQR en columnas numéricas.

        Args:
            cols: Columnas a revisar (None = todas las numéricas)
            multiplier: Multiplicador del IQR (default 3.0, conservador)
        """
        target = cols or self.df.select_dtypes(include=np.number).columns.tolist()
        eliminados = 0

        for col in target:
            if col not in self.df.columns:
                continue
            q1, q3 = self.df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            mask = (self.df[col] >= q1 - multiplier * iqr) & (self.df[col] <= q3 + multiplier * iqr)
            antes = len(self.df)
            self.df = self.df[mask | self.df[col].isna()]
            eliminados += antes - len(self.df)

        self._step("Outliers (IQR)", f"Eliminados: {eliminados} filas")
        return self

    # ── Salida ────────────────────────────────────────────────────────────────

    def get(self) -> pd.DataFrame:
        """Retorna el DataFrame limpio."""
        logger.success(
            f"✅ Limpieza completa: {self.df.shape[0]:,} filas × {self.df.shape[1]} columnas"
        )
        return self.df

    def report(self) -> dict:
        """Resumen de los pasos aplicados."""
        return {
            "pasos_aplicados": len(self._log),
            "shape_final": self.df.shape,
            "nulos_restantes": int(self.df.isnull().sum().sum()),
            "dtypes": self.df.dtypes.astype(str).to_dict(),
            "log": self._log,
        }

    # ── Interno ───────────────────────────────────────────────────────────────

    def _step(self, nombre: str, detalle):
        msg = f"[{nombre}] {detalle}"
        self._log.append(msg)
        logger.debug(f"  🔸 {msg}")
