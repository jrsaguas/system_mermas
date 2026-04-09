"""
train.py - Entrenamiento del modelo predictivo de mermas
Autor: ML Engineer
Versión: 1.0
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb
import joblib
import json
import os
import logging
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURACIÓN DE LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 1. GENERACIÓN DE DATOS SIMULADOS
#    (Reemplazar con lectura real desde CSV o DB)
# ─────────────────────────────────────────────
def generar_datos_simulados(n=5000):
    """
    Simula datos históricos de producción industrial.
    En producción: reemplazar con pd.read_csv() o consulta a BD.
    """
    np.random.seed(42)

    turnos = ["mañana", "tarde", "noche"]
    productos = ["A", "B", "C", "D"]
    operadores = [f"OP{i:03d}" for i in range(1, 21)]

    data = {
        "temperatura": np.random.normal(75, 10, n).clip(50, 110),
        "velocidad": np.random.normal(100, 20, n).clip(50, 160),
        "turno": np.random.choice(turnos, n),
        "producto": np.random.choice(productos, n),
        "operador": np.random.choice(operadores, n),
        "tiempo_ciclo": np.random.normal(30, 5, n).clip(15, 60),
        "cantidad_producida": np.random.randint(100, 1000, n),
        "humedad": np.random.normal(60, 10, n).clip(30, 90),
        "presion": np.random.normal(5, 0.5, n).clip(3.5, 7.0),
    }

    df = pd.DataFrame(data)

    # Merma simulada con relaciones realistas:
    # - Alta temperatura → más merma
    # - Turno noche → más merma
    # - Velocidad muy alta → más merma (estrés en máquina)
    # - Producto C y D → más merma (más complejos)
    merma_base = (
        0.02 * df["temperatura"]
        - 0.01 * df["velocidad"]
        + 0.05 * df["tiempo_ciclo"]
        + (df["turno"] == "noche").astype(int) * 3.5
        + (df["turno"] == "tarde").astype(int) * 1.5
        + (df["producto"] == "C").astype(int) * 4.0
        + (df["producto"] == "D").astype(int) * 6.0
        + np.random.normal(0, 2, n)  # ruido
    ).clip(0, 50)

    df["merma_porcentaje"] = merma_base
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESAMIENTO
# ─────────────────────────────────────────────
def construir_pipeline(features_numericas, features_categoricas):
    """
    Pipeline de preprocesamiento + modelo.
    Separa el tratamiento de variables numéricas y categóricas.
    """
    # Transformador para columnas numéricas
    numeric_transformer = StandardScaler()

    # Transformador para columnas categóricas
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",   # ignora categorías no vistas en producción
        sparse_output=False
    )

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, features_numericas),
        ("cat", categorical_transformer, features_categoricas),
    ])

    # Modelo: XGBoost supera a Random Forest en la mayoría de datasets tabulares
    modelo = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", modelo)
    ])

    return pipeline


# ─────────────────────────────────────────────
# 3. EVALUACIÓN
# ─────────────────────────────────────────────
def evaluar_modelo(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    metricas = {
        "MAE":  round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2":   round(r2, 4),
        "MAPE": round(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-9))) * 100, 4)
    }

    logger.info("──────────── MÉTRICAS DEL MODELO ────────────")
    for k, v in metricas.items():
        logger.info(f"  {k}: {v}")
    logger.info("─────────────────────────────────────────────")

    return metricas


# ─────────────────────────────────────────────
# 4. GUARDAR MODELO CON METADATA
# ─────────────────────────────────────────────
def guardar_modelo(pipeline, metricas, features_numericas, features_categoricas):
    os.makedirs("models", exist_ok=True)
    version = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Guardar pipeline completo (preprocesamiento + modelo)
    model_path = f"models/merma_model_v{version}.pkl"
    joblib.dump(pipeline, model_path)

    # Guardar también como "latest" para que la API siempre use el más reciente
    joblib.dump(pipeline, "models/merma_model_latest.pkl")

    # Guardar metadata del modelo
    metadata = {
        "version": version,
        "fecha_entrenamiento": datetime.now().isoformat(),
        "metricas": metricas,
        "features_numericas": features_numericas,
        "features_categoricas": features_categoricas,
        "modelo": "XGBoostRegressor",
        "target": "merma_porcentaje"
    }

    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"✅ Modelo guardado: {model_path}")
    logger.info(f"✅ Metadata guardada: models/model_metadata.json")

    return model_path


# ─────────────────────────────────────────────
# 5. MAIN - ORQUESTA TODO EL FLUJO
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("🚀 Iniciando entrenamiento del modelo de mermas")

    # Cargar datos
    logger.info("📦 Cargando datos...")
    df = generar_datos_simulados(5000)
    # En producción: df = pd.read_csv("data/produccion_historica.csv")

    logger.info(f"   Registros: {len(df)} | Columnas: {list(df.columns)}")
    logger.info(f"   Merma promedio: {df['merma_porcentaje'].mean():.2f}%")

    # Definir features
    FEATURES_NUM = ["temperatura", "velocidad", "tiempo_ciclo",
                    "cantidad_producida", "humedad", "presion"]
    FEATURES_CAT = ["turno", "producto", "operador"]
    TARGET       = "merma_porcentaje"

    X = df[FEATURES_NUM + FEATURES_CAT]
    y = df[TARGET]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    logger.info(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    # Construir y entrenar pipeline
    logger.info("🔧 Construyendo pipeline...")
    pipeline = construir_pipeline(FEATURES_NUM, FEATURES_CAT)

    logger.info("🏋️  Entrenando modelo...")
    pipeline.fit(X_train, y_train)

    # Evaluar
    metricas = evaluar_modelo(pipeline, X_test, y_test)

    # Guardar
    guardar_modelo(pipeline, metricas, FEATURES_NUM, FEATURES_CAT)

    logger.info("✅ Proceso de entrenamiento completado exitosamente")