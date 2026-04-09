"""
main.py - API REST para predicción de mermas
FastAPI + Uvicorn
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import time
import json
import os

from schemas import PredictionRequest, PredictionResponse, BatchPredictionRequest
from predictor import MermaPredictor

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("merma-api")

# ─────────────────────────────────────────────
# INICIALIZACIÓN (carga modelo al arrancar)
# ─────────────────────────────────────────────
predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    logger.info("Cargando modelo ML...")
    try:
        MODEL_PATH = r"C:\Users\Ramon\Documents\System_mermas\merma-predictor\ml\models\merma_model_latest.pkl"
        predictor = MermaPredictor(model_path=MODEL_PATH)
        logger.info("Modelo cargado correctamente")
    except Exception as e:
        logger.error(f"Error cargando modelo: {e}")
        raise
    yield
    logger.info("Apagando servidor...")


app = FastAPI(
    title="Merma Predictor API",
    description="API para predicción de mermas en línea de producción",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# MIDDLEWARE: Logging de todas las peticiones
# ─────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = round((time.time() - start) * 1000, 2)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration}ms)")
    return response


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/health", tags=["Sistema"])
async def health_check():
    """Verificación de estado del servicio y modelo"""
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "model_version": predictor.get_version() if predictor else None
    }


@app.get("/model/info", tags=["Modelo"])
async def model_info():
    """Retorna metadata del modelo activo"""
    try:
        with open("models/model_metadata.json") as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Metadata del modelo no encontrada")


@app.post("/predict", response_model=PredictionResponse, tags=["Predicción"])
async def predict(request: PredictionRequest):
    """
    Predice el porcentaje de merma esperado para una corrida de producción.

    - **temperatura**: Temperatura en °C (rango típico: 50–110)
    - **velocidad**: Velocidad de línea en unidades/min
    - **turno**: mañana | tarde | noche
    - **producto**: A | B | C | D
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    try:
        result = predictor.predict_single(request)
        logger.info(f"Predicción: {result['merma_porcentaje']}% | Input: {request.dict()}")
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Error en predicción: {e}")
        raise HTTPException(status_code=500, detail="Error interno en predicción")


@app.post("/predict/batch", tags=["Predicción"])
async def predict_batch(request: BatchPredictionRequest):
    """Predicción para múltiples registros (útil para análisis histórico)"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")

    if len(request.registros) > 1000:
        raise HTTPException(status_code=400, detail="Máximo 1000 registros por lote")

    try:
        results = predictor.predict_batch(request.registros)
        return {"predicciones": results, "total": len(results)}
    except Exception as e:
        logger.error(f"Error en predicción batch: {e}")
        raise HTTPException(status_code=500, detail="Error interno en predicción batch")


# ─────────────────────────────────────────────
# MANEJADOR GLOBAL DE ERRORES
# ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Error no controlado: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Error interno del servidor", "type": type(exc).__name__}
    )