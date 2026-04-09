# ─── predictor.py ─────────────────────────────

import joblib
import pandas as pd
import json
import os
import logging
from schemas import PredictionRequest, PredictionResponse

logger = logging.getLogger("merma-api.predictor")

class MermaPredictor:
    def __init__(self, model_path: str):
        self.pipeline = joblib.load(model_path)
        self.version  = self._load_version()
        logger.info(f"Modelo v{self.version} cargado desde {model_path}")

    def _load_version(self) -> str:
        try:
            with open("models/model_metadata.json") as f:
                return json.load(f).get("version", "unknown")
        except:
            return "unknown"

    def get_version(self) -> str:
        return self.version

    def _clasificar_alerta(self, merma: float) -> str:
        if merma < 5:   return "BAJO"
        if merma < 10:  return "MEDIO"
        if merma < 20:  return "ALTO"
        return "CRÍTICO"

    def predict_single(self, request: PredictionRequest) -> dict:
        df = pd.DataFrame([request.dict()])

        # Renombrar para coincidir con features de entrenamiento
        df.rename(columns={"turno": "turno", "producto": "producto"}, inplace=True)

        merma = float(self.pipeline.predict(df)[0])
        merma = max(0, round(merma, 2))  # no puede ser negativa

        merma_absoluta = round(merma / 100 * request.cantidad_producida, 1)

        return {
            "merma_porcentaje": merma,
            "merma_absoluta":   merma_absoluta,
            "nivel_alerta":     self._clasificar_alerta(merma),
            "confianza":        f"{max(0, merma - 2):.1f}% – {merma + 2:.1f}%",
            "modelo_version":   self.version
        }

    def predict_batch(self, registros: list) -> list:
        resultados = []
        for r in registros:
            resultados.append(self.predict_single(r))
        return resultados