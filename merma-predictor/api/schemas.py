from pydantic import BaseModel, Field
from typing import List

class PredictionRequest(BaseModel):
    temperatura:        float = Field(..., ge=50, le=110)
    velocidad:          float = Field(..., ge=50, le=160)
    turno:              str
    producto:           str
    operador:           str   = Field(default="OP001")
    tiempo_ciclo:       float = Field(default=30.0)
    cantidad_producida: int   = Field(default=500)
    humedad:            float = Field(default=60.0)
    presion:            float = Field(default=5.0)

class PredictionResponse(BaseModel):
    merma_porcentaje:   float
    merma_absoluta:     float
    nivel_alerta:       str
    confianza:          str
    modelo_version:     str

class BatchPredictionRequest(BaseModel):
    registros: List[PredictionRequest]