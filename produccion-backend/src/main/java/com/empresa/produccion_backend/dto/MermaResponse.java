package com.empresa.produccion_backend.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

@Data
public class MermaResponse {

    @JsonProperty("merma_porcentaje")
    private Double mermaPorcentaje;

    @JsonProperty("merma_absoluta")
    private Double mermaAbsoluta;

    @JsonProperty("nivel_alerta")
    private String nivelAlerta;

    private String confianza;

    @JsonProperty("modelo_version")
    private String modeloVersion;
}