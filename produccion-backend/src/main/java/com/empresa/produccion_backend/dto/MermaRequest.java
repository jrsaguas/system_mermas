package com.empresa.produccion_backend.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class MermaRequest {

    private Double temperatura;
    private Double velocidad;
    private String turno;
    private String producto;

    @Builder.Default
    private String operador = "OP001";

    @Builder.Default
    @JsonProperty("tiempo_ciclo")
    private Double tiempoCiclo = 30.0;

    @Builder.Default
    @JsonProperty("cantidad_producida")
    private Integer cantidadProducida = 500;

    @Builder.Default
    private Double humedad = 60.0;

    @Builder.Default
    private Double presion = 5.0;
}