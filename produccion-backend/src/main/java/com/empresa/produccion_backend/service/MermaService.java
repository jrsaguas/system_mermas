package com.empresa.produccion_backend.service;

import com.empresa.produccion_backend.dto.MermaRequest;
import com.empresa.produccion_backend.dto.MermaResponse;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.*;

@Slf4j
@Service
public class MermaService {

    private final RestTemplate restTemplate;

    @Value("${ml.api.url:http://localhost:8000}")
    private String mlApiUrl;

    public MermaService() {
        this.restTemplate = new RestTemplate();
    }

    public MermaResponse predecirMerma(MermaRequest request) {
        String url = mlApiUrl + "/predict";

        // Aplicar valores por defecto si vienen nulos
        if (request.getOperador() == null)         request.setOperador("OP001");
        if (request.getTiempoCiclo() == null)      request.setTiempoCiclo(30.0);
        if (request.getCantidadProducida() == null) request.setCantidadProducida(500);
        if (request.getHumedad() == null)          request.setHumedad(60.0);
        if (request.getPresion() == null)          request.setPresion(5.0);

        log.info("Llamando API ML → turno={}, producto={}, temp={}, operador={}, ciclo={}, cantidad={}, humedad={}, presion={}",
                request.getTurno(), request.getProducto(), request.getTemperatura(),
                request.getOperador(), request.getTiempoCiclo(),
                request.getCantidadProducida(), request.getHumedad(), request.getPresion());

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        HttpEntity<MermaRequest> entity = new HttpEntity<>(request, headers);

        try {
            ResponseEntity<MermaResponse> response = restTemplate.exchange(
                url,
                HttpMethod.POST,
                entity,
                MermaResponse.class
            );

            MermaResponse resultado = response.getBody();
            log.info("Prediccion recibida: {}% - Alerta: {}",
                    resultado.getMermaPorcentaje(), resultado.getNivelAlerta());

            return resultado;

        } catch (Exception e) {
            log.error("Error llamando API ML: {}", e.getMessage());
            throw new RuntimeException("No se pudo obtener prediccion de merma: " + e.getMessage());
        }
    }
}