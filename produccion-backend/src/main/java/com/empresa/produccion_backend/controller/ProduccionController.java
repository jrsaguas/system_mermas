// Línea 1:
package com.empresa.produccion_backend.controller;

// Imports (líneas 3, 4 y 5):
import com.empresa.produccion_backend.dto.MermaRequest;
import com.empresa.produccion_backend.dto.MermaResponse;
import com.empresa.produccion_backend.service.MermaService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/v1/produccion")
@RequiredArgsConstructor
@CrossOrigin(origins = "*")
public class ProduccionController {

    private final MermaService mermaService;

    @PostMapping("/predecir-merma")
    public ResponseEntity<MermaResponse> predecirMerma(
            @RequestBody MermaRequest request) {

        MermaResponse response = mermaService.predecirMerma(request);
        return ResponseEntity.ok(response);
    }

    // Endpoint de prueba para verificar que Spring Boot está vivo
    @GetMapping("/health")
    public ResponseEntity<String> health() {
        return ResponseEntity.ok("Sistema de produccion activo");
    }
}