# Resultados de AgroTech

## Datos y validación

- Fuente del clima: ERA5 (reanálisis del ECMWF) vía Open-Meteo, coordenadas [-17.7833, -63.1821].
- Periodo de entrenamiento: 2025-01-01 a 2026-10-31.
- Periodo simulado: 2026-11-01 a 2026-11-30.
- Auditoría con la estación SLVR: sesgo -0.79 °C, RMSE 1.67 °C.

## Tabla 6. Metas y resultados por módulo

| Módulo | Métrica | Meta | Resultado |
|---|---|---|---|
| RNA | MAE temperatura a 4 h (°C) | ≤ 1.5 | 1.00 |
| RNA | Mejora frente a persistencia (%) | > 0 | 46.5 |
| SOM | Exactitud frente a etiquetas (%) | ≥ 85 | 96.5 |
| SOM | Error de cuantización | decreciente | 0.720 (inicial 0.811) |
| Hopfield | Recuperación con 15 % de ruido (%) | ≥ 90 | 95.0 |
| Difusa | Tiempo con humedad en rango óptimo (%) | mayor que ON/OFF | 99.9 vs 74.3 |
| Genético | Reducción del costo mensual (%) | > 0 | 6.3 |

## Tabla 7. Comparación de escenarios

| Indicador | ON/OFF | ON/OFF + Hopfield | AgroTech |
|---|---|---|---|
| Consumo de agua (L) | 8480.00 | 8880.00 | 7034.83 |
| Consumo de energía (kWh) | 361.50 | 361.50 | 353.15 |
| Costo total del mes (Bs) | 335.08 | 336.48 | 324.68 |
| Rendimiento simulado (índice) | 55.40 | 55.28 | 57.55 |
| Cosecha estimada (kg/m²) | 1.75 | 1.74 | 1.81 |
| Tiempo fuera de rango (%) | 60.64 | 68.25 | 39.06 |

- Ahorro de agua: **17.0 %**
- Ahorro de energía: **2.3 %**
- Ahorro de costo total: **3.1 %**
- Mejora de rendimiento: **3.9 %**
- Mejora de cosecha: **3.9 %**

## Convergencia del paso de integración

| Paso (s) | Agua (L) | Energía (kWh) | Rendimiento | Diferencia máx. (%) |
|---|---|---|---|---|
| 60 | 834.80 | 42.239 | 50.597 | 0.0000 |
| 10 | 834.90 | 42.232 | 50.649 | 0.1025 |
| 1 | 834.91 | 42.230 | 50.658 | 0.1208 |

Etapa del cultivo detectada por el SOM: **floración**
Plan del AG: EC promedio 1.95 mS/cm, luz 2.70 h/día
