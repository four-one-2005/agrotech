# AgroTech — Automatización de invernaderos inteligentes de alta precisión

Sistema híbrido de inteligencia artificial que controla el microclima de un
invernadero hidropónico y planifica el consumo de agua, nutrientes y luz
artificial. Integra cinco técnicas complementarias:

| Módulo | Técnica | Función |
|---|---|---|
| `rna.py` | Perceptrón multicapa con backpropagation | Pronóstico de temperatura y radiación a 4 h |
| `som.py` | Mapa autoorganizado (SOM) + K-means | Clasificación del estado del cultivo |
| `hopfield.py` | Red de Hopfield | Limpieza de lecturas ruidosas de humedad y pH |
| `difusa.py` | Lógica difusa Mamdani (9 reglas) | Control de riego y ventilación en tiempo real |
| `genetico.py` | Algoritmo genético (DEAP) | Plan mensual de nutrientes y luz al menor costo |

El sistema se valida con un simulador del invernadero (`simulador.py`) y se
compara contra un control convencional de encendido y apagado (ON/OFF) con
histéresis y muestreo cada 10 minutos.

## Requisitos

- Python 3.11 o superior (probado con Python 3.14.5)
- Windows, Linux o macOS

## Instalación

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Ejecución

El repositorio incluye el clima horario ERA5 de Santa Cruz de la Sierra desde enero de 2025 hasta noviembre de 2026 (`16 776` horas) en `data/clima_santacruz.csv`, junto con la auditoría frente a la estación oficial de Viru Viru (`SLVR`) en `data/validacion_estacion.json`. Para descargarlo de nuevo desde Open-Meteo e IEM:

```bash
python fetch_weather.py
```

Para ejecutar el sistema completo (entrenamiento, simulación comparativa de 3 escenarios, estudio de convergencia, figuras y resultados):

```bash
python main.py
```

Al terminar se actualizan:

- `resultados/fig_arquitectura.png`
- `resultados/fig_prediccion.png`
- `resultados/fig_som.png`
- `resultados/fig_hopfield.png`
- `resultados/fig_difusa.png`
- `resultados/fig_ga.png`
- `resultados/fig_comparacion.png`
- `resultados/fig_convergencia.png`
- `resultados/resultados.json`
- `resultados/resultados.md`
- `resultados/panel_datos.json` (entradas del panel interactivo)

## Pruebas

```bash
pytest -q
```

## Panel interactivo (laboratorio visual)

El proyecto incluye un panel interactivo autónomo (`panel/panel_agrotech.html`) que funciona sin conexión a internet y permite:

- Reproducir la corrida documentada de 30 días (**Clima real · documentada**), con los mismos totales de `resultados.json`.
- Modificar parámetros del invernadero, costos, umbrales o ruido de sensores y volver a simular los 30 días en vivo desde el navegador (**Laboratorio**), con bitácora y exportación a CSV.
- Comparar la humedad, la temperatura, el **VPD (kPa)** o el costo acumulado de los dos controladores en una serie mensual, y alternar tema claro/oscuro o modo presentación.

Para abrirlo basta con hacer doble clic en `panel/panel_agrotech.html`. Atajos: `espacio` reproduce o pausa, `←`/`→` mueven medio día, `1`–`4` cambian la velocidad, `R` reinicia y `F` activa el modo presentación.

Si se modifica `main.py`, `simulador.py` o alguno de los archivos del panel, se puede regenerar y validar numéricamente el motor JavaScript contra Python con:

```bash
python panel/construir_datos.py     # exporta clima, plan y replay desde resultados/
python panel/generar_referencia.py  # corrida de referencia sin ruido
python panel/generar_panel.py       # valida con Node y ensambla el HTML
```

`generar_panel.py` ejecuta automáticamente `node panel/validar_motor.js` (requiere Node.js) y aborta si el motor JavaScript diverge del simulador en Python. La validación compara 52 totales en dos escenarios sin ruido (balance térmico + FAO-56), 60 puntos de la superficie difusa y 300 lecturas del limpiador de Hopfield; la diferencia máxima medida se imprime en el pie del panel.

## Datos meteorológicos

- **Motor de simulación:** reanálisis **ERA5** del ECMWF vía [Open-Meteo](https://open-meteo.com/) (API histórica), coordenadas de Santa Cruz de la Sierra (`-17.7833, -63.1821`), periodo `2025-01-01` a `2026-11-30` (`16 776` horas). Variables: temperatura a 2 m, humedad relativa, radiación solar global y viento a 10 m.
- **Auditoría de datos:** estación oficial del aeropuerto Viru Viru (**SLVR**, OMM `852440`, vía Iowa Environmental Mesonet). En noviembre de 2026 (`691` horas emparejadas), ERA5 presentó un sesgo térmico de `−0,79 °C` (`RMSE = 1,67 °C`), que se declara como incertidumbre de entrada.

La RNA se entrena con enero de 2025 – octubre de 2026 y se evalúa con noviembre de 2026, sin fuga de información del futuro. La simulación comparativa usa el mes completo de noviembre de 2026.

## Resultados de la última ejecución (v2 — noviembre de 2026)

### Metas por módulo

| Módulo | Métrica | Meta | Resultado |
|---|---|---|---|
| RNA | MAE de temperatura a 4 h (°C) | ≤ 1,5 | **1,00** (0,83 promedio) |
| RNA | Mejora frente a persistencia (%) | > 0 | **46,5** |
| SOM | Exactitud frente a etiquetas (%) | ≥ 85 | **96,5** |
| SOM | Error de cuantización | decreciente | **0,720** (inicial 0,811) |
| Hopfield | Recuperación con 15 % de ruido (%) | ≥ 90 | **95,0** |
| Difusa | Humedad en rango óptimo (%) | > ON/OFF | **99,9 vs 74,3** |
| Genético | Reducción del costo mensual (%) | > 0 | **6,3** |

### Comparación de escenarios (noviembre de 2026)

| Indicador | ON/OFF | ON/OFF + Hopfield | AgroTech | AgroTech vs ON/OFF |
|---|---|---|---|---|
| Consumo de agua (L) | 8 480,00 | 8 880,00 | 7 034,83 | **−17,0 %** |
| Consumo de energía (kWh) | 361,50 | 361,50 | 353,15 | **−2,3 %** |
| Costo total del mes (Bs) | 335,08 | 336,48 | 324,68 | **−3,1 %** |
| Rendimiento simulado (índice) | 55,40 | 55,28 | 57,55 | **+3,9 %** |
| Cosecha estimada (kg/m²) | 1,75 | 1,74 | 1,81 | **+3,9 %** |
| Tiempo fuera de rango (%) | 60,64 | 68,25 | 39,06 | **−35,6 %** |

### Convergencia del paso de integración (3 días)

| Paso (s) | Agua (L) | Energía (kWh) | Rendimiento | Diferencia máx. (%) |
|---|---|---|---|---|
| 60 | 834,80 | 42,239 | 50,597 | 0,0000 |
| 10 | 834,90 | 42,232 | 50,649 | 0,1025 |
| 1 | 834,91 | 42,230 | 50,658 | **0,1208** |

La etapa detectada por el SOM fue **floración** (`Kc = 1,05`). El plan del algoritmo genético, conectado al objetivo de EC del clúster SOM (`1,95 mS/cm`), promedió `EC = 1,95 mS/cm` y `2,70 h/día` de luz artificial.

## Estructura del proyecto

```
agrotech/
├── main.py              # Orquestación, controladores, figuras y reportes
├── simulador.py         # Modelo del invernadero y control ON/OFF
├── rna.py               # Pronóstico con perceptrón multicapa
├── som.py               # Mapa autoorganizado y agrupamiento
├── hopfield.py          # Red de Hopfield y limpiador de lecturas
├── difusa.py            # Controlador Mamdani
├── genetico.py          # Algoritmo genético con DEAP
├── fetch_weather.py     # Descarga del clima desde Open-Meteo
├── data/
│   └── clima_santacruz.csv
├── panel/
│   ├── panel_agrotech.html  # Entregable autónomo (HTML único, sin internet)
│   ├── motor.js             # Motor de simulación portado a JavaScript
│   ├── ui.js                # Interfaz, gráficos, pruebas rápidas y bitácora CSV
│   ├── plantilla.html       # Plantilla base del panel
│   ├── estilos.css          # Hoja de estilos (claro, oscuro y presentación)
│   ├── construir_datos.py   # Exporta clima, plan, tablas y replay a JSON
│   ├── generar_referencia.py # Corrida de referencia del simulador de Python
│   ├── generar_panel.py     # Valida el motor y ensambla panel_agrotech.html
│   ├── validar_motor.js     # Validación numérica Node.js vs Python
│   ├── datos_motor.json     # Carga generada que consume el panel
│   └── referencia.json      # Totales y puntos de control para la validación
├── docs/
│   └── AgroTech_Documentacion.docx  # Documento final del proyecto (APA)
├── resultados/          # Figuras y reportes generados
├── tests/
│   └── test_modulos.py
├── requirements.txt
└── README.md
```

## Documentación

El informe completo del proyecto, con marco teórico, desarrollo, resultados y
conclusiones en formato APA, está en
[`docs/AgroTech_Documentacion.docx`](docs/AgroTech_Documentacion.docx).

## Autor

Samir Oliva Pérez — Universidad Nacional del Oriente (UNO), Santa Cruz de la
Sierra, Bolivia. Proyecto final de Inteligencia Artificial, 2026.
