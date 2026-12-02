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

El repositorio incluye el clima horario real de Santa Cruz de la Sierra para
todo 2025 en `data/clima_santacruz.csv`. Para descargarlo de nuevo desde
Open-Meteo:

```bash
python fetch_weather.py
```

Para ejecutar el sistema completo (entrenamiento, simulación comparativa,
figuras y resultados):

```bash
python main.py
```

El ciclo tarda alrededor de 2 minutos en un Intel Core i7-10850H. Al terminar
se actualizan:

- `resultados/fig_prediccion.png`
- `resultados/fig_som.png`
- `resultados/fig_hopfield.png`
- `resultados/fig_difusa.png`
- `resultados/fig_ga.png`
- `resultados/fig_comparacion.png`
- `resultados/resultados.json`
- `resultados/resultados.md`
- `resultados/panel_datos.json` (entradas del panel interactivo)

## Pruebas

```bash
pytest -q
```

## Panel interactivo (laboratorio visual)

El proyecto incluye un panel interactivo autónomo (`panel/panel_agrotech.html`) que funciona sin conexión a internet y permite:

- Reproducir la corrida documentada de 30 días (**Datos reales**), con los mismos totales de `resultados.json`.
- Modificar parámetros del invernadero, costos, umbrales o ruido de sensores y volver a simular los 30 días en vivo desde el navegador (**Laboratorio**), con bitácora y exportación a CSV.
- Comparar la humedad, la temperatura o el costo acumulado de los dos controladores en una serie mensual, y alternar tema claro/oscuro o modo presentación.

Para abrirlo basta con hacer doble clic en `panel/panel_agrotech.html`. Atajos: `espacio` reproduce o pausa, `←`/`→` mueven medio día, `1`–`4` cambian la velocidad, `R` reinicia y `F` activa el modo presentación.

Si se modifica `main.py`, `simulador.py` o alguno de los archivos del panel, se puede regenerar y validar numéricamente el motor JavaScript contra Python con:

```bash
python panel/construir_datos.py     # exporta clima, plan y replay desde resultados/
python panel/generar_referencia.py  # corrida de referencia sin ruido
python panel/generar_panel.py       # valida con Node y ensambla el HTML
```

`generar_panel.py` ejecuta automáticamente `node panel/validar_motor.js` (requiere Node.js) y aborta si el motor JavaScript diverge del simulador en Python. La validación compara 36 totales en dos escenarios sin ruido, 60 puntos de la superficie difusa y 300 lecturas del limpiador de Hopfield; la diferencia máxima medida se imprime en el pie del panel.

## Datos meteorológicos

- Fuente: [Open-Meteo](https://open-meteo.com/) (API histórica)
- Ubicación: Santa Cruz de la Sierra, Bolivia (-17.7833, -63.1821)
- Periodo: 1 de enero a 31 de diciembre de 2025, resolución horaria
- Variables: temperatura a 2 m, radiación solar global y humedad relativa

La RNA se entrena con enero–octubre de 2025 y se evalúa con noviembre, sin
fuga de información del futuro. La simulación comparativa usa el mes completo
de noviembre de 2025.

## Resultados de la última ejecución

### Metas por módulo

| Módulo | Métrica | Meta | Resultado |
|---|---|---|---|
| RNA | MAE de temperatura (°C) | ≤ 1.5 | **0.79** |
| RNA | Mejora frente a persistencia (%) | > 0 | **45.4** |
| SOM | Exactitud frente a etiquetas (%) | ≥ 85 | **95.6** |
| SOM | Error de cuantización | decreciente | **0.692** (inicial 0.794) |
| Hopfield | Recuperación con 15 % de ruido (%) | ≥ 90 | **95.0** |
| Difusa | Humedad en rango óptimo (%) | > ON/OFF | **100.0 vs 85.6** |
| Genético | Reducción del costo mensual (%) | > 0 | **7.1** |

### Comparación ON/OFF vs AgroTech (noviembre de 2025)

| Indicador | Control ON/OFF | AgroTech | Diferencia |
|---|---|---|---|
| Consumo de agua (L) | 87.75 | 67.50 | −23.1 % |
| Consumo de energía (kWh) | 87.21 | 80.25 | −8.0 % |
| Costo total del mes (Bs) | 86.27 | 79.78 | −7.5 % |
| Rendimiento simulado (índice) | 77.53 | 80.49 | +3.8 % |
| Tiempo fuera de rango (%) | 35.41 | 13.20 | −62.7 % |

La etapa detectada por el SOM fue **floración**. El plan del algoritmo
genético promedió EC = 1.70 mS/cm y 2.77 h/día de luz artificial, frente al
plan fijo de referencia de EC = 1.80 mS/cm y 3.00 h/día.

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
