"""Descarga el clima horario real de Santa Cruz de la Sierra (Open-Meteo).

Genera ``data/clima_santacruz.csv`` con las columnas:
fecha, temperatura_c, radiacion_wm2, humedad_relativa.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import requests

LATITUD = -17.7833
LONGITUD = -63.1821
INICIO = "2025-01-01"
FIN = "2025-12-31"
URL = "https://archive-api.open-meteo.com/v1/archive"
DESTINO = Path(__file__).parent / "data" / "clima_santacruz.csv"


def descargar() -> dict:
    params = {
        "latitude": LATITUD,
        "longitude": LONGITUD,
        "start_date": INICIO,
        "end_date": FIN,
        "hourly": "temperature_2m,shortwave_radiation,relative_humidity_2m",
        "timezone": "America/La_Paz",
    }
    respuesta = requests.get(URL, params=params, timeout=90)
    respuesta.raise_for_status()
    return respuesta.json()


def main() -> None:
    datos = descargar()
    horario = datos["hourly"]
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    with DESTINO.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["fecha", "temperatura_c", "radiacion_wm2", "humedad_relativa"])
        for i, fecha in enumerate(horario["time"]):
            escritor.writerow([
                fecha,
                horario["temperature_2m"][i],
                horario["shortwave_radiation"][i],
                horario["relative_humidity_2m"][i],
            ])
    print(f"Guardadas {len(horario['time'])} horas en {DESTINO}")


if __name__ == "__main__":
    main()
