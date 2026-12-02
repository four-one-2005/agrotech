"""Descarga el clima horario real de Santa Cruz de la Sierra.

Fuente principal: ERA5 (reanálisis del ECMWF) a través de la API histórica de
Open-Meteo, evaluado en las coordenadas del proyecto. Fuente de auditoría: la
estación oficial del aeropuerto Viru Viru (SLVR, código OMM 852440), que mide
temperatura, humedad y viento en superficie.

Genera:
    data/clima_santacruz.csv          serie horaria 2025-01-01 a 2026-11-30
    data/estacion_slvr_nov2026.csv    observaciones del mes simulado
    data/validacion_estacion.json     sesgo y error de ERA5 frente a SLVR
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

LATITUD = -17.7833
LONGITUD = -63.1821
INICIO = "2025-01-01"
FIN = "2026-11-30"
MES_INICIO = "2026-11-01"
MES_FIN = "2026-11-30"

URL_ERA5 = "https://archive-api.open-meteo.com/v1/archive"
URL_ESTACION = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data"
VARIABLES = [
    "temperatura_c",
    "humedad_relativa",
    "radiacion_wm2",
    "viento_kmh",
    "precipitacion_mm",
]


def descargar_era5(inicio: str = INICIO, fin: str = FIN) -> pd.DataFrame:
    """Serie horaria de ERA5 en las coordenadas del proyecto."""
    params = {
        "latitude": LATITUD,
        "longitude": LONGITUD,
        "start_date": inicio,
        "end_date": fin,
        "hourly": ",".join([
            "temperature_2m", "relative_humidity_2m", "shortwave_radiation",
            "wind_speed_10m", "precipitation",
        ]),
        "timezone": "America/La_Paz",
        "windspeed_unit": "kmh",
    }
    respuesta = requests.get(URL_ERA5, params=params, timeout=120)
    respuesta.raise_for_status()
    horario = respuesta.json()["hourly"]
    df = pd.DataFrame({
        "fecha": pd.to_datetime(horario["time"]),
        "temperatura_c": horario["temperature_2m"],
        "humedad_relativa": horario["relative_humidity_2m"],
        "radiacion_wm2": horario["shortwave_radiation"],
        "viento_kmh": horario["wind_speed_10m"],
        "precipitacion_mm": horario["precipitation"],
    })
    return df


def descargar_estacion(inicio: str = MES_INICIO,
                       fin: str = MES_FIN) -> pd.DataFrame:
    """Observaciones horarias de la estación SLVR (Viru Viru) en hora local."""
    desde = pd.Timestamp(inicio)
    hasta = pd.Timestamp(fin)
    params = {
        "station": "SLVR",
        "data": ["tmpf", "relh", "sknt"],
        "year1": desde.year, "month1": desde.month, "day1": desde.day,
        "year2": hasta.year, "month2": hasta.month, "day2": hasta.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": 3,
    }
    respuesta = requests.get(URL_ESTACION, params=params, timeout=120)
    respuesta.raise_for_status()
    df = pd.read_csv(io.StringIO(respuesta.text), na_values=["M"])
    df["fecha"] = pd.to_datetime(df["valid"])
    # El mes simulado está en hora local (UTC-4 todo el año en Santa Cruz).
    df["fecha"] = df["fecha"].dt.tz_localize("UTC").dt.tz_convert(
        "America/La_Paz").dt.tz_localize(None)
    df["temperatura_c"] = (df["tmpf"] - 32.0) * 5.0 / 9.0
    df["humedad_relativa"] = df["relh"]
    df["viento_kmh"] = df["sknt"] * 1.852
    return df[["fecha", "temperatura_c", "humedad_relativa", "viento_kmh"]]


def comparar(era5: pd.DataFrame, estacion: pd.DataFrame) -> dict:
    """Sesgo, error absoluto medio y RMSE de ERA5 frente a la estación."""
    comun = era5.merge(estacion, on="fecha", suffixes=("_era5", "_est"))
    informe: dict = {
        "estacion": "SLVR (Viru Viru), código OMM 852440",
        "horas_estacion": int(len(estacion)),
        "horas_comparadas": int(len(comun)),
    }
    for variable in ("temperatura_c", "humedad_relativa", "viento_kmh"):
        a = comun[f"{variable}_era5"].to_numpy(dtype=float)
        b = comun[f"{variable}_est"].to_numpy(dtype=float)
        valido = np.isfinite(a) & np.isfinite(b)
        a, b = a[valido], b[valido]
        diferencia = a - b
        informe[variable] = {
            "n": int(valido.sum()),
            "media_era5": round(float(a.mean()), 2),
            "media_estacion": round(float(b.mean()), 2),
            "sesgo": round(float(diferencia.mean()), 2),
            "mae": round(float(np.abs(diferencia).mean()), 2),
            "rmse": round(float(np.sqrt(np.mean(diferencia ** 2))), 2),
        }
    return informe


def main() -> None:
    DATOS.mkdir(parents=True, exist_ok=True)

    print(f"1/3  Descargando ERA5 {INICIO} a {FIN}...")
    era5 = descargar_era5()
    era5.to_csv(DATOS / "clima_santacruz.csv", index=False,
                date_format="%Y-%m-%d %H:%M", encoding="utf-8",
                quoting=csv.QUOTE_MINIMAL)
    print(f"     {len(era5)} horas · {len(era5.columns) - 1} variables")

    print(f"2/3  Descargando la estación SLVR {MES_INICIO} a {MES_FIN}...")
    estacion = descargar_estacion()
    estacion.to_csv(DATOS / "estacion_slvr_nov2026.csv", index=False,
                    date_format="%Y-%m-%d %H:%M", encoding="utf-8")
    print(f"     {len(estacion)} horas · faltantes de temperatura: "
          f"{int(estacion['temperatura_c'].isna().sum())}")

    print("3/3  Comparando ERA5 con la estación...")
    mes = era5[(era5["fecha"] >= pd.Timestamp(MES_INICIO))
               & (era5["fecha"] <= pd.Timestamp(MES_FIN) + pd.Timedelta(hours=23))]
    informe = comparar(mes.reset_index(drop=True), estacion.reset_index(drop=True))
    (DATOS / "validacion_estacion.json").write_text(
        json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

    t = informe["temperatura_c"]
    print(f"     temperatura: ERA5 {t['media_era5']} °C · estación "
          f"{t['media_estacion']} °C · sesgo {t['sesgo']:+.2f} °C · "
          f"RMSE {t['rmse']:.2f} °C")
    r = informe["humedad_relativa"]
    print(f"     humedad: sesgo {r['sesgo']:+.2f} puntos · RMSE {r['rmse']:.2f}")
    v = informe["viento_kmh"]
    print(f"     viento: sesgo {v['sesgo']:+.2f} km/h · RMSE {v['rmse']:.2f}")


if __name__ == "__main__":
    main()
