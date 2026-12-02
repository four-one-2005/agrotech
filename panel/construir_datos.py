"""Construye ``datos_motor.json``, la carga que consume el panel.

Reúne tres bloques:

1. **Entradas del modelo** (clima horario real, pronóstico de la RNA, etapa
   del SOM y plan del algoritmo genético) exportadas por ``main.py``.
2. **Tablas aprendidas** (superficie difusa y red de Hopfield), que el panel
   necesita para volver a simular en el navegador.
3. **Replay exacto** de la corrida documentada, muestreado cada 5 minutos a
   partir de los ``.npz``; los acumulados se recalculan con las mismas
   constantes del simulador y se verifican contra ``resultados.json``.

Uso:
    python panel/construir_datos.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from difusa import ControladorDifuso  # noqa: E402
from hopfield import (CODIGOS_PH, CODIGOS_THETA,  # noqa: E402
                      entrenar_limpiador)

PANEL = Path(__file__).resolve().parent
ENTRADA = RAIZ / "resultados" / "panel_datos.json"
RESULTADOS = RAIZ / "resultados" / "resultados.json"
SERIES = {
    "onoff": RAIZ / "resultados" / "serie_onoff.npz",
    "agro": RAIZ / "resultados" / "serie_agrotech.npz",
}
SALIDA = PANEL / "datos_motor.json"

CAMPOS_SERIE = (
    "t_int", "theta", "ph", "ec", "agua", "ventilador", "calefactor",
    "luz", "crecimiento", "agua_l", "energia_kwh", "costo_bs", "fuera_pct",
)
MUESTRAS = 8641          # cada 5 minutos, con los extremos incluidos
ESCALA_RUIDO = 1000      # los normales se guardan como enteros de 16 bits
TOLERANCIA = 1e-6


def base64_array(valores: np.ndarray, tipo: str) -> str:
    """Codifica un arreglo contiguo en base64 (little-endian)."""
    return base64.b64encode(
        np.ascontiguousarray(valores, dtype=tipo).tobytes()).decode("ascii")


def acumulados(z, plan_ec: np.ndarray | None) -> dict[str, np.ndarray]:
    """Recalcula los acumulados que no están en el ``.npz``.

    Usa exactamente las mismas expresiones que ``simulador.simular`` para que
    el replay del panel coincida con la corrida documentada.
    """
    minutos = z["agua"].size
    agua_l = np.cumsum(z["agua"] * 0.15 * 0.25)
    energia = np.cumsum(
        (0.05 * z["ventilador"] + 1.2 * z["calefactor"] + 0.8 * z["luz"]) / 60.0)
    if plan_ec is None:
        nutrientes = 0.3 * 1.8 * np.arange(1, minutos + 1) / 1440.0
    else:
        dia = np.arange(minutos) // 1440
        nutrientes = np.cumsum(0.3 * plan_ec[dia] / 1440.0)
    fuera = np.cumsum(
        ~((z["t_int"] >= 19.0) & (z["t_int"] <= 29.0)
          & (z["theta"] >= 58.0) & (z["theta"] <= 80.0))
    ) * 100.0 / np.arange(1, minutos + 1)

    return {
        "t_int": z["t_int"],
        "theta": z["theta"],
        "ph": z["ph"],
        "ec": z["ec"],
        "agua": z["agua"],
        "ventilador": z["ventilador"],
        "calefactor": z["calefactor"],
        "luz": z["luz"],
        "crecimiento": z["crecimiento"],
        "agua_l": agua_l,
        "energia_kwh": energia,
        "costo_bs": agua_l * 0.0035 + energia * 0.8 + nutrientes,
        "fuera_pct": fuera,
    }


def replay(nombre: str, plan_ec: np.ndarray | None) -> dict:
    with np.load(SERIES[nombre]) as z:
        series = acumulados(z, plan_ec)
    minutos = series["t_int"].size
    indices = np.round(np.linspace(0, minutos - 1, MUESTRAS)).astype(int)

    salida = {"m": int(MUESTRAS), "n": int(minutos)}
    for campo in CAMPOS_SERIE:
        salida[campo] = base64_array(series[campo][indices], "<f4")
    return salida


def verificar(nombre: str, series: dict[str, np.ndarray],
              reales: dict) -> None:
    """Comprueba que los acumulados recalculados son los documentados."""
    parejas = (
        ("agua_l", "agua_l"), ("energia_kwh", "energia_kwh"),
        ("costo_bs", "costo_total_bs"),
        ("fuera_pct", "tiempo_fuera_rango_pct"),
    )
    for propio, ajeno in parejas:
        obtenido = float(series[propio][-1])
        esperado = float(reales[ajeno])
        if abs(obtenido - esperado) > TOLERANCIA:
            raise SystemExit(
                f"El replay de '{nombre}' no coincide en {propio}: "
                f"{obtenido!r} frente a {esperado!r}.")


def main() -> None:
    if not ENTRADA.exists():
        raise SystemExit(
            "Falta resultados/panel_datos.json. Ejecuta primero 'python main.py'.")

    crudo = json.loads(ENTRADA.read_text(encoding="utf-8"))
    reales = json.loads(RESULTADOS.read_text(encoding="utf-8"))["comparacion"]
    dias = int(crudo["meta"]["dias"])
    horas = dias * 24

    for clave in ("clima", "pronostico"):
        if len(crudo[clave]["t"]) < horas:
            raise SystemExit(f"La serie '{clave}' no cubre los {dias} días.")

    plan_ec = np.asarray(crudo["plan"]["ec"][:dias], dtype=float)
    plan_luz = np.asarray(crudo["plan"]["luz"][:dias], dtype=float)

    difuso = ControladorDifuso(resolucion=41)
    _, _, superficie_agua, superficie_vent = difuso.superficie()
    red = entrenar_limpiador()

    # Ruido estandarizado de la corrida real. ``simulador.simular`` consume
    # tres bloques de n normales (theta, pH, temperatura) y luego uno por
    # minuto para la CE; se replica ese mismo orden con la semilla 5.
    generador = np.random.default_rng(int(crudo["meta"]["semilla"]))
    minutos = dias * 1440
    normales = {
        "theta": generador.standard_normal(minutos),
        "ph": generador.standard_normal(minutos),
        "t": generador.standard_normal(minutos),
        "ec": generador.standard_normal(minutos),
    }

    datos = {
        "meta": crudo["meta"],
        "clima": {
            "t": [round(float(v), 4) for v in crudo["clima"]["t"][:horas]],
            "rad": [round(float(v), 3) for v in crudo["clima"]["rad"][:horas]],
        },
        "pronostico": {
            "t": [round(float(v), 4) for v in crudo["pronostico"]["t"][:horas]],
            "rad": [round(float(v), 3) for v in crudo["pronostico"]["rad"][:horas]],
        },
        "etapa": [int(v) for v in crudo["etapa"][:horas]],
        "plan": {
            "ec": [round(float(v), 5) for v in plan_ec],
            "luz": [round(float(v), 5) for v in plan_luz],
        },
        "difusa": {
            "malla_h": [float(v) for v in difuso.malla_humedad],
            "malla_t": [float(v) for v in difuso.malla_temperatura],
            "agua": base64_array(superficie_agua.ravel(), "<f8"),
            "ventilador": base64_array(superficie_vent.ravel(), "<f8"),
        },
        "hopfield": {
            "pesos": base64_array(red.W, "<f8"),
            "codigos_theta": base64_array(CODIGOS_THETA, "<i1"),
            "codigos_ph": base64_array(CODIGOS_PH, "<i1"),
        },
        "ruido": {
            "escala": ESCALA_RUIDO,
            "theta": base64_array(
                np.round(normales["theta"] * ESCALA_RUIDO), "<i2"),
            "ph": base64_array(np.round(normales["ph"] * ESCALA_RUIDO), "<i2"),
            "t": base64_array(np.round(normales["t"] * ESCALA_RUIDO), "<i2"),
            "ec": base64_array(np.round(normales["ec"] * ESCALA_RUIDO), "<i2"),
        },
        "replay": {
            "onoff": replay("onoff", None),
            "agro": replay("agro", plan_ec),
        },
    }

    with np.load(SERIES["onoff"]) as z:
        verificar("onoff", acumulados(z, None), reales["onoff"])
    with np.load(SERIES["agro"]) as z:
        verificar("agro", acumulados(z, plan_ec), reales["agrotech"])

    SALIDA.write_text(
        json.dumps(datos, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8")
    print(f"Datos del motor exportados: {SALIDA} "
          f"({SALIDA.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
