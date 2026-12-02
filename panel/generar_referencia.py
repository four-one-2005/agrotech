"""Genera la corrida de referencia para validar el motor del panel.

Ejecuta el simulador de Python sin ruido de sensores, con los mismos datos
que usa el panel, y guarda los totales junto con pruebas puntuales del
controlador difuso y del limpiador de Hopfield.

Uso:
    python panel/generar_referencia.py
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
from hopfield import LimpiadorLecturas, entrenar_limpiador  # noqa: E402
from main import ControlAgroTech  # noqa: E402
from simulador import (MINUTOS_DIA, Clima, ControlOnOff,  # noqa: E402
                       Parametros, simular)

PANEL = Path(__file__).resolve().parent
ENTRADA = PANEL / "datos_motor.json"
SALIDA = PANEL / "referencia.json"


def decodificar(texto: str, tipo) -> np.ndarray:
    crudo = base64.b64decode(texto)
    return np.frombuffer(crudo, dtype=tipo).copy()


def totales(resultado: dict) -> dict:
    claves = ("agua_l", "energia_kwh", "costo_agua_bs", "costo_energia_bs",
              "costo_nutrientes_bs", "costo_total_bs", "rendimiento",
              "tiempo_fuera_rango_pct", "tiempo_humedad_optima_pct")
    return {k: float(resultado[k]) for k in claves}


def main() -> None:
    datos = json.loads(ENTRADA.read_text(encoding="utf-8"))
    dias = int(datos["meta"]["dias"])

    p = Parametros()
    p.sigma_theta = 0.0
    p.sigma_ph = 0.0
    p.sigma_t = 0.0
    p.sigma_ec = 0.0

    clima = Clima(np.asarray(datos["clima"]["t"]),
                  np.asarray(datos["clima"]["rad"]))
    pron_t = np.repeat(np.asarray(datos["pronostico"]["t"]), 60)
    pron_r = np.repeat(np.asarray(datos["pronostico"]["rad"]), 60)
    etapa = np.asarray(datos["etapa"], dtype=int)
    plan_ec = np.asarray(datos["plan"]["ec"])
    plan_luz = np.asarray(datos["plan"]["luz"])
    rad_min = clima.por_minuto(dias * MINUTOS_DIA)[1]

    difuso = ControladorDifuso(resolucion=41)

    base = simular(ControlOnOff(p), clima, dias=dias, p=p, semilla=5)
    agro = simular(
        ControlAgroTech(difuso, pron_t, pron_r, rad_min, plan_ec, plan_luz, etapa),
        clima, dias=dias, p=p, semilla=5)

    # Segundo escenario: otro umbral de luz y de CE en el control fijo, otras
    # bandas óptimas y otros costos. Sirve para validar el camino que usa el
    # laboratorio cuando el usuario mueve los controles.
    p_alt = Parametros()
    p_alt.sigma_theta = 0.0
    p_alt.sigma_ph = 0.0
    p_alt.sigma_t = 0.0
    p_alt.sigma_ec = 0.0
    p_alt.costo_energia_bs_kwh = 1.2
    p_alt.costo_agua_bs_l = 0.005
    p_alt.t_opt = [20.0, 28.0]
    p_alt.theta_opt = [60.0, 78.0]
    control_alt = ControlOnOff(p_alt)
    control_alt.horas_luz = 4.0
    control_alt.ec_objetivo = 2.0
    base_alt = simular(control_alt, clima, dias=dias, p=p_alt, semilla=5)
    agro_alt = simular(
        ControlAgroTech(difuso, pron_t, pron_r, rad_min, plan_ec, plan_luz, etapa),
        clima, dias=dias, p=p_alt, semilla=5)

    # Superficie difusa: puntos repartidos por el universo de discurso.
    generador = np.random.default_rng(21)
    puntos = np.column_stack([
        generador.uniform(20.0, 100.0, 60),
        generador.uniform(5.0, 45.0, 60),
    ])
    agua_difusa, vent_difusa = [], []
    for humedad, temperatura in puntos:
        agua, ventilador = difuso.calcular(humedad, temperatura)
        agua_difusa.append(float(agua))
        vent_difusa.append(float(ventilador))

    # Limpiador de Hopfield con orden secuencial (el que replica el panel).
    red = entrenar_limpiador()
    limpiador = LimpiadorLecturas(red, modo_orden="secuencial")
    indice = np.arange(300)
    theta = 70.0 + 8.0 * np.sin(indice / 18.0) + generador.normal(0.0, 2.0, 300)
    ph = 6.0 + generador.normal(0.0, 0.1, 300)
    entradas, salidas = [], []
    for t, h in zip(theta, ph):
        limpio = limpiador(float(t), float(h))
        entradas.append([float(t), float(h)])
        salidas.append([float(limpio[0]), float(limpio[1])])

    referencia = {
        "core": {"onoff": totales(base), "agro": totales(agro)},
        "alternativa": {"onoff": totales(base_alt), "agro": totales(agro_alt)},
        "difusa": {"puntos": puntos.tolist(),
                   "agua": agua_difusa, "ventilador": vent_difusa},
        "limpiador": {"entradas": entradas, "salidas": salidas},
    }

    reales = json.loads(
        (RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))
    referencia["real"] = reales["comparacion"]
    SALIDA.write_text(json.dumps(referencia, separators=(",", ":")),
                      encoding="utf-8")
    print(f"Referencia generada: {SALIDA}")
    print(f"  agua ON/OFF = {base['agua_l']:.4f} L | "
          f"agua AgroTech = {agro['agua_l']:.4f} L")
    print(f"  costo ON/OFF = {base['costo_total_bs']:.4f} Bs | "
          f"costo AgroTech = {agro['costo_total_bs']:.4f} Bs")


if __name__ == "__main__":
    main()
