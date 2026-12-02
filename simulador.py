"""Simulador del invernadero hidropónico AgroTech.

Modelo dinámico simplificado (primer orden) de las variables que controla el
sistema: temperatura interior, humedad del sustrato, pH, conductividad
eléctrica (EC) e índice de crecimiento del cultivo.

El simulador avanza en pasos de un minuto y recibe el clima exterior ya
interpolado a esa resolución.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

MINUTOS_DIA = 1440


@dataclass
class Parametros:
    """Coeficientes configurables del invernadero."""

    # --- temperatura interior ---
    tau_termico_min: float = 9.0
    ganancia_radiacion: float = 6.5          # °C por kW/m2
    atenuacion_ventilador: float = 0.85
    enfriamiento_ventilador: float = 3.0     # °C a velocidad máxima
    potencia_calefactor: float = 12.0        # °C a potencia máxima
    t_inicial: float = 24.0

    # --- humedad del sustrato (% de capacidad) ---
    theta_inicial: float = 70.0
    et_base: float = 0.0040                  # %/min a 22 °C y sin radiación
    k_et_temperatura: float = 0.060          # por °C sobre 22
    k_et_radiacion: float = 0.900            # por kW/m2
    k_et_luz: float = 0.200                  # kW/m2 por unidad de luz artificial
    flujo_max: float = 0.150                 # %/min con la válvula al 100 %
    capacidad_campo: float = 82.0
    drenaje: float = 0.020
    litros_por_punto: float = 0.25           # litros por cada 1 % de humedad

    # --- pH / EC ---
    ph_inicial: float = 6.0
    ph_objetivo: float = 6.0
    tau_ph_min: float = 600.0
    ec_inicial: float = 1.8
    tau_ec_min: float = 240.0

    # --- cultivo ---
    edad_inicial_dias: float = 30.0
    crecimiento_max_diario: float = 0.012

    # --- rangos óptimos y límites (para el índice de crecimiento) ---
    t_opt: tuple[float, float] = (19.0, 29.0)
    t_lim: tuple[float, float] = (12.0, 38.0)
    theta_opt: tuple[float, float] = (58.0, 80.0)
    theta_lim: tuple[float, float] = (25.0, 95.0)
    ph_opt: tuple[float, float] = (5.5, 6.5)
    ph_lim: tuple[float, float] = (4.5, 8.0)
    ec_opt: tuple[float, float] = (1.55, 2.25)
    ec_lim: tuple[float, float] = (0.80, 3.20)

    # --- potencia de actuadores ---
    p_fan_kw: float = 0.050
    p_calefactor_kw: float = 1.200
    p_luz_kw: float = 0.800

    # --- costos ---
    costo_agua_bs_l: float = 0.0035
    costo_energia_bs_kwh: float = 0.800
    costo_nutrientes_bs_ec_dia: float = 0.300

    # --- ruido de sensores ---
    sigma_theta: float = 2.0
    sigma_ph: float = 0.10
    sigma_t: float = 0.35
    sigma_ec: float = 0.0008


def factor_optimo(valor: float, opt: tuple[float, float],
                  lim: tuple[float, float]) -> float:
    """Devuelve 1 dentro del rango óptimo y decae linealmente hasta 0."""
    opt_lo, opt_hi = opt
    lim_lo, lim_hi = lim
    if opt_lo <= valor <= opt_hi:
        return 1.0
    if valor < opt_lo:
        if valor <= lim_lo:
            return 0.0
        return (valor - lim_lo) / (opt_lo - lim_lo)
    if valor >= lim_hi:
        return 0.0
    return (lim_hi - valor) / (lim_hi - opt_hi)


class Clima:
    """Clima exterior horario interpolado a resolución de un minuto."""

    def __init__(self, temperatura_h: np.ndarray, radiacion_h: np.ndarray):
        self.temperatura_h = np.asarray(temperatura_h, dtype=float)
        self.radiacion_h = np.clip(np.asarray(radiacion_h, dtype=float), 0.0, None)

    def por_minuto(self, minutos: int) -> tuple[np.ndarray, np.ndarray]:
        horas = np.arange(self.temperatura_h.size, dtype=float)
        m = np.arange(minutos, dtype=float) / 60.0
        temp = np.interp(m, horas, self.temperatura_h)
        rad = np.interp(m, horas, self.radiacion_h)
        return temp, rad


class ControlOnOff:
    """Control convencional de encendido y apagado con histéresis y muestreo lento."""

    def __init__(self, p: Parametros, intervalo_min: int = 10):
        self.p = p
        self.intervalo = intervalo_min
        self.agua = 0.0
        self.ventilador = 0.0
        self.calefactor = 0.0
        self.horas_luz = 3.0
        self.ec_objetivo = 1.8

    def decidir(self, minuto: int, dia: int, t_med: float,
                theta_med: float, ph_med: float) -> dict:
        if minuto % self.intervalo == 0:
            self.agua = 1.0 if theta_med < 55.0 else (0.0 if theta_med > 88.0 else self.agua)
            self.ventilador = 1.0 if t_med > 31.0 else (0.0 if t_med < 29.0 else self.ventilador)
            self.calefactor = 1.0 if t_med < 18.5 else (0.0 if t_med > 19.5 else self.calefactor)
        hora_del_dia = (minuto % MINUTOS_DIA) / 60.0
        luz = 1.0 if hora_del_dia < self.horas_luz else 0.0
        return {
            "agua": self.agua,
            "ventilador": self.ventilador,
            "calefactor": self.calefactor,
            "luz": luz,
            "ec_objetivo": self.ec_objetivo,
        }


class ControlTemporizador:
    """Control convencional: riego y luz por horario fijo (encendido/apagado).

    Es el esquema más usado en invernaderos pequeños: no mide el estado del
    cultivo, solo cumple un programa de riegos y horas de luz.
    """

    def __init__(self, p: Parametros, horas_riego: tuple[float, ...] = (7.0, 13.0, 19.0),
                 duracion_min: int = 25, horas_luz: float = 3.0):
        self.p = p
        self.horas_riego = horas_riego
        self.duracion_min = duracion_min
        self.horas_luz = horas_luz
        self.calefactor = 0.0

    def decidir(self, minuto: int, dia: int, t_med: float,
                theta_med: float, ph_med: float) -> dict:
        hora = (minuto % MINUTOS_DIA) / 60.0
        minuto_dia = minuto % MINUTOS_DIA
        regando = any(
            int(h * 60) <= minuto_dia < int(h * 60) + self.duracion_min
            for h in self.horas_riego
        )
        if t_med < 18.5:
            self.calefactor = 1.0
        elif t_med > 19.5:
            self.calefactor = 0.0
        return {
            "agua": 1.0 if regando else 0.0,
            "ventilador": 1.0 if t_med > 31.0 else (0.0 if t_med < 29.0 else 0.5),
            "calefactor": self.calefactor,
            "luz": 1.0 if hora < self.horas_luz else 0.0,
            "ec_objetivo": 1.8,
        }


def simular(control: Callable, clima: Clima, dias: int = 30,
            p: Parametros | None = None, semilla: int = 0,
            limpiador: Callable | None = None,
            guardar_serie: bool = False) -> dict:
    """Ejecuta la simulación de ``dias`` días y devuelve los indicadores."""
    p = p or Parametros()
    rng = np.random.default_rng(semilla)
    n = dias * MINUTOS_DIA
    t_ext, radiacion = clima.por_minuto(n)

    ruido_theta = rng.normal(0.0, p.sigma_theta, n)
    ruido_ph = rng.normal(0.0, p.sigma_ph, n)
    ruido_t = rng.normal(0.0, p.sigma_t, n)

    t_int = p.t_inicial
    theta = p.theta_inicial
    ph = p.ph_inicial
    ec = p.ec_inicial

    crecimiento = 0.0
    agua_l = 0.0
    energia_kwh = 0.0
    nutrientes_bs = 0.0
    minutos_fuera = 0
    minutos_humedad_fuera = 0

    serie = {
        "t_ext": [], "t_int": [], "theta": [], "ph": [], "ec": [],
        "agua": [], "ventilador": [], "calefactor": [], "luz": [],
        "crecimiento": [],
    } if guardar_serie else None

    for k in range(n):
        t_med = t_int + ruido_t[k]
        theta_med = theta + ruido_theta[k]
        ph_med = ph + ruido_ph[k]
        if limpiador is not None:
            theta_med, ph_med = limpiador(theta_med, ph_med)

        dia = k // MINUTOS_DIA
        accion = control.decidir(k, dia, t_med, theta_med, ph_med)
        agua = float(np.clip(accion["agua"], 0.0, 1.0))
        fan = float(np.clip(accion["ventilador"], 0.0, 1.0))
        cal = float(np.clip(accion["calefactor"], 0.0, 1.0))
        luz = 1.0 if accion.get("luz", 0.0) else 0.0
        ec_obj = float(accion.get("ec_objetivo", p.ec_inicial))

        # --- temperatura interior ---
        ganancia = p.ganancia_radiacion * (radiacion[k] / 1000.0)
        t_eq = (t_ext[k] + ganancia * (1.0 - p.atenuacion_ventilador * fan)
                + p.potencia_calefactor * cal - p.enfriamiento_ventilador * fan)
        t_int += (t_eq - t_int) * (1.0 - np.exp(-1.0 / p.tau_termico_min))

        # --- humedad del sustrato ---
        et = p.et_base * (1.0 + p.k_et_temperatura * (t_int - 22.0)) \
            * (1.0 + p.k_et_radiacion * (radiacion[k] / 1000.0 + p.k_et_luz * luz))
        et = max(et, 0.0)
        d_theta = -et + p.flujo_max * agua
        if theta > p.capacidad_campo:
            d_theta -= p.drenaje * (theta - p.capacidad_campo)
        theta = float(np.clip(theta + d_theta, 0.0, 100.0))

        # --- pH y conductividad eléctrica ---
        ph += (p.ph_objetivo - ph) / p.tau_ph_min
        ph += 0.00002 * (ec - 1.8) * 60.0
        ec += (ec_obj - ec) / p.tau_ec_min
        ec += rng.normal(0.0, p.sigma_ec)

        # --- crecimiento ---
        f = (factor_optimo(t_int, p.t_opt, p.t_lim)
             * factor_optimo(theta, p.theta_opt, p.theta_lim)
             * factor_optimo(ph, p.ph_opt, p.ph_lim)
             * factor_optimo(ec, p.ec_opt, p.ec_lim))
        luz_efectiva = min(1.0, 0.72 + 0.28 * (radiacion[k] + 200.0 * luz) / 600.0)
        crecimiento += f * luz_efectiva * p.crecimiento_max_diario / MINUTOS_DIA

        # --- consumo y costos ---
        agua_l += p.flujo_max * agua * p.litros_por_punto
        energia_kwh += (p.p_fan_kw * fan + p.p_calefactor_kw * cal + p.p_luz_kw * luz) / 60.0
        nutrientes_bs += ec_obj * p.costo_nutrientes_bs_ec_dia / MINUTOS_DIA

        if not (p.t_opt[0] <= t_int <= p.t_opt[1]
                and p.theta_opt[0] <= theta <= p.theta_opt[1]):
            minutos_fuera += 1
        if not (p.theta_opt[0] <= theta <= p.theta_opt[1]):
            minutos_humedad_fuera += 1

        if serie is not None:
            serie["t_ext"].append(t_ext[k])
            serie["t_int"].append(t_int)
            serie["theta"].append(theta)
            serie["ph"].append(ph)
            serie["ec"].append(ec)
            serie["agua"].append(agua)
            serie["ventilador"].append(fan)
            serie["calefactor"].append(cal)
            serie["luz"].append(luz)
            serie["crecimiento"].append(crecimiento)

    rendimiento = 100.0 * crecimiento / (p.crecimiento_max_diario * dias)
    costo_agua = agua_l * p.costo_agua_bs_l
    costo_energia = energia_kwh * p.costo_energia_bs_kwh
    resultado = {
        "agua_l": agua_l,
        "energia_kwh": energia_kwh,
        "costo_agua_bs": costo_agua,
        "costo_energia_bs": costo_energia,
        "costo_nutrientes_bs": nutrientes_bs,
        "costo_total_bs": costo_agua + costo_energia + nutrientes_bs,
        "rendimiento": rendimiento,
        "tiempo_fuera_rango_pct": 100.0 * minutos_fuera / n,
        "tiempo_humedad_optima_pct": 100.0 * (n - minutos_humedad_fuera) / n,
    }
    if serie is not None:
        resultado["serie"] = {clave: np.asarray(valor) for clave, valor in serie.items()}
    return resultado


def etiqueta_estado(theta: float, edad_dias: float) -> int:
    """Etiqueta de referencia del estado del cultivo (0, 1 o 2)."""
    if theta < 55.0:
        return 0  # estrés hídrico
    if edad_dias >= 45.0:
        return 1  # floración
    return 2      # crecimiento normal


NOMBRES_ESTADO = ("estrés hídrico", "floración", "crecimiento normal")
