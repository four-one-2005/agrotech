"""Simulador del invernadero hidropónico AgroTech.

Modelo dinámico de las variables que controla el sistema: temperatura
interior, humedad del sustrato, pH, conductividad eléctrica (EC) y biomasa
del cultivo. El simulador avanza en pasos de un minuto y recibe el clima
exterior ya interpolado a esa resolución.

La física sigue criterios de ingeniería de invernaderos:

* balance de energía con pérdidas por cubierta (coeficiente global ``U``) y
  por renovación de aire (ACH), ganancia solar y calor latente de la
  evapotranspiración;
* evapotranspiración de referencia por Penman-Monteith horaria (FAO-56) con
  déficit de presión de vapor, viento y radiación, corregida por ``Kc``;
* balance de agua en el sustrato en litros por metro cuadrado;
* crecimiento por radiación fotosintéticamente activa absorbida y eficiencia
  de uso de la radiación (RUE).

Los coeficientes son valores de referencia documentados en la tabla de
supuestos del informe; no provienen de mediciones del invernadero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

MINUTOS_DIA = 1440

# Constantes físicas
CP_AIRE = 1005.0          # J/(kg K)
RHO_AIRE = 1.2            # kg/m3
LAMBDA_VAP = 2.45e6       # J/kg
SIGMA = 2.04e-10          # MJ/(m2 h K4)
GAMMA = 0.0645            # kPa/°C a 421 m de altitud
PRESION_KPA = 96.9        # kPa a 421 m


@dataclass
class Parametros:
    """Coeficientes del invernadero de referencia (120 m², 6 x 20 m)."""

    # --- geometría y cubierta ---
    area_suelo_m2: float = 120.0
    volumen_m3: float = 432.0
    area_cubierta_m2: float = 288.0
    transmitancia_cubierta: float = 0.65
    factor_sombra: float = 0.40          # malla de sombreo
    u_global_w_m2k: float = 5.5          # pérdidas por la cubierta
    ach_infiltracion: float = 0.75       # renovaciones/h con extractores apagados
    caudal_extractores_m3h: float = 14000.0
    capacidad_termica_j_k: float = 2.0e6  # aire + suelo + estructura
    t_inicial: float = 24.0

    # --- actuadores ---
    potencia_calefactor_w: float = 4000.0
    potencia_lampara_w: float = 900.0
    potencia_ventilador_w: float = 1000.0

    # --- sustrato y riego ---
    theta_inicial: float = 70.0
    capacidad_sustrato_l_m2: float = 7.2   # 12 L/m2 con 60 % de retención
    flujo_riego_l_min: float = 8.0         # bomba de 8 L/min
    capacidad_campo: float = 82.0          # %
    k_drenaje: float = 0.10                # 1/min por encima de capacidad de campo
    kc_cultivo: float = 0.85               # coeficiente de cultivo (tomate, media estación)

    # --- pH / EC ---
    ph_inicial: float = 6.0
    ph_objetivo: float = 6.0
    tau_ph_min: float = 600.0
    ec_inicial: float = 1.8
    tau_ec_min: float = 240.0

    # --- cultivo ---
    edad_inicial_dias: float = 30.0
    rue_g_mj: float = 1.5                  # g de materia seca por MJ de PAR
    fraccion_par: float = 0.45
    fraccion_seca: float = 0.06            # materia seca / peso fresco

    # --- rangos óptimos y límites ---
    t_opt: tuple[float, float] = (19.0, 29.0)
    t_lim: tuple[float, float] = (12.0, 38.0)
    theta_opt: tuple[float, float] = (58.0, 80.0)
    theta_lim: tuple[float, float] = (25.0, 95.0)
    ph_opt: tuple[float, float] = (5.5, 6.5)
    ph_lim: tuple[float, float] = (4.5, 8.0)
    ec_opt: tuple[float, float] = (1.55, 2.25)
    ec_lim: tuple[float, float] = (0.80, 3.20)

    # --- costos (tarifa CRE y agua de red) ---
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


def presion_saturacion(t: float) -> float:
    """Presión de vapor de saturación (kPa), ecuación de Tetens."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def eto_horaria(t: float, rh: float, radiacion_wm2: float,
                viento_ms: float) -> float:
    """Evapotranspiración de referencia horaria (mm/h), FAO-56.

    Aplica la forma horaria de Penman-Monteith con la radiación neta
    estimada a partir de la radiación de onda corta y el balance de onda
    larga, el déficit de presión de vapor y el viento a 2 m.
    """
    t = float(t)
    rh = float(np.clip(rh, 5.0, 100.0))
    viento_ms = float(max(viento_ms, 0.0))

    es = presion_saturacion(t)
    ea = es * rh / 100.0
    delta = 4098.0 * es / (t + 273.16) ** 2

    rs_mj = radiacion_wm2 * 0.0036
    rns = 0.77 * rs_mj                        # albedo del cultivo 0,23
    rnl = SIGMA * (t + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(max(ea, 0.0)))
    rn = max(rns - rnl, 0.0)

    numerador = 0.408 * delta * rn + GAMMA * (37.0 / (t + 273.0)) * viento_ms * (es - ea)
    denominador = delta + GAMMA * (1.0 + 0.34 * viento_ms)
    if denominador <= 0.0:
        return 0.0
    return float(max(numerador / denominador, 0.0))


class Clima:
    """Clima exterior horario interpolado a resolución de un minuto."""

    def __init__(self, temperatura_h: np.ndarray, radiacion_h: np.ndarray,
                 humedad_h: np.ndarray | None = None,
                 viento_h: np.ndarray | None = None):
        self.temperatura_h = np.asarray(temperatura_h, dtype=float)
        self.radiacion_h = np.clip(np.asarray(radiacion_h, dtype=float), 0.0, None)
        if humedad_h is None:
            humedad_h = np.full_like(self.temperatura_h, 75.0)
        if viento_h is None:
            viento_h = np.full_like(self.temperatura_h, 8.0)
        self.humedad_h = np.clip(np.asarray(humedad_h, dtype=float), 5.0, 100.0)
        self.viento_h = np.clip(np.asarray(viento_h, dtype=float), 0.0, None)

    def por_paso(self, pasos: int, paso_min: float = 1.0) -> dict[str, np.ndarray]:
        """Clima interpolado en ``pasos`` instantes separados ``paso_min``."""
        horas = np.arange(self.temperatura_h.size, dtype=float)
        m = np.arange(pasos, dtype=float) * paso_min / 60.0
        return {
            "t": np.interp(m, horas, self.temperatura_h),
            "rad": np.interp(m, horas, self.radiacion_h),
            "hr": np.interp(m, horas, self.humedad_h),
            "viento": np.interp(m, horas, self.viento_h),
        }

    def por_minuto(self, minutos: int) -> dict[str, np.ndarray]:
        return self.por_paso(minutos, 1.0)


class ControlOnOff:
    """Control convencional de encendido y apagado con histeresis y muestreo lento."""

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
    """Control convencional: riego y luz por horario fijo (encendido/apagado)."""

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


def _humedad_interior(rh_ext: float, fan: float) -> float:
    """Humedad relativa interior aproximada.

    El cultivo transpira y el invernadero cerrado retiene vapor; la
    ventilación la acerca a la del exterior. Es una aproximación declarada
    en los supuestos, no un balance de vapor resuelto.
    """
    return float(np.clip(rh_ext + 15.0 - 10.0 * fan, 45.0, 96.0))


def simular(control: Callable, clima: Clima, dias: int = 30,
            p: Parametros | None = None, semilla: int = 0,
            limpiador: Callable | None = None,
            guardar_serie: bool = False, paso_s: float = 60.0) -> dict:
    """Ejecuta la simulación de ``dias`` días y devuelve los indicadores.

    ``paso_s`` es el paso de integración en segundos. La corrida documentada
    usa 60 s; el estudio de convergencia usa 10 s y 1 s.
    """
    p = p or Parametros()
    rng = np.random.default_rng(semilla)
    dt = paso_s / 60.0                 # minutos por paso
    n = int(round(dias * MINUTOS_DIA / dt))
    exteriores = clima.por_paso(n, dt)
    t_ext = exteriores["t"]
    radiacion = exteriores["rad"]
    hr_ext = exteriores["hr"]
    viento_ext = exteriores["viento"]

    ruido_theta = rng.normal(0.0, p.sigma_theta, n)
    ruido_ph = rng.normal(0.0, p.sigma_ph, n)
    ruido_t = rng.normal(0.0, p.sigma_t, n)
    # El contador de luz artificial de los controladores avanza con el paso.
    if hasattr(control, "dt_min"):
        control.dt_min = dt

    t_int = p.t_inicial
    theta = p.theta_inicial
    ph = p.ph_inicial
    ec = p.ec_inicial

    biomasa = 0.0
    biomasa_potencial = 0.0
    et_total_mm = 0.0
    vpd_suma = 0.0
    agua_l = 0.0
    agua_drenada_l = 0.0
    energia_kwh = 0.0
    nutrientes_bs = 0.0
    minutos_fuera = 0
    minutos_humedad_fuera = 0
    minutos_temp_fuera = 0

    area = p.area_suelo_m2
    litros_por_punto = p.capacidad_sustrato_l_m2

    serie = {
        "t_ext": [], "t_int": [], "theta": [], "ph": [], "ec": [],
        "agua": [], "ventilador": [], "calefactor": [], "luz": [],
        "biomasa": [], "biomasa_potencial": [], "et": [], "vpd": [], "viento": [],
    } if guardar_serie else None

    for k in range(n):
        t_med = t_int + ruido_t[k]
        theta_med = theta + ruido_theta[k]
        ph_med = ph + ruido_ph[k]
        if limpiador is not None:
            theta_med, ph_med = limpiador(theta_med, ph_med)

        dia = int(k * dt) // MINUTOS_DIA
        minuto = int(round(k * dt))
        accion = control.decidir(minuto, dia, t_med, theta_med, ph_med)
        agua = float(np.clip(accion["agua"], 0.0, 1.0))
        fan = float(np.clip(accion["ventilador"], 0.0, 1.0))
        cal = float(np.clip(accion["calefactor"], 0.0, 1.0))
        luz = 1.0 if accion.get("luz", 0.0) else 0.0
        ec_obj = float(accion.get("ec_objetivo", p.ec_inicial))
        kc = float(accion.get("kc", p.kc_cultivo))

        # --- condiciones interiores ---
        hr_int = _humedad_interior(hr_ext[k], fan)
        viento_int = 0.10 + 0.40 * fan
        radiacion_int = p.transmitancia_cubierta * (1.0 - p.factor_sombra) * radiacion[k]

        # --- evapotranspiración (FAO-56) ---
        eto = eto_horaria(t_int, hr_int, radiacion_int, viento_int)
        etc = min(eto * kc, 1.5)
        vpd = max(presion_saturacion(t_int) * (1.0 - hr_int / 100.0), 0.0)
        et_total_mm += etc * dt / 60.0
        vpd_suma += vpd * dt

        # --- balance de energía ---
        ach = p.ach_infiltracion + (p.caudal_extractores_m3h / p.volumen_m3) * fan
        conductancia = (p.u_global_w_m2k * p.area_cubierta_m2
                        + RHO_AIRE * CP_AIRE * ach * p.volumen_m3 / 3600.0)
        calor_latente = 680.6 * etc * area          # W (1 mm/h sobre 1 m2 = 680,6 W)
        calor_solar = radiacion_int * area
        calor_sensible = max(calor_solar - calor_latente, 0.0)
        calor_calefactor = p.potencia_calefactor_w * cal
        perdida = conductancia * (t_int - t_ext[k])
        t_int += ((calor_sensible + calor_calefactor - perdida) * 60.0 * dt
                  / p.capacidad_termica_j_k)
        t_int = float(np.clip(t_int, -5.0, 60.0))

        # --- balance de agua en el sustrato ---
        d_riego = (p.flujo_riego_l_min * agua * dt / area) / litros_por_punto * 100.0
        d_et = -(etc * dt / 60.0) / litros_por_punto * 100.0
        d_drenaje = 0.0
        if theta > p.capacidad_campo:
            d_drenaje = -p.k_drenaje * (theta - p.capacidad_campo) * dt
        theta = float(np.clip(theta + d_riego + d_et + d_drenaje, 0.0, 100.0))

        # --- pH y conductividad eléctrica ---
        ph += (p.ph_objetivo - ph) * dt / p.tau_ph_min
        ph += 0.00002 * (ec - 1.8) * 60.0 * dt
        ec += (ec_obj - ec) * dt / p.tau_ec_min
        ec += rng.normal(0.0, p.sigma_ec)

        # --- crecimiento por radiación absorbida ---
        par_mj = p.fraccion_par * radiacion_int * 0.0036
        estres = (factor_optimo(t_int, p.t_opt, p.t_lim)
                  * factor_optimo(theta, p.theta_opt, p.theta_lim)
                  * factor_optimo(ph, p.ph_opt, p.ph_lim)
                  * factor_optimo(ec, p.ec_opt, p.ec_lim))
        biomasa += p.rue_g_mj * par_mj * estres * dt / 60.0
        biomasa_potencial += p.rue_g_mj * par_mj * dt / 60.0

        # --- consumo y costos ---
        agua_l += p.flujo_riego_l_min * agua * dt
        agua_drenada_l += (-d_drenaje) / 100.0 * litros_por_punto * area
        energia_kwh += (p.potencia_ventilador_w * fan
                        + p.potencia_calefactor_w * cal
                        + p.potencia_lampara_w * luz) / 1000.0 * dt / 60.0
        nutrientes_bs += ec_obj * p.costo_nutrientes_bs_ec_dia * dt / MINUTOS_DIA

        if not (p.t_opt[0] <= t_int <= p.t_opt[1]
                and p.theta_opt[0] <= theta <= p.theta_opt[1]):
            minutos_fuera += 1
        if not (p.theta_opt[0] <= theta <= p.theta_opt[1]):
            minutos_humedad_fuera += 1
        if not (p.t_opt[0] <= t_int <= p.t_opt[1]):
            minutos_temp_fuera += 1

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
            serie["biomasa"].append(biomasa)
            serie["biomasa_potencial"].append(biomasa_potencial)
            serie["et"].append(etc)
            serie["vpd"].append(vpd)
            serie["viento"].append(viento_ext[k])

    rendimiento = (100.0 * biomasa / biomasa_potencial
                   if biomasa_potencial > 0.0 else 0.0)
    kg_m2 = biomasa / p.fraccion_seca / 1000.0
    costo_agua = agua_l * p.costo_agua_bs_l
    costo_energia = energia_kwh * p.costo_energia_bs_kwh
    resultado = {
        "agua_l": agua_l,
        "agua_drenada_l": agua_drenada_l,
        "agua_neta_l": agua_l - agua_drenada_l,
        "agua_mm": agua_l / area,
        "et_total_mm": et_total_mm,
        "vpd_medio_kpa": vpd_suma / (n * dt),
        "energia_kwh": energia_kwh,
        "costo_agua_bs": costo_agua,
        "costo_energia_bs": costo_energia,
        "costo_nutrientes_bs": nutrientes_bs,
        "costo_total_bs": costo_agua + costo_energia + nutrientes_bs,
        "rendimiento": rendimiento,
        "biomasa_g_m2": biomasa,
        "kg_m2": kg_m2,
        "tiempo_fuera_rango_pct": 100.0 * minutos_fuera / n,
        "tiempo_fuera_temperatura_pct": 100.0 * minutos_temp_fuera / n,
        "tiempo_fuera_humedad_pct": 100.0 * minutos_humedad_fuera / n,
        "tiempo_humedad_optima_pct": 100.0 * (n - minutos_humedad_fuera) / n,
        "paso_s": paso_s,
        "pasos": n,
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
