"""Algoritmo genético para planificar nutrientes y luz artificial del mes.

Cada individuo codifica 60 genes reales: la conductividad eléctrica (EC)
objetivo y las horas de luz artificial de cada uno de los 30 días. La
aptitud suma el costo de nutrientes y de energía y penaliza las soluciones
cuyo rendimiento estimado cae por debajo del plan fijo de referencia.

El plan depende del clúster que detecta el SOM: cada etapa del cultivo tiene
una EC objetivo, una demanda de luz y un coeficiente de cultivo (``Kc``)
propios, de modo que la optimización no es la misma para estrés hídrico,
floración o crecimiento normal.
"""
from __future__ import annotations

import random

import numpy as np
from deap import algorithms, base, creator, tools

DIAS = 30
COSTO_NUTRIENTE = 0.30      # Bs por mS/cm por día
COSTO_LUZ = 0.72            # Bs por hora de luz artificial (0.9 kW x 0.8 Bs/kWh)
COSTO_AGUA_DIA = 0.0035 * 3.0
PENALIZACION_DEFICIT = 25.0   # Bs por punto de rendimiento perdido
TOLERANCIA_EC = 0.60          # mS/cm de desviación que anula el factor de EC

# Parámetros agronómicos por clúster del SOM.
#   ec       conductividad eléctrica objetivo (mS/cm)
#   luz      horas extra de luz que pide la etapa
#   kc       coeficiente de cultivo para la evapotranspiración
ETAPAS = {
    0: {"nombre": "estrés hídrico", "ec": 1.55, "luz_extra": 0.0, "kc": 0.75},
    1: {"nombre": "floración", "ec": 1.95, "luz_extra": 0.4, "kc": 1.05},
    2: {"nombre": "crecimiento normal", "ec": 1.78, "luz_extra": 0.0, "kc": 0.85},
}

if not hasattr(creator, "FitnessMinAgro"):
    creator.create("FitnessMinAgro", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "IndividuoAgro"):
    creator.create("IndividuoAgro", list, fitness=creator.FitnessMinAgro)


def _objetivo_ec(etapa: int) -> float:
    """EC objetivo del clúster detectado por el SOM."""
    return float(ETAPAS.get(int(etapa), ETAPAS[2])["ec"])


def kc_etapa(etapa: int) -> float:
    """Coeficiente de cultivo del clúster detectado por el SOM."""
    return float(ETAPAS.get(int(etapa), ETAPAS[2])["kc"])


def _evaluar_plan(ec: np.ndarray, luz: np.ndarray,
                  rad_norm: np.ndarray, etapa: int) -> tuple[float, float]:
    """Devuelve (costo_total, rendimiento_estimado) del plan."""
    etapa = int(etapa)
    objetivo = _objetivo_ec(etapa)
    # La EC se aleja del objetivo del clúster de forma cuadrática.
    exceso = np.abs(ec - objetivo)
    f_ec = np.clip(1.0 - (exceso / TOLERANCIA_EC) ** 2, 0.0, 1.0)

    extra = float(ETAPAS.get(etapa, ETAPAS[2])["luz_extra"])
    necesidad_luz = np.clip(4.6 - 4.2 * rad_norm + extra, 0.4, 4.6)
    equivalente = 6.0 * rad_norm
    f_luz = np.clip((luz + equivalente) / (necesidad_luz + equivalente), 0.0, 1.0)

    rendimiento = 100.0 * float(np.mean(f_luz * f_ec))
    costo = float(np.sum(COSTO_NUTRIENTE * ec + COSTO_LUZ * luz + COSTO_AGUA_DIA))
    return costo, rendimiento


def optimizar_plan(rad_norm: np.ndarray, etapa: int, semilla: int = 42,
                   tam_poblacion: int = 100, generaciones: int = 150) -> dict:
    rad_norm = np.clip(np.asarray(rad_norm, dtype=float), 0.0, 1.0)
    if rad_norm.size < DIAS:
        rad_norm = np.resize(rad_norm, DIAS)
    rad_norm = rad_norm[:DIAS]

    # El plan fijo de referencia (EC 1.8 y 3 h de luz) define el rendimiento
    # mínimo que el algoritmo debe conservar.
    ec_ref = np.full(DIAS, 1.8)
    luz_ref = np.full(DIAS, 3.0)
    _, rendimiento_referencia = _evaluar_plan(ec_ref, luz_ref, rad_norm, etapa)

    def evaluar(individuo):
        ec = np.clip(np.array(individuo[0::2]), 1.0, 3.0)
        luz = np.clip(np.array(individuo[1::2]), 0.0, 6.0)
        individuo[0::2] = ec.tolist()
        individuo[1::2] = luz.tolist()
        costo, rendimiento = _evaluar_plan(ec, luz, rad_norm, etapa)
        deficit = max(0.0, rendimiento_referencia - rendimiento)
        return (costo + PENALIZACION_DEFICIT * deficit,)

    caja = base.Toolbox()
    random.seed(semilla)
    np.random.seed(semilla)
    rng_individuos = np.random.default_rng(semilla)

    def crear_individuo():
        genes = []
        for _ in range(DIAS):
            genes.extend([rng_individuos.uniform(1.0, 3.0),
                          rng_individuos.uniform(0.0, 6.0)])
        return creator.IndividuoAgro(genes)

    caja.register("individuo", crear_individuo)
    caja.register("poblacion", tools.initRepeat, list, caja.individuo)
    caja.register("evaluar", evaluar)
    caja.register("seleccionar", tools.selTournament, tournsize=3)
    caja.register("cruzar", tools.cxBlend, alpha=0.5)
    caja.register("mutar", tools.mutGaussian, mu=0.0, sigma=0.35, indpb=0.10)
    caja.register("mate", tools.cxBlend, alpha=0.5)
    caja.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.35, indpb=0.10)

    rng_individuos = np.random.default_rng(semilla)
    poblacion = caja.poblacion(n=tam_poblacion)
    for individuo in poblacion:
        individuo.fitness.values = caja.evaluar(individuo)
    salon = tools.HallOfFame(2)
    salon.update(poblacion)

    historial: list[float] = []
    for _ in range(generaciones):
        descendencia = [caja.clone(ind) for ind in caja.seleccionar(poblacion, len(poblacion))]
        descendencia = algorithms.varAnd(descendencia, caja, cxpb=0.8, mutpb=0.2)
        for individuo in descendencia:
            individuo.fitness.values = caja.evaluar(individuo)
        # Elitismo: los dos mejores pasan intactos a la siguiente generación
        elite = [caja.clone(ind) for ind in tools.selBest(poblacion, 2)]
        poblacion = elite + caja.seleccionar(poblacion + descendencia, tam_poblacion - 2)
        salon.update(poblacion)
        historial.append(float(salon[0].fitness.values[0]))

    mejor = salon[0]
    ec = np.clip(np.array(mejor[0::2]), 1.0, 3.0)
    luz = np.clip(np.array(mejor[1::2]), 0.0, 6.0)
    costo_ga, rend_ga = _evaluar_plan(ec, luz, rad_norm, etapa)
    costo_ref, rend_ref = _evaluar_plan(ec_ref, luz_ref, rad_norm, etapa)

    return {
        "ec": ec,
        "luz": luz,
        "historial": np.asarray(historial),
        "costo_ga": costo_ga,
        "rendimiento_estimado_ga": rend_ga,
        "costo_referencia": costo_ref,
        "rendimiento_estimado_referencia": rend_ref,
        "reduccion_costo_pct": 100.0 * (costo_ref - costo_ga) / costo_ref,
        "etapa": int(etapa),
        "etapa_nombre": ETAPAS.get(int(etapa), ETAPAS[2])["nombre"],
        "ec_objetivo": _objetivo_ec(etapa),
        "kc": kc_etapa(etapa),
        "rad_norm": rad_norm,
    }
