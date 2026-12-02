"""Algoritmo genético para planificar nutrientes y luz artificial del mes.

Cada individuo codifica 60 genes reales: la conductividad eléctrica (EC)
objetivo y las horas de luz artificial de cada uno de los 30 días. La
aptitud suma el costo de nutrientes y energía y penaliza las soluciones
cuyo rendimiento estimado cae por debajo del plan fijo de referencia.
"""
from __future__ import annotations

import random

import numpy as np
from deap import algorithms, base, creator, tools

DIAS = 30
COSTO_NUTRIENTE = 0.30      # Bs por mS/cm por día
COSTO_LUZ = 0.64            # Bs por hora de luz artificial (0.8 kW x 0.8 Bs/kWh)
COSTO_AGUA_DIA = 0.0035 * 3.0
PENALIZACION_DEFICIT = 25.0   # Bs por punto de rendimiento perdido

if not hasattr(creator, "FitnessMinAgro"):
    creator.create("FitnessMinAgro", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "IndividuoAgro"):
    creator.create("IndividuoAgro", list, fitness=creator.FitnessMinAgro)


def _objetivo_ec(etapa: int) -> float:
    return {0: 1.55, 1: 1.95, 2: 1.78}.get(int(etapa), 1.80)


def _evaluar_plan(ec: np.ndarray, luz: np.ndarray,
                  rad_norm: np.ndarray, etapa: int) -> tuple[float, float]:
    """Devuelve (costo_total, rendimiento_estimado) del plan."""
    # La EC no afecta el rendimiento dentro del rango óptimo del cultivo;
    # fuera de él la penalización crece de forma cuadrática.
    ec_opt_lo, ec_opt_hi = 1.55, 2.25
    exceso = np.maximum(ec - ec_opt_hi, 0.0) + np.maximum(ec_opt_lo - ec, 0.0)
    f_ec = np.clip(1.0 - (exceso / 0.80) ** 2, 0.0, 1.0)

    necesidad_luz = np.clip(4.6 - 4.2 * rad_norm, 0.4, 4.6)
    if int(etapa) == 1:      # la floración demanda algo más de luz
        necesidad_luz = np.clip(necesidad_luz + 0.4, 0.4, 4.6)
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
    _, rendimiento_referencia = _evaluar_plan(
        np.full(DIAS, 1.8), np.full(DIAS, 3.0), rad_norm, etapa)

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
    salón = tools.HallOfFame(2)
    salón.update(poblacion)

    historial: list[float] = []
    for _ in range(generaciones):
        descendencia = [caja.clone(ind) for ind in caja.seleccionar(poblacion, len(poblacion))]
        descendencia = algorithms.varAnd(descendencia, caja, cxpb=0.8, mutpb=0.2)
        for individuo in descendencia:
            individuo.fitness.values = caja.evaluar(individuo)
        # Elitismo: los dos mejores pasan intactos a la siguiente generación
        elite = [caja.clone(ind) for ind in tools.selBest(poblacion, 2)]
        poblacion = elite + caja.seleccionar(poblacion + descendencia, tam_poblacion - 2)
        salón.update(poblacion)
        historial.append(float(salón[0].fitness.values[0]))

    mejor = salón[0]
    ec = np.clip(np.array(mejor[0::2]), 1.0, 3.0)
    luz = np.clip(np.array(mejor[1::2]), 0.0, 6.0)
    costo_ga, rend_ga = _evaluar_plan(ec, luz, rad_norm, etapa)
    costo_ref, rend_ref = _evaluar_plan(
        np.full(DIAS, 1.8), np.full(DIAS, 3.0), rad_norm, etapa)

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
        "rad_norm": rad_norm,
    }
