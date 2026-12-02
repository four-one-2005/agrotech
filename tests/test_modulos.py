"""Pruebas unitarias y de integración de los módulos de AgroTech."""
from pathlib import Path

import numpy as np
import pytest

from difusa import ControladorDifuso
from genetico import ETAPAS, optimizar_plan
from hopfield import (NIVELES, RANGO_PH, RANGO_THETA, codificar,
                      decodificar, entrenar_limpiador,
                      evaluar_recuperacion)
from rna import HISTORIA, HORIZONTE, construir_dataset
from simulador import (MINUTOS_DIA, Clima, ControlOnOff, Parametros,
                       eto_horaria, factor_optimo, presion_saturacion,
                       simular)
from som import ClasificadorSOM

RAIZ = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# Simulador
# --------------------------------------------------------------------------
def test_factor_optimo():
    assert factor_optimo(24.0, (19.0, 29.0), (12.0, 38.0)) == 1.0
    assert factor_optimo(15.5, (19.0, 29.0), (12.0, 38.0)) == pytest.approx(0.5)
    assert factor_optimo(10.0, (19.0, 29.0), (12.0, 38.0)) == 0.0


def _clima_sintetico(dias: int) -> Clima:
    horas = np.arange(dias * 24)
    temp = 22.0 + 7.0 * np.sin(2 * np.pi * (horas % 24) / 24.0 - np.pi / 2)
    rad = 800.0 * np.clip(np.sin(2 * np.pi * (horas % 24) / 24.0), 0.0, None)
    hr = 65.0 + 20.0 * np.cos(2 * np.pi * (horas % 24) / 24.0)
    viento = 8.0 + 3.0 * np.sin(2 * np.pi * (horas % 24) / 24.0)
    return Clima(temp, rad, hr, viento)


def test_presion_de_vapor_y_etoaumentan_con_la_temperatura():
    assert presion_saturacion(30.0) > presion_saturacion(20.0)
    seco = eto_horaria(32.0, 35.0, 800.0, 2.0)
    humedo = eto_horaria(32.0, 95.0, 800.0, 2.0)
    assert seco > humedo >= 0.0


def test_simulacion_entrega_metricas_validas():
    p = Parametros(theta_inicial=50.0)
    resultado = simular(ControlOnOff(p), _clima_sintetico(2), dias=2, p=p,
                        semilla=3, guardar_serie=True)
    assert resultado["agua_l"] > 0
    assert resultado["energia_kwh"] > 0
    assert 0.0 <= resultado["rendimiento"] <= 100.0
    assert 0.0 <= resultado["tiempo_fuera_rango_pct"] <= 100.0
    assert 0.0 <= resultado["tiempo_humedad_optima_pct"] <= 100.0
    assert resultado["kg_m2"] > 0.0
    assert len(resultado["serie"]["theta"]) == 2 * MINUTOS_DIA


def test_balance_de_agua_cierra_con_la_evapotranspiracion():
    """Agua aplicada = ET + drenaje + cambio de almacenamiento del sustrato."""
    p = Parametros(theta_inicial=70.0, capacidad_campo=95.0)
    resultado = simular(ControlOnOff(p), _clima_sintetico(2), dias=2, p=p,
                        semilla=3, guardar_serie=True)
    theta_final = float(resultado["serie"]["theta"][-1])
    almacen = ((theta_final - p.theta_inicial) / 100.0
               * p.capacidad_sustrato_l_m2 * p.area_suelo_m2)
    agua_et = resultado["et_total_mm"] * p.area_suelo_m2
    balance = resultado["agua_l"] - resultado["agua_drenada_l"] - agua_et - almacen
    assert abs(balance) <= 0.01 * max(resultado["agua_l"], 1.0)


class _ControlFijo:
    """Riego y ventilación constantes: aísla el error de integración."""

    def __init__(self, agua: float = 0.5, fan: float = 0.3):
        self.agua = agua
        self.fan = fan
        self.dt_min = 1.0

    def decidir(self, minuto, dia, t_med, theta_med, ph_med):
        return {"agua": self.agua, "ventilador": self.fan, "calefactor": 0.0,
                "luz": 0.0, "ec_objetivo": 1.8, "kc": 0.9}


def test_paso_de_un_segundo_reproduce_el_de_un_minuto():
    p = Parametros(theta_inicial=65.0)
    p.sigma_theta = p.sigma_ph = p.sigma_t = p.sigma_ec = 0.0
    lento = simular(_ControlFijo(), _clima_sintetico(1), dias=1, p=p,
                    semilla=3, paso_s=60.0)
    fino = simular(_ControlFijo(), _clima_sintetico(1), dias=1, p=p,
                   semilla=3, paso_s=1.0)
    for clave in ("agua_l", "energia_kwh", "rendimiento"):
        assert abs(fino[clave] - lento[clave]) <= 0.01 * abs(lento[clave])


def test_control_onoff_riega_cuando_el_sustrato_esta_seco():
    p = Parametros(theta_inicial=50.0)
    resultado = simular(ControlOnOff(p), _clima_sintetico(1), dias=1, p=p,
                        semilla=3)
    assert resultado["agua_l"] > 0


def test_control_agrotech_respeta_horas_de_luz():
    from main import ControlAgroTech

    difuso = ControladorDifuso(resolucion=11)
    minutos = 1 * MINUTOS_DIA
    control = ControlAgroTech(
        difuso,
        pron_t=np.full(minutos, 25.0),
        pron_r=np.zeros(minutos),
        radiacion=np.zeros(minutos),
        plan_ec=np.array([1.8]),
        plan_luz=np.array([2.0]),
        etapa_hora=np.ones(24, dtype=int),
    )
    resultado = simular(control, _clima_sintetico(1), dias=1,
                        p=Parametros(theta_inicial=50.0), semilla=3,
                        guardar_serie=True)
    horas_luz = resultado["serie"]["luz"].sum() / 60.0
    assert 1.0 <= horas_luz <= 2.0 + 1e-6


def test_control_agrotech_usa_el_kc_del_cluster():
    from main import ControlAgroTech

    difuso = ControladorDifuso(resolucion=11)
    minutos = 24
    control = ControlAgroTech(
        difuso,
        pron_t=np.full(minutos, 25.0),
        pron_r=np.zeros(minutos),
        radiacion=np.zeros(minutos),
        plan_ec=np.array([1.8]),
        plan_luz=np.array([2.0]),
        etapa_hora=np.array([1] * 24),
    )
    accion = control.decidir(0, 0, 25.0, 70.0, 6.0)
    assert accion["kc"] == pytest.approx(ETAPAS[1]["kc"])


# --------------------------------------------------------------------------
# RNA
# --------------------------------------------------------------------------
def test_dataset_de_la_rna_tiene_las_formas_esperadas():
    rng = np.random.default_rng(1)
    temp = 20.0 + rng.normal(0.0, 1.0, 200)
    rad = np.abs(rng.normal(300.0, 50.0, 200))
    X, y, horas = construir_dataset(temp, rad)
    assert X.shape == (200 - HISTORIA - HORIZONTE, HISTORIA * 4)
    assert y.shape == (200 - HISTORIA - HORIZONTE, 2 * HORIZONTE)
    assert len(horas) == len(X)


# --------------------------------------------------------------------------
# SOM
# --------------------------------------------------------------------------
def test_som_clasifica_tres_grupos_separados():
    rng = np.random.default_rng(5)
    centros = np.array([[45.0, 6.0, 1.6, 20.0, 24.0],
                        [70.0, 6.0, 1.9, 60.0, 26.0],
                        [72.0, 6.0, 2.0, 25.0, 26.0]])
    X = np.vstack([c + rng.normal(0.0, 0.8, (40, 5)) for c in centros])
    y = np.repeat([0, 1, 2], 40)
    som = ClasificadorSOM(malla=6, iteraciones=2000, semilla=42)
    som.entrenar(X)
    som.ajustar_etiquetas(X, y)
    prediccion = som.predecir(X)
    assert np.mean(prediccion == y) >= 0.95
    assert np.isfinite(som.error_cuantizacion)


# --------------------------------------------------------------------------
# Hopfield
# --------------------------------------------------------------------------
def test_codificacion_ida_y_vuelta():
    theta, ph = 62.0, 6.2
    theta_r, ph_r = decodificar(codificar(theta, ph))
    paso_theta = (RANGO_THETA[1] - RANGO_THETA[0]) / (NIVELES - 1)
    paso_ph = (RANGO_PH[1] - RANGO_PH[0]) / (NIVELES - 1)
    assert abs(theta_r - theta) <= paso_theta / 2 + 1e-9
    assert abs(ph_r - ph) <= paso_ph / 2 + 1e-9


def test_hopfield_recupera_perfiles_con_ruido():
    red = entrenar_limpiador()
    recuperacion = evaluar_recuperacion(red, proporcion_ruido=0.15,
                                        ensayos=200, semilla=7)
    assert recuperacion >= 90.0


# --------------------------------------------------------------------------
# Lógica difusa
# --------------------------------------------------------------------------
def test_controlador_difuso_riega_mas_cuando_el_sustrato_esta_seco():
    difuso = ControladorDifuso(resolucion=21)
    agua_seca, _ = difuso.calcular(45.0, 25.0)
    agua_humeda, _ = difuso.calcular(85.0, 25.0)
    assert agua_seca > agua_humeda


def test_controlador_difuso_ventila_mas_cuando_hace_calor():
    difuso = ControladorDifuso(resolucion=21)
    _, fan_frio = difuso.calcular(70.0, 18.0)
    _, fan_caliente = difuso.calcular(70.0, 35.0)
    assert fan_caliente > fan_frio


# --------------------------------------------------------------------------
# Algoritmo genético
# --------------------------------------------------------------------------
def test_algoritmo_genetico_no_empeora_el_costo_de_referencia():
    rad = np.tile([0.85, 0.15], 15)
    plan = optimizar_plan(rad, etapa=1, semilla=42,
                          tam_poblacion=60, generaciones=60)
    assert np.all((plan["ec"] >= 1.0) & (plan["ec"] <= 3.0))
    assert np.all((plan["luz"] >= 0.0) & (plan["luz"] <= 6.0))
    assert plan["costo_ga"] < plan["costo_referencia"]
    assert plan["rendimiento_estimado_ga"] >= plan["rendimiento_estimado_referencia"] - 1.5


def test_algoritmo_genetico_cambia_el_plan_segun_el_cluster():
    rad = np.tile([0.8, 0.2], 15)
    estres = optimizar_plan(rad, etapa=0, semilla=7,
                            tam_poblacion=50, generaciones=40)
    floracion = optimizar_plan(rad, etapa=1, semilla=7,
                               tam_poblacion=50, generaciones=40)
    assert estres["ec_objetivo"] < floracion["ec_objetivo"]
    assert np.mean(estres["ec"]) < np.mean(floracion["ec"])


# --------------------------------------------------------------------------
# Integración con los datos reales
# --------------------------------------------------------------------------
@pytest.mark.skipif(
    not (RAIZ / "data" / "clima_santacruz.csv").exists(),
    reason="Falta el archivo de clima real de Santa Cruz",
)
def test_dataset_del_som_se_genera_balanceado():
    from main import cargar_clima, generar_dataset_estado

    X, y, bloques = generar_dataset_estado(cargar_clima())
    assert X.shape == (2880, 5)
    assert len(bloques) == 3
    conteos = np.bincount(y, minlength=3)
    assert np.all(conteos == 960)
