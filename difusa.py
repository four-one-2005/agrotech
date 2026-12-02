"""Módulo de lógica difusa (controlador Mamdani).

Entradas: humedad del sustrato (%) y temperatura interior (°C).
Salidas: apertura de la válvula de riego y velocidad del ventilador.

Las nueve reglas son las de la Tabla 3 del documento. La superficie de
control se calcula una sola vez y luego se interpola, lo que permite
ejecutar el controlador minuto a minuto en la simulación.
"""
from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from scipy.interpolate import RegularGridInterpolator
from skfuzzy import control as ctrl

# Universos de discurso
THETA = np.arange(20.0, 100.5, 0.5)
TEMP = np.arange(5.0, 45.5, 0.25)
AGUA = np.arange(0.0, 0.70, 0.005)
VENT = np.arange(0.0, 1.001, 0.005)


def _crear_sistema() -> ctrl.ControlSystem:
    humedad = ctrl.Antecedent(THETA, "humedad")
    temperatura = ctrl.Antecedent(TEMP, "temperatura")
    agua = ctrl.Consequent(AGUA, "agua")
    ventilador = ctrl.Consequent(VENT, "ventilador")

    # Funciones de membresía de entrada
    humedad["seca"] = fuzz.trapmf(humedad.universe, [20, 20, 45, 60])
    humedad["optima"] = fuzz.trimf(humedad.universe, [52, 66, 78])
    humedad["humeda"] = fuzz.trapmf(humedad.universe, [74, 83, 100, 100])

    temperatura["fria"] = fuzz.trapmf(temperatura.universe, [5, 5, 18, 22])
    temperatura["confortable"] = fuzz.trimf(temperatura.universe, [20, 24.5, 29])
    temperatura["caliente"] = fuzz.trapmf(temperatura.universe, [27, 31, 45, 45])

    # Funciones de membresía de salida
    agua["nulo"] = fuzz.trapmf(agua.universe, [0.0, 0.0, 0.002, 0.006])
    agua["bajo"] = fuzz.trimf(agua.universe, [0.004, 0.014, 0.026])
    agua["medio"] = fuzz.trimf(agua.universe, [0.010, 0.026, 0.050])
    agua["alto"] = fuzz.trapmf(agua.universe, [0.050, 0.100, 0.220, 0.220])

    ventilador["apagado"] = fuzz.trapmf(ventilador.universe, [0.0, 0.0, 0.010, 0.035])
    ventilador["bajo"] = fuzz.trimf(ventilador.universe, [0.005, 0.025, 0.080])
    ventilador["alto"] = fuzz.trapmf(ventilador.universe, [0.35, 0.65, 1.0, 1.0])

    # Tabla 3: nueve reglas
    reglas = [
        ctrl.Rule(humedad["seca"] & temperatura["fria"],
                  (agua["medio"], ventilador["apagado"])),
        ctrl.Rule(humedad["seca"] & temperatura["confortable"],
                  (agua["alto"], ventilador["bajo"])),
        ctrl.Rule(humedad["seca"] & temperatura["caliente"],
                  (agua["alto"], ventilador["alto"])),
        ctrl.Rule(humedad["optima"] & temperatura["fria"],
                  (agua["bajo"], ventilador["apagado"])),
        ctrl.Rule(humedad["optima"] & temperatura["confortable"],
                  (agua["bajo"], ventilador["bajo"])),
        ctrl.Rule(humedad["optima"] & temperatura["caliente"],
                  (agua["medio"], ventilador["alto"])),
        ctrl.Rule(humedad["humeda"] & temperatura["fria"],
                  (agua["nulo"], ventilador["apagado"])),
        ctrl.Rule(humedad["humeda"] & temperatura["confortable"],
                  (agua["nulo"], ventilador["bajo"])),
        ctrl.Rule(humedad["humeda"] & temperatura["caliente"],
                  (agua["nulo"], ventilador["alto"])),
    ]
    return ctrl.ControlSystem(reglas)


class ControladorDifuso:
    """Superficie de control Mamdani con defuzzificación por centroide."""

    def __init__(self, resolucion: int = 41):
        sistema = _crear_sistema()
        self.malla_humedad = np.linspace(20.0, 100.0, resolucion)
        self.malla_temperatura = np.linspace(5.0, 45.0, resolucion)
        agua, ventilador = self._superficie(sistema, resolucion)
        self._agua = RegularGridInterpolator(
            (self.malla_humedad, self.malla_temperatura), agua)
        self._ventilador = RegularGridInterpolator(
            (self.malla_humedad, self.malla_temperatura), ventilador)

    def _superficie(self, sistema, resolucion):
        simulacion = ctrl.ControlSystemSimulation(sistema)
        agua = np.zeros((resolucion, resolucion))
        ventilador = np.zeros((resolucion, resolucion))
        for i, h in enumerate(self.malla_humedad):
            for j, t in enumerate(self.malla_temperatura):
                simulacion.input["humedad"] = float(h)
                simulacion.input["temperatura"] = float(t)
                simulacion.compute()
                agua[i, j] = simulacion.output["agua"]
                ventilador[i, j] = simulacion.output["ventilador"]
        return agua, ventilador

    def calcular(self, humedad: float, temperatura: float) -> tuple[float, float]:
        """Devuelve (apertura de válvula, velocidad del ventilador) en [0, 1]."""
        punto = np.array([[float(np.clip(humedad, 20.0, 100.0)),
                           float(np.clip(temperatura, 5.0, 45.0))]])
        agua = float(self._agua(punto)[0])
        ventilador = float(self._ventilador(punto)[0])
        return agua, ventilador

    def superficie(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve las mallas y las dos superficies para graficar."""
        h, t = np.meshgrid(self.malla_humedad, self.malla_temperatura, indexing="ij")
        return h, t, self._agua((h, t)), self._ventilador((h, t))


def superficies_para_figura(resolucion: int = 41):
    """Construye el controlador y devuelve sus superficies."""
    controlador = ControladorDifuso(resolucion=resolucion)
    return controlador.superficie()
