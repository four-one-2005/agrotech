"""Red neuronal con backpropagation para pronosticar el clima exterior.

Predice la temperatura y la radiación solar de las próximas 4 horas a partir
de las 24 horas previas. Se usa un perceptrón multicapa de scikit-learn
(32 y 16 neuronas, activación tangente hiperbólica) entrenado con
backpropagation y parada temprana.
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HISTORIA = 24
HORIZONTE = 4


def _caracteristicas(temp: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """Vector de 24x4 características para cada hora t."""
    n = len(temp)
    filas = []
    for hora in range(HISTORIA):
        filas.append(temp[HISTORIA - 1 - hora:n - 1 - hora])
        filas.append(rad[HISTORIA - 1 - hora:n - 1 - hora])
        # hora del día codificada con seno y coseno (ciclo de 24 h)
        h = np.arange(HISTORIA, n) % 24
        filas.append(np.sin(2.0 * np.pi * h / 24.0))
        filas.append(np.cos(2.0 * np.pi * h / 24.0))
    return np.column_stack(filas)


def construir_dataset(temp: np.ndarray, rad: np.ndarray):
    """Devuelve X, y y el índice de la hora base de cada muestra."""
    temp = np.asarray(temp, dtype=float)
    rad = np.asarray(rad, dtype=float)
    X = _caracteristicas(temp, rad)
    n = len(temp) - HISTORIA - HORIZONTE
    X = X[:n]
    horas = np.arange(HISTORIA, HISTORIA + n)
    y = np.column_stack([
        temp[horas + k] for k in range(1, HORIZONTE + 1)
    ] + [
        rad[horas + k] for k in range(1, HORIZONTE + 1)
    ])
    return X, y, horas


class RedClima:
    """RNA de pronóstico a 4 horas."""

    def __init__(self, semilla: int = 42):
        self.modelo = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="tanh",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=25,
            validation_fraction=0.15,
            random_state=semilla,
        )
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def entrenar(self, X: np.ndarray, y: np.ndarray) -> "RedClima":
        Xs = self.x_scaler.fit_transform(X)
        ys = self.y_scaler.fit_transform(y)
        self.modelo.fit(Xs, ys)
        return self

    def predecir(self, X: np.ndarray) -> np.ndarray:
        return self.y_scaler.inverse_transform(
            self.modelo.predict(self.x_scaler.transform(X)))

    def predecir_una(self, temp_hist: np.ndarray, rad_hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pronóstico de 4 horas a partir de las 24 horas previas."""
        temp_hist = np.asarray(temp_hist, dtype=float)
        rad_hist = np.asarray(rad_hist, dtype=float)
        hora = np.arange(HISTORIA, 2 * HISTORIA) % 24
        filas = []
        for k in range(HISTORIA):
            filas.extend([temp_hist[k], rad_hist[k],
                          np.sin(2 * np.pi * hora[k] / 24),
                          np.cos(2 * np.pi * hora[k] / 24)])
        X = np.array([filas])
        y = self.predecir(X)[0]
        return y[:HORIZONTE], y[HORIZONTE:]


def mae_persistencia(temp: np.ndarray, horas: np.ndarray) -> float:
    """MAE del modelo de persistencia (repite el último valor observado)."""
    errores = []
    for k in range(1, HORIZONTE + 1):
        errores.append(np.abs(temp[horas + k] - temp[horas]))
    return float(np.mean(errores))


def evaluar(temp: np.ndarray, rad: np.ndarray, semilla: int = 42):
    """Entrena, evalúa y devuelve el modelo, las métricas y el pronóstico."""
    X, y, horas = construir_dataset(temp, rad)
    n = len(X)
    # División cronológica 70 / 15 / 15
    fin_train = int(0.70 * n)
    fin_val = int(0.85 * n)
    modelo = RedClima(semilla=semilla)
    modelo.entrenar(X[:fin_train], y[:fin_train])

    y_pred = modelo.predecir(X[fin_val:])
    y_real = y[fin_val:]
    mae_temp = float(np.mean(np.abs(y_pred[:, :HORIZONTE] - y_real[:, :HORIZONTE])))
    mae_rad = float(np.mean(np.abs(y_pred[:, HORIZONTE:] - y_real[:, HORIZONTE:])))
    base = mae_persistencia(temp[horas[fin_val:]], np.zeros_like(horas[fin_val:]))
    # Persistencia sobre el mismo conjunto de prueba
    errores_base = []
    for k in range(1, HORIZONTE + 1):
        errores_base.append(np.abs(temp[horas[fin_val:] + k] - temp[horas[fin_val:]]))
    base = float(np.mean(errores_base))
    mejora = 100.0 * (base - mae_temp) / base

    # Reentrenar con todo el conjunto para usarlo en la simulación
    modelo_final = RedClima(semilla=semilla).entrenar(X, y)

    return {
        "modelo": modelo_final,
        "X": X,
        "y": y,
        "horas": horas,
        "mae_temperatura": mae_temp,
        "mae_radiacion": mae_rad,
        "mae_persistencia": base,
        "mejora_pct": mejora,
        "iteraciones": int(modelo.modelo.n_iter_),
        "capas": modelo.modelo.hidden_layer_sizes,
        "pred_test": y_pred,
        "real_test": y_real,
        "horas_test": horas[fin_val:],
    }


def pronostico_por_hora(modelo: RedClima, temp: np.ndarray, rad: np.ndarray):
    """Pronóstico de t+1..t+4 para cada hora (NaN en las primeras 24)."""
    n = len(temp)
    pred_t = np.full((n, HORIZONTE), np.nan)
    pred_r = np.full((n, HORIZONTE), np.nan)
    for i in range(HISTORIA, n):
        pt, pr = modelo.predecir_una(temp[i - HISTORIA:i], rad[i - HISTORIA:i])
        pred_t[i] = pt
        pred_r[i] = pr
    return pred_t, pred_r
