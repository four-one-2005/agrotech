"""Mapa autoorganizado (SOM) para clasificar el estado del cultivo.

Se entrena una malla de 6 x 6 neuronas con las variables del cultivo
normalizadas y luego se agrupan los vectores de pesos en tres clústeres con
K-means. Cada clúster se interpreta con la etiqueta mayoritaria.
"""
from __future__ import annotations

import numpy as np
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from simulador import NOMBRES_ESTADO

VARIABLES = ("humedad", "pH", "conductividad", "edad", "temperatura")


class ClasificadorSOM:
    def __init__(self, malla: int = 6, iteraciones: int = 2000,
                 semilla: int = 42):
        self.malla = malla
        self.iteraciones = iteraciones
        self.semilla = semilla
        self.som: MiniSom | None = None
        self.kmeans: KMeans | None = None
        self.scaler: StandardScaler | None = None
        self.mapa_etiquetas: dict[int, int] = {}
        self.nombres_cluster: dict[int, str] = {}
        self.error_cuantizacion: float = float("nan")
        self.error_cuantizacion_inicial: float = float("nan")

    def entrenar(self, X: np.ndarray) -> "ClasificadorSOM":
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.som = MiniSom(
            self.malla, self.malla, X.shape[1],
            sigma=1.5, learning_rate=0.5, random_seed=self.semilla,
            neighborhood_function="gaussian",
        )
        self.som.random_weights_init(Xs)
        self.error_cuantizacion_inicial = float(self.som.quantization_error(Xs))
        self.som.train_random(Xs, self.iteraciones)
        self.error_cuantizacion = float(self.som.quantization_error(Xs))
        pesos = self.som.get_weights().reshape(-1, X.shape[1])
        self.kmeans = KMeans(n_clusters=3, n_init=10,
                             random_state=self.semilla).fit(pesos)
        return self

    def _cluster_de_muestra(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        indice = np.array([self.som.winner(x) for x in Xs])
        fila = indice[:, 0] * self.malla + indice[:, 1]
        return self.kmeans.labels_[fila]

    def ajustar_etiquetas(self, X: np.ndarray, y: np.ndarray) -> float:
        """Asigna a cada clúster la etiqueta mayoritaria y devuelve la exactitud."""
        clusters = self._cluster_de_muestra(X)
        self.mapa_etiquetas = {}
        for c in np.unique(clusters):
            etiquetas, conteos = np.unique(y[clusters == c], return_counts=True)
            self.mapa_etiquetas[int(c)] = int(etiquetas[np.argmax(conteos)])
        for c, etiqueta in self.mapa_etiquetas.items():
            self.nombres_cluster[c] = NOMBRES_ESTADO[etiqueta]
        prediccion = np.vectorize(self.mapa_etiquetas.get)(clusters)
        return float(np.mean(prediccion == y))

    def predecir(self, X: np.ndarray) -> np.ndarray:
        clusters = self._cluster_de_muestra(X)
        return np.vectorize(self.mapa_etiquetas.get)(clusters)

    def posicion_bmu(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return np.array([self.som.winner(x) for x in Xs])

    def umatriz(self) -> np.ndarray:
        return self.som.distance_map().T
