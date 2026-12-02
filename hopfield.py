"""Red de Hopfield para limpiar lecturas ruidosas de humedad y pH.

Cada variable se cuantiza en 32 niveles y cada nivel se codifica con una
palabra bipolar de 32 bits casi ortogonal (generada con una semilla fija).
El patrón de una lectura es la concatenación de los códigos de humedad y pH,
de modo que la red tiene 64 neuronas. Se almacenan 24 perfiles de referencia
con la regla de proyección, que garantiza que sean puntos fijos aunque estén
correlacionados. La red se actualiza de forma asíncrona hasta converger y la
lectura se reconstruye buscando el código de nivel más parecido.
"""
from __future__ import annotations

import numpy as np

NIVELES = 32
RANGO_THETA = (20.0, 100.0)
RANGO_PH = (4.0, 8.0)
N_NEURONAS = 2 * NIVELES


def _codigos(semilla: int) -> np.ndarray:
    """Palabras bipolares casi ortogonales para cada nivel de cuantización."""
    generador = np.random.default_rng(semilla)
    return generador.choice([-1.0, 1.0], size=(NIVELES, NIVELES))


CODIGOS_THETA = _codigos(1234)
CODIGOS_PH = _codigos(5678)


def _nivel(valor: float, rango: tuple[float, float]) -> int:
    proporcion = (np.clip(valor, *rango) - rango[0]) / (rango[1] - rango[0])
    return int(round(proporcion * (NIVELES - 1)))


def _codificar_variable(valor: float, rango: tuple[float, float],
                        codigos: np.ndarray) -> np.ndarray:
    return codigos[_nivel(valor, rango)].copy()


def _decodificar_variable(bits: np.ndarray, rango: tuple[float, float],
                          codigos: np.ndarray) -> float:
    nivel = int(np.argmax(bits @ codigos.T))
    return rango[0] + nivel / (NIVELES - 1) * (rango[1] - rango[0])


def codificar(theta: float, ph: float) -> np.ndarray:
    return np.concatenate([
        _codificar_variable(theta, RANGO_THETA, CODIGOS_THETA),
        _codificar_variable(ph, RANGO_PH, CODIGOS_PH),
    ])


def decodificar(patron: np.ndarray) -> tuple[float, float]:
    return (_decodificar_variable(patron[:NIVELES], RANGO_THETA, CODIGOS_THETA),
            _decodificar_variable(patron[NIVELES:], RANGO_PH, CODIGOS_PH))


class RedHopfield:
    def __init__(self, n_neuronas: int = N_NEURONAS):
        self.n = n_neuronas
        self.W = np.zeros((n_neuronas, n_neuronas))
        self.regla = "sin entrenar"
        self.patrones: np.ndarray | None = None

    def almacenar(self, patrones: list[np.ndarray] | np.ndarray,
                  regla: str = "proyeccion") -> "RedHopfield":
        X = np.asarray(patrones, dtype=float).T  # n x M
        self.patrones = X.copy()
        if regla == "hebb":
            self.W = (X @ X.T) / self.n
        else:
            self.W = X @ np.linalg.pinv(X.T @ X) @ X.T
        np.fill_diagonal(self.W, 0.0)
        self.regla = regla
        return self

    def recuperar(self, patron: np.ndarray, pasos: int = 40,
                  rng: np.random.Generator | None = None,
                  modo_orden: str = "aleatorio") -> np.ndarray:
        """Actualiza la red hasta converger.

        ``modo_orden="aleatorio"`` (por defecto) reproduce el
        comportamiento histórico; ``"secuencial"`` recorre las neuronas
        siempre en el mismo orden, lo que permite comparar la
        implementación con la del panel interactivo.
        """
        rng = rng or np.random.default_rng(0)
        estado = np.asarray(patron, dtype=float).copy()
        secuencia = np.arange(self.n)
        for _ in range(pasos):
            if modo_orden == "aleatorio":
                rng.shuffle(secuencia)
            cambio = False
            for i in secuencia:
                nuevo = 1.0 if self.W[i] @ estado >= 0.0 else -1.0
                if nuevo != estado[i]:
                    estado[i] = nuevo
                    cambio = True
            if not cambio:
                break
        return estado

    def energia(self, patron: np.ndarray) -> float:
        return -0.5 * patron @ self.W @ patron


def perfiles_referencia() -> np.ndarray:
    """Perfiles (humedad, pH) usados por el limpiador y por la prueba."""
    humedades = np.linspace(40.0, 90.0, 8)
    acideces = (5.4, 6.0, 6.6)
    return np.array([(h, p) for h in humedades for p in acideces])


def entrenar_limpiador() -> RedHopfield:
    perfiles = perfiles_referencia()
    patrones = np.array([codificar(t, p) for t, p in perfiles])
    return RedHopfield().almacenar(patrones, regla="proyeccion")


def evaluar_recuperacion(red: RedHopfield, proporcion_ruido: float = 0.15,
                         ensayos: int = 200, semilla: int = 7) -> float:
    """Tasa de recuperación exacta de un perfil almacenado con ruido."""
    rng = np.random.default_rng(semilla)
    patrones = red.patrones.T
    aciertos = 0
    for _ in range(ensayos):
        indice = int(rng.integers(len(patrones)))
        original = patrones[indice]
        ruidoso = original.copy()
        n_bits = int(round(proporcion_ruido * len(original)))
        posiciones = rng.choice(len(original), size=n_bits, replace=False)
        ruidoso[posiciones] *= -1.0
        recuperado = red.recuperar(ruidoso, rng=rng)
        aciertos += int(np.array_equal(recuperado, original))
    return 100.0 * aciertos / ensayos


class LimpiadorLecturas:
    """Combina la red de Hopfield con una mediana móvil."""

    def __init__(self, red: RedHopfield, ventana: int = 5,
                 modo_orden: str = "aleatorio"):
        self.red = red
        self.ventana = ventana
        self.modo_orden = modo_orden
        self.historial: list[tuple[float, float]] = []

    def __call__(self, theta: float, ph: float) -> tuple[float, float]:
        self.historial.append((theta, ph))
        if len(self.historial) > self.ventana:
            self.historial.pop(0)
        mediana = np.median(np.array(self.historial), axis=0)

        recuperado = self.red.recuperar(codificar(theta, ph),
                                        modo_orden=self.modo_orden)
        theta_h, ph_h = decodificar(recuperado)

        # Si Hopfield se aleja demasiado de la mediana se usa la mediana
        if abs(theta_h - mediana[0]) <= 10.0 and abs(ph_h - mediana[1]) <= 0.9:
            return 0.5 * theta_h + 0.5 * mediana[0], 0.5 * ph_h + 0.5 * mediana[1]
        return float(mediana[0]), float(mediana[1])
