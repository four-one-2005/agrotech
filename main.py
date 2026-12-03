"""Programa principal de AgroTech.

Ejecuta el ciclo completo: carga del clima real de Santa Cruz, entrenamiento
de los cinco módulos de inteligencia artificial, simulación comparativa de
tres escenarios de control, estudio de convergencia del paso de integración
y generación de resultados y figuras.

Ventana del proyecto:
    entrenamiento de la RNA   2025-01-01 a 2026-10-31
    mes simulado              2026-11-01 a 2026-11-30
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from difusa import ControladorDifuso
from genetico import DIAS, kc_etapa, optimizar_plan
from hopfield import (LimpiadorLecturas, entrenar_limpiador,
                      evaluar_recuperacion, perfiles_referencia)
from rna import HISTORIA, HORIZONTE, RedClima, construir_dataset
from simulador import (MINUTOS_DIA, Clima, ControlOnOff, Parametros, simular)
from som import ClasificadorSOM

RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})

MES_INICIO = "2026-11-01"
MES_FIN = "2026-11-30 23:00"
CORTE_ENTRENAMIENTO = "2026-10-31 23:00"
SOM_INICIO = "2025-08-01"

COLUMNAS_CLIMA = ("temperatura_c", "radiacion_wm2", "humedad_relativa",
                  "viento_kmh", "precipitacion_mm")


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def cargar_clima() -> pd.DataFrame:
    """Serie horaria de ERA5 con relleno lineal de huecos."""
    df = pd.read_csv(RAIZ / "data" / "clima_santacruz.csv", parse_dates=["fecha"])
    df = df.set_index("fecha").sort_index()
    presentes = [c for c in COLUMNAS_CLIMA if c in df.columns]
    df[presentes] = (df[presentes]
                     .interpolate(limit_direction="both")
                     .ffill()
                     .bfill())
    return df


def cargar_validacion() -> dict:
    ruta = RAIZ / "data" / "validacion_estacion.json"
    if not ruta.exists():
        return {}
    return json.loads(ruta.read_text(encoding="utf-8"))


def ventana(df: pd.DataFrame, inicio: str, fin: str) -> pd.DataFrame:
    return df.loc[inicio:fin]


def guardar_json(datos: dict, ruta: Path) -> None:
    def convertir(valor):
        if isinstance(valor, dict):
            return {k: convertir(v) for k, v in valor.items()}
        if isinstance(valor, (list, tuple)):
            return [convertir(v) for v in valor]
        if isinstance(valor, np.ndarray):
            return convertir(valor.tolist())
        if isinstance(valor, (np.floating, float)):
            return float(valor)
        if isinstance(valor, (np.integer, int)):
            return int(valor)
        return valor

    ruta.write_text(json.dumps(convertir(datos), indent=2, ensure_ascii=False),
                    encoding="utf-8")


def guardar_datos_panel(df_mes: pd.DataFrame, pron_t_h: np.ndarray,
                        pron_r_h: np.ndarray, etapa_hora: np.ndarray,
                        ga: dict, dias: int, ruta: Path) -> None:
    """Exporta las entradas que necesita el panel interactivo.

    Solo se guardan las series que dependen de los modelos entrenados
    (clima del mes, pronóstico de la RNA, clúster del SOM y plan del
    algoritmo genético). Las series simuladas ya están en los ``.npz``.
    """
    datos = {
        "meta": {
            "inicio": MES_INICIO,
            "dias": dias,
            "semilla": 5,
            "generado": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fuente_clima": "ERA5 (Open-Meteo), coordenadas del proyecto",
            "validacion": "Estación SLVR (Viru Viru), noviembre 2026",
        },
        "clima": {
            "t": [float(v) for v in df_mes["temperatura_c"]],
            "rad": [max(0.0, float(v)) for v in df_mes["radiacion_wm2"]],
            "hr": [float(v) for v in df_mes["humedad_relativa"]],
            "viento": [float(v) for v in df_mes["viento_kmh"]],
        },
        "pronostico": {
            "t": [float(v) for v in pron_t_h],
            "rad": [float(v) for v in pron_r_h],
        },
        "etapa": [int(v) for v in etapa_hora],
        "plan": {
            "ec": [float(v) for v in ga["ec"]],
            "luz": [float(v) for v in ga["luz"]],
        },
    }
    ruta.write_text(json.dumps(datos, separators=(",", ":"), ensure_ascii=False),
                    encoding="utf-8")


# --------------------------------------------------------------------------
# Controladores
# --------------------------------------------------------------------------
class ControlRegimen:
    """Política de operación de un escenario del simulador.

    Se usa para generar el conjunto de datos balanceado de los tres estados
    del cultivo (estrés hídrico, floración y crecimiento normal).
    """

    def __init__(self, umbral_agua: float, ec: float, horas_luz: float,
                 histeresis: float = 6.0, umbral_fan: float = 30.0,
                 kc: float = 0.85):
        self.umbral_agua = umbral_agua
        self.ec_objetivo = ec
        self.horas_luz = horas_luz
        self.histeresis = histeresis
        self.umbral_fan = umbral_fan
        self.kc = kc
        self.agua = 0.0
        self.dt_min = 1.0

    def decidir(self, minuto: int, dia: int, t_med: float,
                theta_med: float, ph_med: float) -> dict:
        self.agua = 1.0 if theta_med < self.umbral_agua else (
            0.0 if theta_med > self.umbral_agua + self.histeresis else self.agua)
        hora = (minuto % MINUTOS_DIA) / 60.0
        return {
            "agua": self.agua,
            "ventilador": 1.0 if t_med > self.umbral_fan else (
                0.0 if t_med < self.umbral_fan - 2.0 else 0.0),
            "calefactor": 1.0 if t_med < 19.0 else 0.0,
            "luz": 1.0 if hora < self.horas_luz else 0.0,
            "ec_objetivo": self.ec_objetivo,
            "kc": self.kc,
        }


def generar_dataset_estado(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Simula los tres estados del cultivo y devuelve las muestras horarias."""
    escenarios = [
        (0, Parametros(edad_inicial_dias=20.0, theta_inicial=40.0),
         ControlRegimen(48.0, 1.80, 1.0, histeresis=4.0, kc=0.75)),
        (1, Parametros(edad_inicial_dias=45.0, theta_inicial=72.0,
                       ec_inicial=1.95),
         ControlRegimen(70.0, 1.95, 3.0, kc=1.05)),
        (2, Parametros(edad_inicial_dias=5.0, theta_inicial=70.0,
                       ec_inicial=1.60),
         ControlRegimen(66.0, 1.60, 1.0, kc=0.85)),
    ]
    rng = np.random.default_rng(21)
    muestras, etiquetas, bloques = [], [], []
    inicio = pd.Timestamp(SOM_INICIO)
    for etiqueta, parametros, control in escenarios:
        fin = inicio + pd.Timedelta(hours=40 * 24 - 1)
        tramo = df.loc[inicio:fin]
        inicio += pd.Timedelta(days=40)
        clima = Clima(tramo["temperatura_c"].to_numpy(),
                      tramo["radiacion_wm2"].to_numpy(),
                      tramo["humedad_relativa"].to_numpy(),
                      tramo["viento_kmh"].to_numpy())
        simulacion = simular(control, clima, dias=40, p=parametros,
                             semilla=3, guardar_serie=True)
        serie = simulacion["serie"]
        n_horas = len(serie["theta"]) // 60
        edad = parametros.edad_inicial_dias + np.arange(n_horas) / 24.0
        X = np.column_stack([
            serie["theta"][::60][:n_horas],
            serie["ph"][::60][:n_horas],
            serie["ec"][::60][:n_horas],
            edad,
            serie["t_int"][::60][:n_horas],
        ])
        # Ruido de medición de los sensores
        X[:, 0] += rng.normal(0.0, 2.0, n_horas)
        X[:, 1] += rng.normal(0.0, 0.10, n_horas)
        X[:, 2] += rng.normal(0.0, 0.05, n_horas)
        X[:, 4] += rng.normal(0.0, 0.35, n_horas)
        inicio_bloque = sum(len(m) for m in muestras)
        muestras.append(X)
        etiquetas.append(np.full(n_horas, etiqueta))
        bloques.append((inicio_bloque, inicio_bloque + n_horas))
    return np.vstack(muestras), np.concatenate(etiquetas), bloques


class ControlAgroTech:
    """Controlador difuso con predicción de la RNA y plan del algoritmo genético."""

    def __init__(self, difuso: ControladorDifuso, pron_t: np.ndarray,
                 pron_r: np.ndarray, radiacion: np.ndarray,
                 plan_ec: np.ndarray, plan_luz: np.ndarray,
                 etapa_hora: np.ndarray | None):
        self.difuso = difuso
        self.pron_t = pron_t
        self.pron_r = pron_r
        self.radiacion = radiacion
        self.plan_ec = plan_ec
        self.plan_luz = plan_luz
        self.etapa_hora = etapa_hora
        self.kc_etapa = np.array([kc_etapa(i) for i in range(3)])
        self.dia = -1
        self.luz_usada = 0.0
        self.calefactor = 0.0
        self.dt_min = 1.0

    def decidir(self, minuto: int, dia: int, t_med: float,
                theta_med: float, ph_med: float) -> dict:
        if dia != self.dia:
            self.dia = dia
            self.luz_usada = 0.0

        agua, ventilador = self.difuso.calcular(theta_med, t_med)

        # Predicción a 4 h: adelanta la ventilación si se espera calor
        if self.pron_t[minuto] >= 31.0:
            ventilador = max(ventilador, 0.75)

        # Predicción de radiación: refuerza el riego antes de un pico
        agua *= 1.0 + 0.15 * (self.pron_r[minuto] / 1000.0)

        # Clúster del SOM: en estrés hídrico se aumenta la ganancia del riego
        etapa = 2
        if self.etapa_hora is not None:
            etapa = int(self.etapa_hora[min(minuto // 60, len(self.etapa_hora) - 1)])
            if etapa == 0:
                agua *= 1.25

        # Calefacción por termostato (igual en ambos sistemas)
        if t_med < 18.5:
            self.calefactor = 1.0
        elif t_med > 19.5:
            self.calefactor = 0.0

        # Luz artificial según el plan del algoritmo genético
        hora = (minuto % MINUTOS_DIA) / 60.0
        objetivo = self.plan_luz[min(dia, len(self.plan_luz) - 1)] * 60.0
        luz = 0.0
        if (self.luz_usada < objetivo and self.radiacion[minuto] < 250.0
                and (hora >= 18.0 or hora < 6.0)):
            luz = 1.0
            self.luz_usada += self.dt_min

        return {
            "agua": float(np.clip(agua, 0.0, 1.0)),
            "ventilador": float(np.clip(ventilador, 0.0, 1.0)),
            "calefactor": self.calefactor,
            "luz": luz,
            "ec_objetivo": float(self.plan_ec[min(dia, len(self.plan_ec) - 1)]),
            "kc": float(self.kc_etapa[etapa]),
        }


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def figura_prediccion(real: np.ndarray, pred: np.ndarray, ruta: Path) -> None:
    horizonte = HORIZONTE - 1
    fig, ejes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    horas = np.arange(min(168, len(real)))
    ejes[0].plot(horas, real[horas, horizonte], color="black", lw=1.2,
                 label="Real (t+4 h)")
    ejes[0].plot(horas, pred[horas, horizonte], color="tab:orange", lw=1.0,
                 label="RNA (t+4 h)")
    ejes[0].set_ylabel("Temperatura (°C)")
    ejes[0].legend(loc="upper right", fontsize=8)
    ejes[1].plot(horas, real[horas, HORIZONTE + horizonte], color="black", lw=1.2,
                 label="Real (t+4 h)")
    ejes[1].plot(horas, pred[horas, HORIZONTE + horizonte], color="tab:green",
                 lw=1.0, label="RNA (t+4 h)")
    ejes[1].set_ylabel("Radiación (W/m²)")
    ejes[1].set_xlabel("Horas del conjunto de prueba (noviembre de 2026)")
    ejes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Pronóstico de la RNA a 4 horas")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_som(som: ClasificadorSOM, X: np.ndarray, y: np.ndarray,
               ruta: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    ax1.imshow(som.umatriz(), cmap="bone_r", origin="lower")
    pos = som.posicion_bmu(X)
    etiquetas = som.predecir(X)
    colores = {0: "tab:red", 1: "tab:purple", 2: "tab:green"}
    for etiqueta, nombre in enumerate(("estrés hídrico", "floración", "crecimiento normal")):
        mascara = etiquetas == etiqueta
        if mascara.any():
            ax1.scatter(pos[mascara, 1] + 0.5, pos[mascara, 0] + 0.5,
                        s=8, alpha=0.5, color=colores[etiqueta], label=nombre)
    ax1.set_title("Mapa autoorganizado (U-matrix)")
    ax1.legend(fontsize=7, loc="upper right")

    for etiqueta, nombre in enumerate(("estrés hídrico", "floración", "crecimiento normal")):
        mascara = y == etiqueta
        ax2.scatter(X[mascara, 0], X[mascara, 3], s=6, alpha=0.5,
                    color=colores[etiqueta], label=nombre)
    ax2.set_xlabel("Humedad del sustrato (%)")
    ax2.set_ylabel("Edad del cultivo (días)")
    ax2.set_title("Estados del cultivo")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_hopfield(theta_real: np.ndarray, theta_ruido: np.ndarray,
                    theta_limpio: np.ndarray, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    n = min(160, len(theta_real))
    ax.plot(theta_real[:n], color="black", lw=1.4, label="Lectura real")
    ax.plot(theta_ruido[:n], ".", color="tab:red", ms=3, alpha=0.6,
            label="Sensor con ruido")
    ax.plot(theta_limpio[:n], color="tab:blue", lw=1.1,
            label="Después de Hopfield")
    ax.set_xlabel("Minuto")
    ax.set_ylabel("Humedad del sustrato (%)")
    ax.set_title("Limpieza de lecturas con la red de Hopfield")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_difusa(ruta: Path, resolucion: int = 161) -> None:
    """Superficies de control con una malla fina solo para visualización.

    La simulación usa la superficie de 41 x 41 nodos (pasos de 1 °C); aquí se
    refina a 0,25 °C para que la transición del ventilador se aprecie como una
    rampa continua y no como un escalón.
    """
    difuso = ControladorDifuso(resolucion=resolucion)
    h, t, agua, ventilador = difuso.superficie()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    c1 = ax1.pcolormesh(h, t, agua, shading="auto", cmap="Blues")
    fig.colorbar(c1, ax=ax1, label="Apertura de válvula")
    ax1.set_xlabel("Humedad del sustrato (%)")
    ax1.set_ylabel("Temperatura interior (°C)")
    ax1.set_title("Salida: flujo de agua")
    c2 = ax2.pcolormesh(h, t, ventilador, shading="auto", cmap="Reds")
    fig.colorbar(c2, ax=ax2, label="Velocidad del ventilador")
    ax2.set_xlabel("Humedad del sustrato (%)")
    ax2.set_ylabel("Temperatura interior (°C)")
    ax2.set_title("Salida: ventilación")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_ga(historial: np.ndarray, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(historial, color="tab:blue", lw=1.4)
    ax.set_xlabel("Generación")
    ax.set_ylabel("Aptitud del mejor individuo")
    ax.set_title("Convergencia del algoritmo genético")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def figura_comparacion(escenarios: dict, ruta: Path) -> None:
    """Variación porcentual de cada escenario respecto del control ON/OFF.

    Se usa una rejilla de 2 x 3 con un eje por indicador para que las
    diferencias pequeñas (energía, costo, rendimiento) no queden aplastadas
    por el consumo de agua. Los valores absolutos están en la Tabla 7.
    """
    referencia = escenarios["ON/OFF"]
    nombres = [n for n in escenarios if n != "ON/OFF"]
    colores = {"ON/OFF + Hopfield": "tab:orange", "AgroTech": "tab:green"}
    metricas = [
        ("Agua", "agua_l"),
        ("Energía", "energia_kwh"),
        ("Costo", "costo_total_bs"),
        ("Rendimiento", "rendimiento"),
        ("kg/m²", "kg_m2"),
        ("Fuera de rango", "tiempo_fuera_rango_pct"),
    ]
    fig, ejes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, (titulo, clave) in zip(ejes.ravel(), metricas):
        valores = [(escenarios[n][clave] / referencia[clave] - 1.0) * 100.0
                   for n in nombres]
        barras = ax.bar(range(len(nombres)), valores, width=0.55,
                        color=[colores[n] for n in nombres])
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(titulo, fontsize=10)
        ax.set_xticks(range(len(nombres)), ["Hopfield", "AgroTech"],
                      fontsize=8)
        ax.set_ylabel("% vs ON/OFF", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", visible=False)
        margen = max(abs(v) for v in valores) * 0.25 + 1.0
        ax.set_ylim(min(0.0, min(valores)) - margen,
                    max(0.0, max(valores)) + margen)
        for barra, valor in zip(barras, valores):
            alto = barra.get_height()
            etiqueta = f"{valor:+.1f}".replace("-", "\u2212").replace(".", ",")
            ax.annotate(f"{etiqueta} %",
                        xy=(barra.get_x() + barra.get_width() / 2, alto),
                        xytext=(0, 3 if alto >= 0 else -3),
                        textcoords="offset points", ha="center",
                        va="bottom" if alto >= 0 else "top",
                        fontsize=8, fontweight="bold")
    manejadores = [Patch(color=colores[n], label=n) for n in nombres]
    fig.suptitle("Variación porcentual respecto del control ON/OFF",
                 fontsize=11)
    fig.legend(handles=manejadores, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(ruta)
    plt.close(fig)


def figura_arquitectura(ruta: Path) -> None:
    """Diagrama de bloques de la arquitectura general (Figura 1)."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    def caja(x, y, ancho, alto, texto):
        ax.add_patch(FancyBboxPatch(
            (x, y), ancho, alto,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.4, edgecolor="black", facecolor="#e8e8e8"))
        ax.text(x + ancho / 2, y + alto / 2, texto, ha="center",
                va="center", fontsize=11.5, linespacing=1.45)

    def flecha(x1, y1, x2, y2, halo=False):
        efectos = ([patheffects.withStroke(linewidth=4.0, foreground="white")]
                   if halo else None)
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black",
                                    lw=1.6, shrinkA=0, shrinkB=0,
                                    path_effects=efectos))

    def polilinea(puntos):
        """Polilínea con punta de flecha en el último tramo."""
        for (x1, y1), (x2, y2) in zip(puntos[:-2], puntos[1:-1]):
            ax.plot([x1, x2], [y1, y2], color="black", lw=1.6,
                    solid_capstyle="butt")
        flecha(*puntos[-2], *puntos[-1])

    caja(0.30, 5.20, 2.45, 0.85,
         "Sensores del\ninvernadero\n(humedad, pH, T, CE)")
    caja(3.60, 5.20, 2.50, 0.85, "Red de Hopfield\nLimpieza de lecturas")
    caja(6.90, 5.20, 2.60, 0.85,
         "SOM\nClúster del cultivo\n(estrés / floración / normal)")
    caja(0.30, 3.50, 2.05, 0.85, "Servicio\nmeteorológico")
    caja(3.30, 3.30, 3.00, 1.05,
         "RNA (Backpropagation)\nPredicción 4 h\nT exterior y radiación")
    caja(0.90, 1.35, 3.40, 1.10,
         "Lógica difusa\nControl inmediato (pasos de 60 s)\nAgua y ventilador")
    caja(5.55, 1.35, 3.75, 1.10,
         "Algoritmo genético\nPlan mensual de nutrientes\ny luz artificial")
    caja(3.60, 0.30, 2.85, 0.65, "Actuadores:\nválvulas, extractores, luz")

    flecha(2.75, 5.625, 3.60, 5.625)
    flecha(6.10, 5.625, 6.90, 5.625)
    polilinea([(3.60, 5.20), (2.55, 5.00), (2.55, 2.45)])
    flecha(3.65, 3.30, 3.30, 2.45)
    flecha(4.95, 3.30, 3.75, 2.45)
    polilinea([(7.35, 5.20), (7.35, 4.70), (2.90, 4.70), (2.90, 2.45)])
    flecha(6.10, 3.30, 7.05, 2.45)
    flecha(8.20, 5.20, 7.90, 2.45)
    flecha(3.30, 1.35, 4.15, 0.95)
    flecha(7.15, 1.35, 5.95, 0.95)
    # Se dibuja al final (y con halo) para que cruce por encima de las dos
    # verticales que bajan hacia la lógica difusa y no parezca una conexión.
    flecha(2.35, 3.925, 3.30, 3.925, halo=True)

    fig.tight_layout(pad=0.2)
    fig.savefig(ruta, dpi=160, facecolor="white")
    plt.close(fig)


def figura_convergencia(convergencia: dict, ruta: Path) -> None:
    pasos = list(convergencia)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(pasos, [convergencia[p]["agua_l"] for p in pasos], "o-",
            label="Agua (L)")
    ax.plot(pasos, [convergencia[p]["energia_kwh"] for p in pasos], "s-",
            label="Energía (kWh)")
    ax.plot(pasos, [convergencia[p]["rendimiento"] for p in pasos], "^-",
            label="Rendimiento (índice)")
    ax.set_xscale("log")
    ax.set_xlabel("Paso de integración (s)")
    ax.set_title("Convergencia del simulador (3 días, sin ruido)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


# --------------------------------------------------------------------------
# Programa
# --------------------------------------------------------------------------
def main() -> None:
    inicio = time.time()
    print("1/9  Cargando el clima real de Santa Cruz...")
    df = cargar_clima()
    validacion = cargar_validacion()
    temp = df["temperatura_c"].to_numpy()
    rad = np.clip(df["radiacion_wm2"].to_numpy(), 0.0, None)
    print(f"     {len(df)} horas · {df.index.min()} a {df.index.max()}")
    if validacion:
        t = validacion["temperatura_c"]
        print(f"     auditoría SLVR: sesgo {t['sesgo']:+.2f} °C · "
              f"RMSE {t['rmse']:.2f} °C")

    print("2/9  Entrenando la RNA de pronóstico (backpropagation)...")
    X, y, horas = construir_dataset(temp, rad)
    indice_prueba = int(df.index.searchsorted(pd.Timestamp(MES_INICIO)))
    corte = int(np.searchsorted(horas, indice_prueba))
    modelo = RedClima(semilla=42).entrenar(X[:corte], y[:corte])
    pred_todo = modelo.predecir(X)
    mae_por_horizonte = [
        float(np.mean(np.abs(pred_todo[corte:, k] - y[corte:, k])))
        for k in range(HORIZONTE)
    ]
    mae_temp = float(np.mean(np.abs(pred_todo[corte:, :HORIZONTE]
                                    - y[corte:, :HORIZONTE])))
    mae_rad = float(np.mean(np.abs(pred_todo[corte:, HORIZONTE:]
                                   - y[corte:, HORIZONTE:])))
    errores_base = [np.abs(temp[horas[corte:] + k] - temp[horas[corte:]])
                    for k in range(1, HORIZONTE + 1)]
    mae_base = float(np.mean(errores_base))
    mejora = 100.0 * (mae_base - mae_temp) / mae_base

    pred_h = np.full((len(temp), HORIZONTE), np.nan)
    pred_r_h = np.full((len(temp), HORIZONTE), np.nan)
    pred_h[horas] = pred_todo[:, :HORIZONTE]
    pred_r_h[horas] = pred_todo[:, HORIZONTE:]

    # Pronóstico alineado en el tiempo: la predicción hecha 4 h antes para
    # cada hora. Es la señal que puede usar un controlador predictivo.
    pron_t_al = np.full(len(temp), np.nan)
    pron_r_al = np.full(len(temp), np.nan)
    pron_t_al[HORIZONTE:] = pred_h[:-HORIZONTE, HORIZONTE - 1]
    pron_r_al[HORIZONTE:] = pred_r_h[:-HORIZONTE, HORIZONTE - 1]
    print(f"     MAE temperatura (4 h) = {mae_por_horizonte[-1]:.2f} °C | "
          f"media 4 h = {mae_temp:.2f} °C | persistencia = {mae_base:.2f} °C")

    print("3/9  Generando datos y entrenando el SOM...")
    p = Parametros()
    X_som, y_som, bloques = generar_dataset_estado(df)
    indices_train, indices_test = [], []
    for a, b in bloques:
        corte_bloque = a + int(0.7 * (b - a))
        indices_train.extend(range(a, corte_bloque))
        indices_test.extend(range(corte_bloque, b))
    indices_train = np.array(indices_train)
    indices_test = np.array(indices_test)

    som = ClasificadorSOM(malla=6, iteraciones=5000, semilla=42)
    som.entrenar(X_som[indices_train])
    exactitud = som.ajustar_etiquetas(X_som[indices_train], y_som[indices_train])
    pred_som_test = som.predecir(X_som[indices_test])
    exactitud_test = float(np.mean(pred_som_test == y_som[indices_test]))
    print(f"     Exactitud SOM (prueba) = {100*exactitud_test:.1f} % | "
          f"error de cuantización = {som.error_cuantizacion:.3f}")

    print("4/9  Evaluando la red de Hopfield...")
    red = entrenar_limpiador()
    recuperacion = evaluar_recuperacion(red, proporcion_ruido=0.15, ensayos=200)
    print(f"     Recuperación con 15 % de ruido = {recuperacion:.1f} %")

    print("5/9  Construyendo el controlador difuso...")
    difuso = ControladorDifuso(resolucion=41)

    print("6/9  Simulación preliminar y planificación con el algoritmo genético...")
    df_mes = ventana(df, MES_INICIO, MES_FIN)
    dias = len(df_mes) // 24
    clima_mes = Clima(df_mes["temperatura_c"].to_numpy(),
                      df_mes["radiacion_wm2"].to_numpy(),
                      df_mes["humedad_relativa"].to_numpy(),
                      df_mes["viento_kmh"].to_numpy())
    rad_min = clima_mes.por_minuto(dias * MINUTOS_DIA)["rad"]
    idx_inicio = indice_prueba
    pron_t_h = pron_t_al[idx_inicio:idx_inicio + dias * 24]
    pron_r_h = np.clip(pron_r_al[idx_inicio:idx_inicio + dias * 24], 0.0, None)
    pron_t_h = np.nan_to_num(pron_t_h, nan=float(np.mean(df_mes["temperatura_c"])))
    pron_r_h = np.nan_to_num(pron_r_h, nan=0.0)
    pron_t = np.repeat(pron_t_h, 60)
    pron_r = np.repeat(pron_r_h, 60)

    plan_ec = np.full(dias, 1.8)
    plan_luz = np.full(dias, 3.0)
    preliminar = simular(
        ControlAgroTech(difuso, pron_t, pron_r, rad_min, plan_ec, plan_luz, None),
        clima_mes, dias=dias, p=p, semilla=5,
        limpiador=LimpiadorLecturas(red), guardar_serie=True)
    serie_p = preliminar["serie"]
    n_h = len(serie_p["theta"]) // 60
    edad_p = p.edad_inicial_dias + np.arange(n_h) / 24.0
    X_plan = np.column_stack([serie_p["theta"][::60][:n_h],
                              serie_p["ph"][::60][:n_h],
                              serie_p["ec"][::60][:n_h],
                              edad_p,
                              serie_p["t_int"][::60][:n_h]])
    etapa_hora = som.predecir(X_plan)
    etapa = int(np.bincount(etapa_hora[-120:], minlength=3).argmax())
    print(f"     Clústeres del mes: estrés {np.sum(etapa_hora == 0)}, "
          f"floración {np.sum(etapa_hora == 1)}, normal {np.sum(etapa_hora == 2)}")

    rad_norm_dia = np.array([
        np.mean(pron_r_h[d * 24:(d + 1) * 24][pron_r_h[d * 24:(d + 1) * 24] > 50.0]
                if np.any(pron_r_h[d * 24:(d + 1) * 24] > 50.0) else [0.0])
        for d in range(dias)]) / 1000.0
    ga = optimizar_plan(rad_norm_dia, etapa, semilla=42)
    print(f"     Etapa del cultivo (SOM): {ga['etapa_nombre']} (EC objetivo "
          f"{ga['ec_objetivo']:.2f}, Kc {ga['kc']:.2f}) | reducción de costo "
          f"= {ga['reduccion_costo_pct']:.1f} %")

    print("7/9  Simulación comparativa de 30 días (tres escenarios)...")
    base = simular(ControlOnOff(p), clima_mes, dias=dias, p=p,
                   semilla=5, guardar_serie=True)
    base_hop = simular(ControlOnOff(p), clima_mes, dias=dias, p=p,
                       semilla=5, limpiador=LimpiadorLecturas(red),
                       guardar_serie=True)
    agro = simular(
        ControlAgroTech(difuso, pron_t, pron_r, rad_min,
                        ga["ec"], ga["luz"], etapa_hora),
        clima_mes, dias=dias, p=p, semilla=5,
        limpiador=LimpiadorLecturas(red), guardar_serie=True)
    np.savez_compressed(RESULTADOS / "serie_onoff.npz", **base["serie"])
    np.savez_compressed(RESULTADOS / "serie_onoff_hopfield.npz", **base_hop["serie"])
    np.savez_compressed(RESULTADOS / "serie_agrotech.npz", **agro["serie"])
    guardar_datos_panel(df_mes, pron_t_h, pron_r_h, etapa_hora, ga, dias,
                        RESULTADOS / "panel_datos.json")
    diagnosticar(base["serie"], agro["serie"], p, ga)

    print("8/9  Estudio de convergencia del paso de integración...")
    convergencia = {}
    for paso in (60, 10, 1):
        p_conv = Parametros()
        p_conv.sigma_theta = 0.0
        p_conv.sigma_ph = 0.0
        p_conv.sigma_t = 0.0
        p_conv.sigma_ec = 0.0
        t0 = time.time()
        resultado = simular(
            ControlAgroTech(difuso, pron_t, pron_r, rad_min,
                            ga["ec"], ga["luz"], etapa_hora),
            clima_mes, dias=3, p=p_conv, semilla=5, paso_s=paso)
        convergencia[str(paso)] = {
            "agua_l": float(resultado["agua_l"]),
            "energia_kwh": float(resultado["energia_kwh"]),
            "costo_total_bs": float(resultado["costo_total_bs"]),
            "rendimiento": float(resultado["rendimiento"]),
            "segundos": float(time.time() - t0),
        }
        print(f"     paso {paso:>2} s: agua {resultado['agua_l']:.1f} L · "
              f"energía {resultado['energia_kwh']:.2f} kWh · "
              f"rendimiento {resultado['rendimiento']:.2f} · "
              f"{time.time() - t0:.1f} s")
    referencia_60 = convergencia["60"]
    for paso in ("10", "1"):
        claves = ("agua_l", "energia_kwh", "costo_total_bs", "rendimiento")
        convergencia[paso]["dif_max_pct"] = max(
            abs(convergencia[paso][c] - referencia_60[c]) / abs(referencia_60[c])
            * 100.0 for c in claves if referencia_60[c])
    convergencia["60"]["dif_max_pct"] = 0.0

    print("9/9  Generando figuras y resultados...")
    figura_prediccion(y[corte:], pred_todo[corte:],
                      RESULTADOS / "fig_prediccion.png")
    figura_som(som, X_som, y_som, RESULTADOS / "fig_som.png")
    figura_difusa(RESULTADOS / "fig_difusa.png")
    figura_ga(ga["historial"], RESULTADOS / "fig_ga.png")
    figura_comparacion({"ON/OFF": base, "ON/OFF + Hopfield": base_hop,
                        "AgroTech": agro}, RESULTADOS / "fig_comparacion.png")
    figura_convergencia(convergencia, RESULTADOS / "fig_convergencia.png")
    figura_arquitectura(RESULTADOS / "fig_arquitectura.png")

    # Ejemplo de limpieza de lecturas con Hopfield
    rng = np.random.default_rng(3)
    theta_base = 70.0 + 8.0 * np.sin(np.arange(160) / 18.0)
    theta_ruido = theta_base + rng.normal(0.0, 2.0, 160)
    limpiador = LimpiadorLecturas(red)
    theta_limpio = np.array([limpiador(t, 6.0)[0] for t in theta_ruido])
    figura_hopfield(theta_base, theta_ruido, theta_limpio,
                    RESULTADOS / "fig_hopfield.png")

    claves = ("agua_l", "agua_drenada_l", "agua_neta_l", "agua_mm",
              "et_total_mm", "vpd_medio_kpa", "energia_kwh", "costo_agua_bs",
              "costo_energia_bs", "costo_nutrientes_bs", "costo_total_bs",
              "rendimiento", "biomasa_g_m2", "kg_m2",
              "tiempo_fuera_rango_pct", "tiempo_fuera_temperatura_pct",
              "tiempo_fuera_humedad_pct", "tiempo_humedad_optima_pct")
    resultados = {
        "datos": {
            "fuente": "ERA5 (reanálisis del ECMWF) vía Open-Meteo",
            "coordenadas": [-17.7833, -63.1821],
            "periodo_entrenamiento": ["2025-01-01", "2026-10-31"],
            "periodo_simulacion": [MES_INICIO, "2026-11-30"],
            "validacion_estacion": validacion,
        },
        "rna": {
            "mae_temperatura_c": mae_temp,
            "mae_temperatura_4h_c": mae_por_horizonte[-1],
            "mae_por_horizonte_c": mae_por_horizonte,
            "mae_radiacion_wm2": mae_rad,
            "mae_persistencia_c": mae_base,
            "mejora_vs_persistencia_pct": mejora,
            "capas": list(modelo.modelo.hidden_layer_sizes),
            "iteraciones": int(modelo.modelo.n_iter_),
        },
        "som": {
            "exactitud_entrenamiento_pct": 100 * exactitud,
            "exactitud_prueba_pct": 100 * exactitud_test,
            "error_cuantizacion": som.error_cuantizacion,
            "error_cuantizacion_inicial": som.error_cuantizacion_inicial,
            "etapa_predominante": int(etapa),
            "etapa_nombre": ga["etapa_nombre"],
            "horas_por_cluster": {
                "estrés hídrico": int(np.sum(etapa_hora == 0)),
                "floración": int(np.sum(etapa_hora == 1)),
                "crecimiento normal": int(np.sum(etapa_hora == 2)),
            },
        },
        "hopfield": {
            "tasa_recuperacion_15pct": recuperacion,
            "regla": red.regla,
            "neuronas": red.n,
            "perfiles": perfiles_referencia().tolist(),
        },
        "difusa": {"reglas": 9, "tipo": "Mamdani", "defuzzificacion": "centroide"},
        "genetico": {
            "reduccion_costo_pct": ga["reduccion_costo_pct"],
            "costo_ga_bs": ga["costo_ga"],
            "costo_referencia_bs": ga["costo_referencia"],
            "rendimiento_estimado_ga": ga["rendimiento_estimado_ga"],
            "rendimiento_estimado_referencia": ga["rendimiento_estimado_referencia"],
            "ec_promedio": float(np.mean(ga["ec"])),
            "ec_objetivo": ga["ec_objetivo"],
            "luz_promedio_h": float(np.mean(ga["luz"])),
            "etapa": ga["etapa"],
            "etapa_nombre": ga["etapa_nombre"],
            "kc": ga["kc"],
        },
        "comparacion": {
            "onoff": {k: base[k] for k in claves},
            "onoff_hopfield": {k: base_hop[k] for k in claves},
            "agrotech": {k: agro[k] for k in claves},
            "ahorro_agua_pct": 100 * (base["agua_l"] - agro["agua_l"]) / base["agua_l"],
            "ahorro_energia_pct": 100 * (base["energia_kwh"] - agro["energia_kwh"]) / base["energia_kwh"],
            "ahorro_costo_pct": 100 * (base["costo_total_bs"] - agro["costo_total_bs"]) / base["costo_total_bs"],
            "mejora_rendimiento_pct": 100 * (agro["rendimiento"] - base["rendimiento"]) / base["rendimiento"],
            "mejora_kg_m2_pct": 100 * (agro["kg_m2"] - base["kg_m2"]) / base["kg_m2"],
            "aporte_hopfield": {
                "agua_pct": 100 * (base["agua_l"] - base_hop["agua_l"]) / base["agua_l"],
                "energia_pct": 100 * (base["energia_kwh"] - base_hop["energia_kwh"]) / base["energia_kwh"],
                "costo_pct": 100 * (base["costo_total_bs"] - base_hop["costo_total_bs"]) / base["costo_total_bs"],
                "rendimiento_pct": 100 * (base_hop["rendimiento"] - base["rendimiento"]) / base["rendimiento"],
            },
        },
        "convergencia": convergencia,
        "ventana_simulacion": {"inicio": MES_INICIO, "fin": "2026-11-30", "dias": dias},
        "tiempo_ejecucion_s": time.time() - inicio,
    }
    guardar_json(resultados, RESULTADOS / "resultados.json")

    generar_markdown(resultados)
    imprimir_resumen(resultados)


def generar_markdown(r: dict) -> None:
    c = r["comparacion"]
    filas = [
        ("Consumo de agua (L)", "agua_l", "L"),
        ("Consumo de energía (kWh)", "energia_kwh", "kWh"),
        ("Costo total del mes (Bs)", "costo_total_bs", "Bs"),
        ("Rendimiento simulado (índice)", "rendimiento", "índice"),
        ("Cosecha estimada (kg/m²)", "kg_m2", "kg/m²"),
        ("Tiempo fuera de rango (%)", "tiempo_fuera_rango_pct", "%"),
    ]
    v = r["datos"]["validacion_estacion"].get("temperatura_c", {})
    lineas = [
        "# Resultados de AgroTech",
        "",
        "## Datos y validación",
        "",
        f"- Fuente del clima: {r['datos']['fuente']}, coordenadas "
        f"{r['datos']['coordenadas']}.",
        f"- Periodo de entrenamiento: {r['datos']['periodo_entrenamiento'][0]} a "
        f"{r['datos']['periodo_entrenamiento'][1]}.",
        f"- Periodo simulado: {r['datos']['periodo_simulacion'][0]} a "
        f"{r['datos']['periodo_simulacion'][1]}.",
        f"- Auditoría con la estación SLVR: sesgo {v.get('sesgo', 0):+.2f} °C, "
        f"RMSE {v.get('rmse', 0):.2f} °C.",
        "",
        "## Tabla 6. Metas y resultados por módulo",
        "",
        "| Módulo | Métrica | Meta | Resultado |",
        "|---|---|---|---|",
        f"| RNA | MAE temperatura a 4 h (°C) | ≤ 1.5 | {r['rna']['mae_temperatura_4h_c']:.2f} |",
        f"| RNA | Mejora frente a persistencia (%) | > 0 | {r['rna']['mejora_vs_persistencia_pct']:.1f} |",
        f"| SOM | Exactitud frente a etiquetas (%) | ≥ 85 | {r['som']['exactitud_prueba_pct']:.1f} |",
        f"| SOM | Error de cuantización | decreciente | "
        f"{r['som']['error_cuantizacion']:.3f} (inicial {r['som']['error_cuantizacion_inicial']:.3f}) |",
        f"| Hopfield | Recuperación con 15 % de ruido (%) | ≥ 90 | {r['hopfield']['tasa_recuperacion_15pct']:.1f} |",
        f"| Difusa | Tiempo con humedad en rango óptimo (%) | mayor que ON/OFF | "
        f"{c['agrotech']['tiempo_humedad_optima_pct']:.1f} vs "
        f"{c['onoff']['tiempo_humedad_optima_pct']:.1f} |",
        f"| Genético | Reducción del costo mensual (%) | > 0 | {r['genetico']['reduccion_costo_pct']:.1f} |",
        "",
        "## Tabla 7. Comparación de escenarios",
        "",
        "| Indicador | ON/OFF | ON/OFF + Hopfield | AgroTech |",
        "|---|---|---|---|",
    ]
    for nombre, clave, _ in filas:
        lineas.append(f"| {nombre} | {c['onoff'][clave]:.2f} | "
                      f"{c['onoff_hopfield'][clave]:.2f} | "
                      f"{c['agrotech'][clave]:.2f} |")
    lineas += [
        "",
        f"- Ahorro de agua: **{c['ahorro_agua_pct']:.1f} %**",
        f"- Ahorro de energía: **{c['ahorro_energia_pct']:.1f} %**",
        f"- Ahorro de costo total: **{c['ahorro_costo_pct']:.1f} %**",
        f"- Mejora de rendimiento: **{c['mejora_rendimiento_pct']:.1f} %**",
        f"- Mejora de cosecha: **{c['mejora_kg_m2_pct']:.1f} %**",
        "",
        "## Convergencia del paso de integración",
        "",
        "| Paso (s) | Agua (L) | Energía (kWh) | Rendimiento | Diferencia máx. (%) |",
        "|---|---|---|---|---|",
    ]
    for paso in ("60", "10", "1"):
        d = r["convergencia"][paso]
        lineas.append(f"| {paso} | {d['agua_l']:.2f} | {d['energia_kwh']:.3f} | "
                      f"{d['rendimiento']:.3f} | {d['dif_max_pct']:.4f} |")
    lineas += [
        "",
        f"Etapa del cultivo detectada por el SOM: **{r['som']['etapa_nombre']}**",
        f"Plan del AG: EC promedio {r['genetico']['ec_promedio']:.2f} mS/cm, "
        f"luz {r['genetico']['luz_promedio_h']:.2f} h/día",
        "",
    ]
    (RESULTADOS / "resultados.md").write_text("\n".join(lineas), encoding="utf-8")


def diagnosticar(serie_base: dict, serie_agro: dict, p: Parametros, ga: dict) -> None:
    """Imprime un diagnóstico interno para ajustar el controlador."""
    def estadisticas(serie):
        t = serie["t_int"]
        th = serie["theta"]
        fuera_t = np.mean((t < p.t_opt[0]) | (t > p.t_opt[1])) * 100
        fuera_th = np.mean((th < p.theta_opt[0]) | (th > p.theta_opt[1])) * 100
        horas_luz = np.sum(serie["luz"]) / 60.0
        kwh_fan = p.potencia_ventilador_w / 1000.0 * np.mean(serie["ventilador"]) * len(t) / 60
        kwh_cal = p.potencia_calefactor_w / 1000.0 * np.mean(serie["calefactor"]) * len(t) / 60
        return (f"T[{t.min():.1f},{t.max():.1f}] media {t.mean():.1f} fuera {fuera_t:.0f}% | "
                f"theta[{th.min():.1f},{th.max():.1f}] media {th.mean():.1f} fuera {fuera_th:.0f}% | "
                f"fan {np.mean(serie['ventilador']):.2f} cal {np.mean(serie['calefactor']):.2f} "
                f"luz {horas_luz:.0f} h | kWh fan {kwh_fan:.1f} cal {kwh_cal:.1f}")

    print(f"     [diag] ON/OFF  {estadisticas(serie_base)}")
    print(f"     [diag] AgroTech {estadisticas(serie_agro)}")
    print(f"     [diag] Plan AG: EC {np.mean(ga['ec']):.2f} mS/cm, "
          f"luz {np.mean(ga['luz']):.2f} h/día, costo {ga['costo_ga']:.1f} vs "
          f"ref {ga['costo_referencia']:.1f}, rend {ga['rendimiento_estimado_ga']:.1f} vs "
          f"{ga['rendimiento_estimado_referencia']:.1f}, rad {np.mean(ga['rad_norm']):.2f}")


def imprimir_resumen(r: dict) -> None:
    c = r["comparacion"]
    print("\n===== RESULTADOS =====")
    print(f"RNA  MAE 4 h = {r['rna']['mae_temperatura_4h_c']:.2f} °C "
          f"(mejora {r['rna']['mejora_vs_persistencia_pct']:.1f} % vs persistencia)")
    print(f"SOM  exactitud = {r['som']['exactitud_prueba_pct']:.1f} %")
    print(f"HOP  recuperación = {r['hopfield']['tasa_recuperacion_15pct']:.1f} %")
    print(f"AG   reducción de costo = {r['genetico']['reduccion_costo_pct']:.1f} %")
    print(f"Agua:    {c['onoff']['agua_l']:.1f} -> {c['agrotech']['agua_l']:.1f} L "
          f"({c['ahorro_agua_pct']:.1f} % menos)")
    print(f"Energía: {c['onoff']['energia_kwh']:.1f} -> {c['agrotech']['energia_kwh']:.1f} kWh "
          f"({c['ahorro_energia_pct']:.1f} % menos)")
    print(f"Costo:   {c['onoff']['costo_total_bs']:.1f} -> {c['agrotech']['costo_total_bs']:.1f} Bs "
          f"({c['ahorro_costo_pct']:.1f} % menos)")
    print(f"Rendimiento: {c['onoff']['rendimiento']:.1f} -> {c['agrotech']['rendimiento']:.1f} "
          f"({c['mejora_rendimiento_pct']:.1f} % más)")
    print(f"Cosecha: {c['onoff']['kg_m2']:.2f} -> {c['agrotech']['kg_m2']:.2f} kg/m² "
          f"({c['mejora_kg_m2_pct']:.1f} % más)")
    print(f"Fuera de rango: {c['onoff']['tiempo_fuera_rango_pct']:.1f} % -> "
          f"{c['agrotech']['tiempo_fuera_rango_pct']:.1f} %")
    print(f"Convergencia (1 s vs 60 s): "
          f"{r['convergencia']['1']['dif_max_pct']:.4f} %")
    print(f"Tiempo total: {r['tiempo_ejecucion_s']:.1f} s")


if __name__ == "__main__":
    main()
