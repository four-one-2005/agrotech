"""Ensambla ``panel_agrotech.html``: un único archivo autónomo.

Antes de construir, ejecuta ``validar_motor.js`` y aborta si el motor
JavaScript no reproduce el simulador de Python. La diferencia medida se
incrusta en el pie del panel, de modo que la cifra que se muestra al
público es la que realmente se comprobó al generar el archivo.

Uso:
    python panel/generar_panel.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PANEL = Path(__file__).resolve().parent
RAIZ = PANEL.parent
PLANTILLA = PANEL / "plantilla.html"
SALIDA = PANEL / "panel_agrotech.html"
DATOS = PANEL / "datos_motor.json"
VALIDADOR = PANEL / "validar_motor.js"


def leer(nombre: str) -> str:
    return (PANEL / nombre).read_text(encoding="utf-8")


def validar() -> dict:
    """Ejecuta la validación numérica y devuelve su reporte."""
    if not DATOS.exists():
        raise SystemExit(
            "Falta panel/datos_motor.json. Ejecuta 'python panel/construir_datos.py'.")
    proceso = subprocess.run(
        ["node", str(VALIDADOR)], cwd=str(RAIZ),
        capture_output=True, text=True, check=False)
    if proceso.returncode != 0:
        detalle = (proceso.stderr or proceso.stdout).strip()
        raise SystemExit(f"La validación del motor falló:\n{detalle}")
    return json.loads(proceso.stdout.strip().splitlines()[-1])


def describir(reporte: dict) -> str:
    """Texto honesto con las diferencias realmente medidas."""
    maximos = reporte["maximos"]

    def cifra(valor: float) -> str:
        if valor == 0:
            return "0 (exacto)"
        return f"{valor:.2e}".replace(".", ",")

    def numero(valor: float) -> str:
        return f"{valor:.2f}".replace(".", ",")

    nucleo = maximos["nucleo"]
    esp_agua = numero(reporte["reproduccion_real"]["esperado_agua_onoff"])
    esp_costo = numero(reporte["reproduccion_real"]["esperado_costo_agro"])
    return (
        "traducción fiel de simulador.py (balance térmico + FAO-56), difusa.py y hopfield.py validada "
        f"contra Python: diferencia máxima de {cifra(nucleo)} en los 26 "
        f"totales del escenario documentado y de "
        f"{cifra(maximos['alternativa'])} en los 26 del escenario "
        f"alternativo (otros umbrales, bandas y costos), "
        f"{cifra(maximos['difusa'])} en la superficie difusa y "
        f"{cifra(maximos['limpiador'])} en el limpiador de Hopfield. "
        f"Reproducción de la corrida documentada: "
        f"{numero(reporte['reproduccion_real']['agua_onoff'])} L de agua y "
        f"{numero(reporte['reproduccion_real']['costo_agro'])} Bs de costo, "
        f"frente a {esp_agua} L y {esp_costo} Bs del documento."
    )


def main() -> None:
    reporte = validar()
    if not reporte.get("ok"):
        raise SystemExit("La validación del motor no es satisfactoria.")

    plantilla = PLANTILLA.read_text(encoding="utf-8")
    reemplazos = {
        "/*__CSS__*/": leer("estilos.css"),
        "/*__MOTOR__*/": leer("motor.js"),
        "/*__UI__*/": leer("ui.js"),
        "/*__DATOS__*/": DATOS.read_text(encoding="utf-8"),
        "__VALIDACION__": describir(reporte),
    }
    for marca, contenido in reemplazos.items():
        if marca not in plantilla:
            raise SystemExit(f"La plantilla no contiene la marca {marca}.")
        plantilla = plantilla.replace(marca, contenido)

    if "__VALIDACION__" in plantilla or "/*__" in plantilla:
        raise SystemExit("Quedaron marcas sin reemplazar en la plantilla.")

    SALIDA.write_text(plantilla, encoding="utf-8")
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"Panel generado: {SALIDA}")
    print(f"  tamaño = {SALIDA.stat().st_size / 1024 / 1024:.2f} MB | {fecha}")
    print(f"  validación: {reporte['maximos']}")


if __name__ == "__main__":
    main()
