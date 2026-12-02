/*!
 * validar_motor.js — Comprueba que el motor del panel reproduce el
 * simulador de Python.
 *
 * Compara cuatro cosas contra ``referencia.json``:
 *   1. la simulación completa de 30 días sin ruido,
 *   2. el mismo mes con otros umbrales, bandas y costos (laboratorio),
 *   3. la superficie del controlador difuso en 60 puntos,
 *   4. el limpiador de Hopfield sobre 300 lecturas.
 *
 * Uso: node panel/validar_motor.js [--detalle]
 * Sale con código 1 si alguna diferencia supera la tolerancia.
 */
"use strict";

const fs = require("fs");
const path = require("path");

const Motor = require("./motor.js");

const TOLERANCIAS = {
  nucleo: 1e-6,
  difusa: 1e-9,
  limpiador: 1e-9,
  real_rel_pct: 0.5,
};

const CLAVES_NUCLEO = [
  "agua_l", "agua_drenada_l", "et_total_mm", "vpd_medio_kpa",
  "energia_kwh", "costo_agua_bs", "costo_energia_bs",
  "costo_nutrientes_bs", "costo_total_bs", "rendimiento",
  "kg_m2", "tiempo_fuera_rango_pct", "tiempo_humedad_optima_pct",
];

function cargar(nombre) {
  return JSON.parse(
    fs.readFileSync(path.join(__dirname, nombre), "utf8"),
  );
}

function prepararDatos(crudo) {
  return {
    meta: crudo.meta,
    clima: {
      t: Float64Array.from(crudo.clima.t),
      rad: Float64Array.from(crudo.clima.rad),
      hr: Float64Array.from(crudo.clima.hr),
      viento: Float64Array.from(crudo.clima.viento),
    },
    pronostico: {
      t: Float64Array.from(crudo.pronostico.t),
      rad: Float64Array.from(crudo.pronostico.rad),
    },
    etapa: Uint8Array.from(crudo.etapa),
    plan: { ec: crudo.plan.ec, luz: crudo.plan.luz },
    difusa: {
      malla_h: crudo.difusa.malla_h,
      malla_t: crudo.difusa.malla_t,
      agua: Motor.b64Float64(crudo.difusa.agua),
      ventilador: Motor.b64Float64(crudo.difusa.ventilador),
    },
    hopfield: {
      pesos: Motor.b64Float64(crudo.hopfield.pesos),
      codigos_theta: Motor.b64Int8(crudo.hopfield.codigos_theta),
      codigos_ph: Motor.b64Int8(crudo.hopfield.codigos_ph),
    },
    ruido: Motor.decodificarRuido(crudo.ruido),
  };
}

function pctDiff(obtenido, esperado) {
  return esperado !== 0 ? (100.0 * Math.abs(obtenido - esperado)) / Math.abs(esperado) : Math.abs(obtenido);
}

function main() {
  const datos = prepararDatos(cargar("datos_motor.json"));
  const referencia = cargar("referencia.json");

  const simulacion = Motor.ejecutarComparacion(datos, {
    dias: datos.meta.dias,
    usarHopfield: false,
    escalaRuido: 0,
  });

  const reproduccion = Motor.ejecutarComparacion(datos, {
    dias: datos.meta.dias,
    usarHopfield: true,
    escalaRuido: 1,
  });
  const diferenciasReal = {
    onoff_agua_abs: Math.abs(reproduccion.onoff.totales.agua_l
      - referencia.real.onoff.agua_l),
    onoff_costo_abs: Math.abs(reproduccion.onoff.totales.costo_total_bs
      - referencia.real.onoff.costo_total_bs),
    agro_agua_pct: pctDiff(reproduccion.agro.totales.agua_l,
      referencia.real.agrotech.agua_l),
    agro_costo_pct: pctDiff(reproduccion.agro.totales.costo_total_bs,
      referencia.real.agrotech.costo_total_bs),
  };

  const diferencias = { nucleo: {}, alternativa: {}, difusa: 0, limpiador: 0 };

  for (const controlador of ["onoff", "agro"]) {
    for (const clave of CLAVES_NUCLEO) {
      const esperado = referencia.core[controlador][clave];
      const obtenido = simulacion[controlador].totales[clave];
      diferencias.nucleo[`${controlador}.${clave}`] =
        Math.abs(esperado - obtenido);
    }
  }

  const alternativa = Motor.ejecutarComparacion(datos, {
    dias: datos.meta.dias,
    usarHopfield: false,
    escalaRuido: 0,
    horasLuz: 4,
    ecFijo: 2,
    tarifa: 1.2,
    precioAgua: 0.005,
    tOpt: [20, 28],
    thetaOpt: [60, 78],
  });
  for (const controlador of ["onoff", "agro"]) {
    for (const clave of CLAVES_NUCLEO) {
      const esperado = referencia.alternativa[controlador][clave];
      const obtenido = alternativa[controlador].totales[clave];
      diferencias.alternativa[`${controlador}.${clave}`] =
        Math.abs(esperado - obtenido);
    }
  }

  const difuso = new Motor.ControladorDifuso(datos.difusa);
  referencia.difusa.puntos.forEach((punto, i) => {
    const [agua, ventilador] = difuso.calcular(punto[0], punto[1]);
    diferencias.difusa = Math.max(
      diferencias.difusa,
      Math.abs(agua - referencia.difusa.agua[i]),
      Math.abs(ventilador - referencia.difusa.ventilador[i]),
    );
  });

  const limpiador = new Motor.LimpiadorLecturas(datos.hopfield, 5);
  referencia.limpiador.entradas.forEach((entrada, i) => {
    const [theta, ph] = limpiador.llamar(entrada[0], entrada[1]);
    diferencias.limpiador = Math.max(
      diferencias.limpiador,
      Math.abs(theta - referencia.limpiador.salidas[i][0]),
      Math.abs(ph - referencia.limpiador.salidas[i][1]),
    );
  });

  const maxNucleo = Math.max(...Object.values(diferencias.nucleo));
  const maxAlternativa = Math.max(...Object.values(diferencias.alternativa));
  const maxRealPct = Math.max(diferenciasReal.agro_agua_pct, diferenciasReal.agro_costo_pct);
  const ok = maxNucleo <= TOLERANCIAS.nucleo
    && maxAlternativa <= TOLERANCIAS.nucleo
    && diferencias.difusa <= TOLERANCIAS.difusa
    && diferencias.limpiador <= TOLERANCIAS.limpiador
    && diferenciasReal.onoff_agua_abs <= 1e-2
    && diferenciasReal.onoff_costo_abs <= 1e-2
    && maxRealPct <= TOLERANCIAS.real_rel_pct;

  const salida = {
    ok,
    tolerancias: TOLERANCIAS,
    maximos: {
      nucleo: maxNucleo,
      alternativa: maxAlternativa,
      difusa: diferencias.difusa,
      limpiador: diferencias.limpiador,
      real_pct: maxRealPct,
    },
    peor_caso: Object.entries(diferencias.nucleo)
      .sort((a, b) => b[1] - a[1])[0],
    reproduccion_real: {
      agua_onoff: reproduccion.onoff.totales.agua_l,
      agua_agro: reproduccion.agro.totales.agua_l,
      costo_agro: reproduccion.agro.totales.costo_total_bs,
      esperado_agua_onoff: referencia.real.onoff.agua_l,
      esperado_costo_agro: referencia.real.agrotech.costo_total_bs,
    },
    agua_agro: simulacion.agro.totales.agua_l,
    costo_agro: simulacion.agro.totales.costo_total_bs,
  };

  process.stdout.write(`${JSON.stringify(salida)}\n`);
  if (!ok) process.exit(1);
}

main();
