/*!
 * ui.js — Interfaz del panel de AgroTech.
 *
 * Se apoya en motor.js (window.AgroTech) y en los datos embebidos
 * (window.__DATOS__). No usa librerías externas.
 */
(function () {
  "use strict";

  const M = window.AgroTech;
  const CRUDO = window.__DATOS__;

  const $ = (selector, raiz) => (raiz || document).querySelector(selector);
  const $$ = (selector, raiz) => Array.from((raiz || document).querySelectorAll(selector));

  const formato = new Intl.NumberFormat("es-BO", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });

  const formatoFino = new Intl.NumberFormat("es-BO", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

  const formatoEntero = new Intl.NumberFormat("es-BO", {
    maximumFractionDigits: 0,
  });

  const entero = (valor) => formatoEntero.format(valor);

  const numero = (valor, decimales) => (decimales === 2
    ? formatoFino.format(valor)
    : formato.format(valor));

  const numeroFino = (valor) => formatoFino.format(valor);

  const limitar = (valor, minimo, maximo) => Math.min(Math.max(valor, minimo), maximo);

  /* ------------------------------------------------------------------ */
  /* Datos                                                              */
  /* ------------------------------------------------------------------ */

  function decodificarDatos() {
    return {
      meta: CRUDO.meta,
      clima: {
        t: Float64Array.from(CRUDO.clima.t),
        rad: Float64Array.from(CRUDO.clima.rad),
        hr: Float64Array.from(CRUDO.clima.hr),
        viento: Float64Array.from(CRUDO.clima.viento),
      },
      pronostico: {
        t: Float64Array.from(CRUDO.pronostico.t),
        rad: Float64Array.from(CRUDO.pronostico.rad),
      },
      etapa: Uint8Array.from(CRUDO.etapa),
      plan: { ec: CRUDO.plan.ec, luz: CRUDO.plan.luz },
      difusa: {
        malla_h: CRUDO.difusa.malla_h,
        malla_t: CRUDO.difusa.malla_t,
        agua: M.b64Float64(CRUDO.difusa.agua),
        ventilador: M.b64Float64(CRUDO.difusa.ventilador),
      },
      hopfield: {
        pesos: M.b64Float64(CRUDO.hopfield.pesos),
        codigos_theta: M.b64Int8(CRUDO.hopfield.codigos_theta),
        codigos_ph: M.b64Int8(CRUDO.hopfield.codigos_ph),
      },
      ruido: M.decodificarRuido(CRUDO.ruido),
    };
  }

  function decodificarReplay(crudo) {
    const serie = { m: crudo.m, n: crudo.n };
    for (const campo of M.CAMPOS_SERIE) serie[campo] = M.b64Float32(crudo[campo]);
    return serie;
  }

  /* ------------------------------------------------------------------ */
  /* Estado                                                             */
  /* ------------------------------------------------------------------ */

  const datos = decodificarDatos();
  const seriesReales = {
    onoff: decodificarReplay(CRUDO.replay.onoff),
    agro: decodificarReplay(CRUDO.replay.agro),
  };

  const estado = {
    modo: "real",
    dia: datos.meta.dias,
    dias: datos.meta.dias,
    reproduciendo: false,
    velocidad: 1,
    actual: seriesReales,
    ocupado: false,
    pendiente: false,
  };

  const bitacora = [];
  const paneles = {};

  const INDICADORES = [
    { clave: "agua", etiqueta: "agua", favorableNegativo: true, campo: "agua_l", unidad: "L" },
    { clave: "energia", etiqueta: "energía", favorableNegativo: true, campo: "energia_kwh", unidad: "kWh" },
    { clave: "costo", etiqueta: "costo", favorableNegativo: true, campo: "costo_bs", unidad: "Bs" },
    { clave: "rendimiento", etiqueta: "rendimiento", favorableNegativo: false, campo: "rendimiento", unidad: "%" },
    { clave: "fuera", etiqueta: "fuera de rango", favorableNegativo: true, campo: "fuera_pct", unidad: "%" },
  ];

  /* ------------------------------------------------------------------ */
  /* Construcción de las tarjetas                                       */
  /* ------------------------------------------------------------------ */

  const DEFECTOS = {
    onoff: {
      titulo: "Reglas fijas",
      subtitulo: "Control convencional con histéresis y muestreo cada 10 min",
      etiqueta: "ON/OFF",
    },
    agro: {
      titulo: "AgroTech",
      subtitulo: "Difuso + RNA + SOM + Hopfield + algoritmo genético",
      etiqueta: "Cinco técnicas",
    },
  };

  function crearPanel(clave) {
    const plantilla = $("#tpl-panel");
    const nodo = plantilla.content.firstElementChild.cloneNode(true);
    nodo.dataset.control = clave;
    nodo.id = `panel-${clave}`;

    $("#rejilla").appendChild(nodo);

    const def = DEFECTOS[clave];
    $("[data-campo='titulo']", nodo).textContent = def.titulo;
    $("[data-campo='subtitulo']", nodo).textContent = def.subtitulo;
    $("[data-campo='etiqueta']", nodo).textContent = def.etiqueta;

    const panel = {
      nodo,
      subtitulo: $("[data-campo='subtitulo']", nodo),
      subtituloBase: def.subtitulo,
      temp: $("[data-campo='temp']", nodo),
      hum: $("[data-campo='hum']", nodo),
      ph: $("[data-campo='ph']", nodo),
      ec: $("[data-campo='ec']", nodo),
      agua: $("[data-campo='agua']", nodo),
      energia: $("[data-campo='energia']", nodo),
      costo: $("[data-campo='costo']", nodo),
      rendimiento: $("[data-campo='rendimiento']", nodo),
      fuera: $("[data-campo='fuera']", nodo),
      rellenoTemp: $("[data-lectura='temp'] .relleno", nodo),
      rellenoHum: $("[data-lectura='hum'] .relleno", nodo),
      bandaTemp: $("[data-campo='banda-temp']", nodo),
      bandaHum: $("[data-campo='banda-hum']", nodo),
      actuadores: $$(".actuadores li", nodo),
      sol: $(".sol", nodo),
      tinte: $(".tinte", nodo),
      plantas: $(".plantas", nodo),
      ultimo: {},
    };
    return panel;
  }

  /* ------------------------------------------------------------------ */
  /* Muestreo y formato                                                 */
  /* ------------------------------------------------------------------ */

  function muestra(serie, dia, dias) {
    const posicion = limitar(dia / dias, 0, 1) * (serie.m - 1);
    const bajo = Math.floor(posicion);
    const alto = Math.min(bajo + 1, serie.m - 1);
    const mezcla = posicion - bajo;
    const salida = {};
    for (const campo of M.CAMPOS_SERIE) {
      salida[campo] = serie[campo][bajo] * (1 - mezcla) + serie[campo][alto] * mezcla;
    }
    salida.rendimiento = salida.potencial > 1e-9
      ? (100 * salida.crecimiento) / salida.potencial
      : 0;
    salida.kg_m2 = salida.crecimiento / M.PARAMETROS.fraccion_seca / 1000;
    return salida;
  }

  function claseTermica(valor, rango) {
    if (valor >= rango[0] && valor <= rango[1]) return "valor-ok";
    const margen = 3;
    if (valor >= rango[0] - margen && valor <= rango[1] + margen) return "valor-alerta";
    return "valor-mal";
  }

  function claseHidrica(valor, rango) {
    if (valor >= rango[0] && valor <= rango[1]) return "valor-ok";
    const margen = 6;
    if (valor >= rango[0] - margen && valor <= rango[1] + margen) return "valor-alerta";
    return "valor-mal";
  }

  function escribir(elemento, texto) {
    if (elemento.textContent !== texto) elemento.textContent = texto;
  }

  /* ------------------------------------------------------------------ */
  /* Dibujo                                                            */
  /* ------------------------------------------------------------------ */

  function dibujarEscena(panel, valores, dia) {
    const hora = ((dia % 1) * 24 + 24) % 24;
    const esDia = hora >= 6 && hora <= 18;
    const opacidadSol = esDia ? "1" : "0";
    if (panel.ultimo.sol !== opacidadSol) {
      panel.sol.setAttribute("opacity", opacidadSol);
      panel.ultimo.sol = opacidadSol;
    }
    if (esDia) {
      const avance = (hora - 6) / 12;
      const cx = (40 + 240 * avance).toFixed(1);
      const cy = (112 - 78 * Math.sin(Math.PI * avance)).toFixed(1);
      panel.sol.setAttribute("cx", cx);
      panel.sol.setAttribute("cy", cy);
    }

    const calor = limitar((valores.t_int - 29) / 6, 0, 1);
    const frio = limitar((19 - valores.t_int) / 6, 0, 1);
    let relleno = "#0b1a2a";
    let opacidad = esDia ? 0 : 0.28;
    if (calor > 0.02) {
      relleno = "#f97316";
      opacidad = 0.22 * calor;
    } else if (frio > 0.02) {
      relleno = "#3b82f6";
      opacidad = 0.16 * frio;
    }
    const claveTinte = `${relleno}|${opacidad.toFixed(3)}`;
    if (panel.ultimo.tinte !== claveTinte) {
      panel.tinte.setAttribute("fill", relleno);
      panel.tinte.setAttribute("opacity", opacidad.toFixed(3));
      panel.ultimo.tinte = claveTinte;
    }

    const escala = (0.55 + 0.8 * limitar(valores.crecimiento / 120, 0, 1)).toFixed(3);
    if (panel.ultimo.plantas !== escala) {
      panel.plantas.setAttribute(
        "transform", `translate(0 126) scale(1 ${escala}) translate(0 -126)`);
      panel.ultimo.plantas = escala;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Render                                                            */
  /* ------------------------------------------------------------------ */

  function actualizarPanel(clave, panel, valores, dia) {
    const rangoT = parametrosActuales.tOpt;
    const rangoH = parametrosActuales.thetaOpt;

    escribir(panel.temp, `${numero(valores.t_int)} °C`);
    panel.temp.className = claseTermica(valores.t_int, rangoT);

    escribir(panel.hum, `${numero(valores.theta)} %`);
    panel.hum.className = claseHidrica(valores.theta, rangoH);

    escribir(panel.ph, numero(valores.ph, 2));
    escribir(panel.ec, numero(valores.ec, 2));

    const anchoT = limitar((valores.t_int - 10) / 30, 0, 1) * 100;
    const anchoH = limitar(valores.theta / 100, 0, 1) * 100;
    panel.rellenoTemp.style.width = `${anchoT.toFixed(2)}%`;
    panel.rellenoHum.style.width = `${anchoH.toFixed(2)}%`;

    const colorTemp = valores.t_int < rangoT[0] || valores.t_int > rangoT[1]
      ? (valores.t_int > rangoT[1] + 3 || valores.t_int < rangoT[0] - 3 ? "var(--rojo)" : "var(--ambar)")
      : "var(--azul)";
    if (panel.ultimo.colorTemp !== colorTemp) {
      panel.rellenoTemp.style.background = colorTemp;
      panel.ultimo.colorTemp = colorTemp;
    }
    const colorHum = valores.theta < rangoH[0] || valores.theta > rangoH[1]
      ? "var(--ambar)"
      : "var(--azul)";
    if (panel.ultimo.colorHum !== colorHum) {
      panel.rellenoHum.style.background = colorHum;
      panel.ultimo.colorHum = colorHum;
    }

    escribir(panel.agua, `${valores.agua_l >= 1000 ? entero(valores.agua_l) : numero(valores.agua_l)} L`);
    escribir(panel.energia, `${numero(valores.energia_kwh)} kWh`);
    escribir(panel.costo, `${numero(valores.costo_bs)} Bs`);
    escribir(panel.rendimiento, `${numero(valores.rendimiento)} %`);
    panel.rendimiento.title = `Cosecha estimada: ${numero(valores.kg_m2, 2)} kg/m²`;
    escribir(panel.fuera, `${numero(valores.fuera_pct)} %`);

    for (const elemento of panel.actuadores) {
      const nivel = limitar(valores[elemento.dataset.act] || 0, 0, 1);
      elemento.style.setProperty("--nivel", nivel.toFixed(3));
      elemento.classList.toggle("activo", nivel > 0.03);
    }

    if (clave === "agro") {
      const indice = Math.min(
        Math.floor(dia * 24), datos.etapa.length - 1);
      const etapa = M.ETAPAS[datos.etapa[indice]] || "sin clasificar";
      const texto = `Etapa del cultivo: ${etapa}`;
      if (panel.ultimo.etapa !== texto) {
        panel.subtitulo.textContent = texto;
        panel.ultimo.etapa = texto;
      }
    }

    dibujarEscena(panel, valores, dia);
  }

  function actualizarDeltas(a, b, dia) {
    for (const indicador of INDICADORES) {
      const contenedor = $(`[data-delta='${indicador.clave}']`);
      const salida = $("strong", contenedor);
      const referencia = a[indicador.campo];
      const valor = referencia > 1e-9
        ? (100 * (b[indicador.campo] - referencia)) / referencia
        : NaN;

      if (!Number.isFinite(valor)) {
        escribir(salida, "—");
        contenedor.className = "delta neutro";
        contenedor.removeAttribute("title");
        continue;
      }

      const magnitud = Math.abs(valor);
      const texto = magnitud < 0.05
        ? "0,0 %"
        : `${valor > 0 ? "+" : "−"}${numero(magnitud)} %`;
      escribir(salida, texto);

      const favorable = indicador.favorableNegativo ? valor < 0 : valor > 0;
      contenedor.className = `delta ${magnitud < 0.05 ? "neutro" : (favorable ? "bien" : "mal")}`;
      contenedor.title = `${numero(referencia)} ${indicador.unidad} → `
        + `${numero(b[indicador.campo])} ${indicador.unidad}`;
    }

    const leyenda = $("#leyenda-deltas");
    escribir(leyenda, `Al día ${numero(dia)} · AgroTech frente al control convencional`);
  }

  function actualizarReloj() {
    const salida = $("#dia-actual");
    escribir(salida, `Día ${numero(estado.dia)}`);
    const linea = $("#linea-tiempo");
    if (document.activeElement !== linea) linea.value = estado.dia.toFixed(2);
  }

  /* ------------------------------------------------------------------ */
  /* Serie del mes                                                      */
  /* ------------------------------------------------------------------ */

  const GRAFICOS = {
    theta: {
      titulo: "Humedad del sustrato",
      minimo: 0,
      maximo: 100,
      banda: () => parametrosActuales.thetaOpt,
    },
    t_int: {
      titulo: "Temperatura interna",
      minimo: 10,
      maximo: 45,
      banda: () => parametrosActuales.tOpt,
    },
    vpd: {
      titulo: "Déficit de presión de vapor (VPD, kPa)",
      minimo: 0,
      maximo: 3.6,
      banda: () => [0.4, 1.4],
      decimales: 1,
    },
    costo_bs: {
      titulo: "Costo acumulado",
      minimo: 0,
      maximo: null,
      banda: null,
    },
  };

  let variableGrafico = "theta";
  let colores = null;

  function refrescarColores() {
    const estilos = getComputedStyle(document.body);
    const leer = (nombre) => estilos.getPropertyValue(nombre).trim();
    colores = {
      tinta: leer("--tinta"),
      tenue: leer("--tenue"),
      linea: leer("--linea"),
      verde: leer("--verde"),
      ambar: leer("--ambar"),
      fondo: leer("--tarjeta"),
    };
  }

  function dibujarGrafico() {
    const lienzo = $("#lienzo");
    if (!lienzo || !estado.actual || !colores) return;
    const caja = lienzo.parentElement;
    const anchoCss = caja.clientWidth;
    const altoCss = caja.clientHeight;
    if (!anchoCss || !altoCss) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const anchoReal = Math.round(anchoCss * dpr);
    const altoReal = Math.round(altoCss * dpr);
    if (lienzo.width !== anchoReal || lienzo.height !== altoReal) {
      lienzo.width = anchoReal;
      lienzo.height = altoReal;
    }

    const ctx = lienzo.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, anchoCss, altoCss);

    const config = GRAFICOS[variableGrafico];
    const serieA = estado.actual.onoff;
    const serieB = estado.actual.agro;
    const n = Math.min(serieA.m, serieB.m);
    if (n < 2) return;

    const margen = { izq: 46, der: 26, arriba: 10, abajo: 20 };
    const ancho = anchoCss - margen.izq - margen.der;
    const alto = altoCss - margen.arriba - margen.abajo;

    let maximo = config.maximo;
    if (maximo === null) {
      maximo = 0;
      const paso = Math.max(1, Math.floor(n / 500));
      for (const serie of [serieA, serieB]) {
        const valores = serie[variableGrafico];
        for (let i = 0; i < n; i += paso) {
          if (valores[i] > maximo) maximo = valores[i];
        }
        if (valores[n - 1] > maximo) maximo = valores[n - 1];
      }
      maximo = maximo > 0 ? maximo * 1.08 : 1;
    }

    const x = (indice) => margen.izq + (indice / (n - 1)) * ancho;
    const y = (valor) => margen.arriba + alto
      - ((valor - config.minimo) / (maximo - config.minimo)) * alto;

    ctx.font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.textBaseline = "middle";

    /* Rejilla horizontal y etiquetas del eje Y. */
    ctx.strokeStyle = colores.linea;
    ctx.lineWidth = 1;
    ctx.fillStyle = colores.tenue;
    ctx.textAlign = "right";
    for (let k = 0; k <= 4; k += 1) {
      const valor = config.minimo + ((maximo - config.minimo) * k) / 4;
      const fila = Math.round(y(valor)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(margen.izq, fila);
      ctx.lineTo(margen.izq + ancho, fila);
      ctx.globalAlpha = k === 0 ? 0.9 : 0.5;
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillText(config.decimales ? numero(valor) : entero(valor), margen.izq - 7, fila);
    }

    /* Banda óptima. */
    if (config.banda) {
      const [bajo, altoBanda] = config.banda();
      ctx.fillStyle = colores.verde;
      ctx.globalAlpha = 0.1;
      ctx.fillRect(
        margen.izq, y(Math.min(altoBanda, maximo)), ancho,
        Math.max(1, y(Math.max(bajo, config.minimo)) - y(Math.min(altoBanda, maximo))),
      );
      ctx.globalAlpha = 1;
    }

    /* Series. */
    const paso = Math.max(1, Math.floor(n / 620));
    const trazar = (serie, color, grosor) => {
      const valores = serie[variableGrafico];
      ctx.beginPath();
      for (let i = 0; i < n; i += paso) {
        const px = x(i);
        const py = y(valores[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.lineTo(x(n - 1), y(valores[n - 1]));
      ctx.strokeStyle = color;
      ctx.lineWidth = grosor;
      ctx.lineJoin = "round";
      ctx.stroke();
    };
    trazar(serieA, colores.ambar, 1.4);
    trazar(serieB, colores.verde, 1.8);

    /* Día actual. */
    const posicion = margen.izq + (estado.dia / estado.dias) * ancho;
    ctx.save();
    ctx.strokeStyle = colores.tinta;
    ctx.globalAlpha = 0.55;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(posicion, margen.arriba);
    ctx.lineTo(posicion, margen.arriba + alto);
    ctx.stroke();
    ctx.restore();

    for (const [serie, color] of [[serieA, colores.ambar], [serieB, colores.verde]]) {
      const valores = serie[variableGrafico];
      const indice = limitar(Math.round((estado.dia / estado.dias) * (n - 1)), 0, n - 1);
      ctx.beginPath();
      ctx.arc(x(indice), y(valores[indice]), 3.2, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = colores.fondo;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    /* Etiquetas del eje X. */
    ctx.fillStyle = colores.tenue;
    const divisiones = estado.dias >= 3 ? 3 : Math.max(1, estado.dias - 1);
    for (let k = 0; k <= divisiones; k += 1) {
      const dia = (estado.dias * k) / divisiones;
      ctx.textAlign = k === 0 ? "left" : k === divisiones ? "right" : "center";
      ctx.fillText(`Día ${entero(dia)}`, x((n - 1) * (k / divisiones)), altoCss - 6);
    }

    const titulo = `${config.titulo} · serie mensual de los dos invernaderos`;
    lienzo.setAttribute("aria-label", titulo);
    escribir($("#titulo-grafico"), config.titulo);
  }

  function render() {
    if (!estado.actual) return;
    const a = muestra(estado.actual.onoff, estado.dia, estado.dias);
    const b = muestra(estado.actual.agro, estado.dia, estado.dias);
    actualizarPanel("onoff", paneles.onoff, a, estado.dia);
    actualizarPanel("agro", paneles.agro, b, estado.dia);
    actualizarDeltas(a, b, estado.dia);
    actualizarReloj();
    dibujarGrafico();
  }

  /* ------------------------------------------------------------------ */
  /* Reproducción                                                       */
  /* ------------------------------------------------------------------ */

  let anterior = null;

  function bucle(tiempo) {
    if (anterior === null) anterior = tiempo;
    const delta = Math.min((tiempo - anterior) / 1000, 0.25);
    anterior = tiempo;

    if (estado.reproduciendo) {
      estado.dia += delta * 0.5 * estado.velocidad;
      if (estado.dia >= estado.dias) {
        estado.dia = estado.dias;
        pausar();
      }
      render();
    }
    requestAnimationFrame(bucle);
  }

  function iconoPlay(reproduciendo) {
    $("#icono-play").textContent = reproduciendo ? "❚❚" : "▶";
    $("#btn-play").setAttribute("aria-label", reproduciendo ? "Pausar" : "Reproducir");
  }

  function pausar() {
    estado.reproduciendo = false;
    iconoPlay(false);
  }

  function alternarReproduccion() {
    if (estado.reproduciendo) {
      pausar();
      return;
    }
    if (estado.dia >= estado.dias - 1e-6) estado.dia = 0;
    estado.reproduciendo = true;
    iconoPlay(true);
    render();
  }

  function reiniciar() {
    pausar();
    estado.dia = 0;
    render();
  }

  /* ------------------------------------------------------------------ */
  /* Bandas de referencia                                               */
  /* ------------------------------------------------------------------ */

  let parametrosActuales = {
    tOpt: M.PARAMETROS.t_opt.slice(),
    thetaOpt: M.PARAMETROS.theta_opt.slice(),
  };

  function actualizarBandas(opciones) {
    if (opciones) {
      parametrosActuales = {
        tOpt: opciones.tOpt || M.PARAMETROS.t_opt.slice(),
        thetaOpt: opciones.thetaOpt || M.PARAMETROS.theta_opt.slice(),
      };
    }
    const { tOpt, thetaOpt } = parametrosActuales;

    for (const clave of ["onoff", "agro"]) {
      const panel = paneles[clave];
      panel.bandaTemp.style.left = `${(((tOpt[0] - 10) / 30) * 100).toFixed(2)}%`;
      panel.bandaTemp.style.width = `${(((tOpt[1] - tOpt[0]) / 30) * 100).toFixed(2)}%`;
      panel.bandaHum.style.left = `${thetaOpt[0].toFixed(2)}%`;
      panel.bandaHum.style.width = `${(thetaOpt[1] - thetaOpt[0]).toFixed(2)}%`;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Laboratorio                                                        */
  /* ------------------------------------------------------------------ */

  function leerOpciones() {
    const tMin = Number($("#in-tmin").value);
    const tMax = Number($("#in-tmax").value);
    const hMin = Number($("#in-hmin").value);
    const hMax = Number($("#in-hmax").value);
    return {
      dias: Number($("#in-dias").value),
      umbralRiego: Number($("#in-umbral").value),
      tOpt: [Math.min(tMin, tMax - 3), Math.max(tMax, tMin + 3)],
      thetaOpt: [Math.min(hMin, hMax - 6), Math.max(hMax, hMin + 6)],
      tarifa: Number($("#in-tarifa").value),
      precioAgua: Number($("#in-agua").value),
      horasLuz: Number($("#in-luz").value),
      ecFijo: Number($("#in-ec").value),
      escalaRuido: Number($("#in-ruido").value),
      usarHopfield: $("#in-hopfield").checked,
    };
  }

  function actualizarSalidas() {
    const opciones = leerOpciones();
    $("#out-dias").value = opciones.dias;
    $("#out-umbral").value = `${opciones.umbralRiego} %`;
    $("#out-temperatura").value = `${numero(opciones.tOpt[0])}–${numero(opciones.tOpt[1])} °C`;
    $("#out-humedad").value = `${numero(opciones.thetaOpt[0])}–${numero(opciones.thetaOpt[1])} %`;
    $("#out-tarifa").value = `${numeroFino(opciones.tarifa)} Bs/kWh`;
    $("#out-agua").value = `${opciones.precioAgua.toFixed(4).replace(".", ",")} Bs/L`;
    $("#out-luz").value = `${numero(opciones.horasLuz)} h`;
    $("#out-ec").value = `${numeroFino(opciones.ecFijo)} mS/cm`;
    $("#out-ruido").value = opciones.escalaRuido === 0
      ? "sin ruido"
      : `×${Number.isInteger(opciones.escalaRuido) ? entero(opciones.escalaRuido) : numero(opciones.escalaRuido)}`;
    return opciones;
  }

  function ajustarBandas() {
    const tMin = Number($("#in-tmin").value);
    const tMax = Number($("#in-tmax").value);
    if (tMax - tMin < 3) {
      if (document.activeElement === $("#in-tmin")) {
        $("#in-tmax").value = String(tMin + 3);
      } else {
        $("#in-tmin").value = String(tMax - 3);
      }
    }
    const hMin = Number($("#in-hmin").value);
    const hMax = Number($("#in-hmax").value);
    if (hMax - hMin < 6) {
      if (document.activeElement === $("#in-hmin")) {
        $("#in-hmax").value = String(hMin + 6);
      } else {
        $("#in-hmin").value = String(hMax - 6);
      }
    }
  }

  function actualizarInsignia() {
    const insignia = $("#insignia-modo");
    const nota = $("#nota-modo");
    if (estado.modo === "real") {
      insignia.textContent = "Clima real · documentada";
      insignia.className = "insignia insignia-real";
      nota.textContent = "Noviembre de 2026 · ERA5 auditado con estación Viru Viru (SLVR)";
    } else {
      insignia.textContent = "Simulación en vivo";
      insignia.className = "insignia insignia-lab";
      nota.textContent = `Prueba de laboratorio · ${estado.dias} días con el mismo clima`;
    }
  }

  function estadoListo(texto) {
    const caja = $("#lab-estado");
    caja.className = "lab-estado listo";
    caja.textContent = texto;
  }

  function ejecutar(nombre, alTerminar) {
    if (estado.ocupado) {
      estado.pendiente = true;
      return;
    }
    const opciones = actualizarSalidas();
    estado.ocupado = true;
    const caja = $("#lab-estado");
    caja.className = "lab-estado ocupado";
    caja.textContent = "Simulando el mes completo…";
    $("#btn-ejecutar").disabled = true;

    const inicio = performance.now();

    /* Se cede un cuadro para que el aviso se pinte antes de calcular. */
    requestAnimationFrame(() => {
      let resultado;
      try {
        resultado = M.ejecutarComparacion(datos, opciones);
      } catch (error) {
        caja.className = "lab-estado";
        caja.textContent = `No se pudo simular: ${error.message}`;
        estado.ocupado = false;
        $("#btn-ejecutar").disabled = false;
        return;
      }

      const duracion = performance.now() - inicio;
      estado.actual = {
        onoff: M.muestrear(resultado.onoff.serie, 8641),
        agro: M.muestrear(resultado.agro.serie, 8641),
      };
      estado.dias = resultado.dias;
      estado.modo = "lab";
      estado.dia = resultado.dias;
      estado.ocupado = false;
      $("#linea-tiempo").max = String(resultado.dias);
      $("#btn-ejecutar").disabled = false;

      actualizarBandas(opciones);
      actualizarInsignia();
      render();

      estadoListo(
        `Simulación en vivo · ${resultado.dias} días en ${numero(duracion / 1000)} s`);

      if (nombre) registrar(nombre, opciones, resultado);

      if (alTerminar) alTerminar();
      if (estado.pendiente) {
        estado.pendiente = false;
        ejecutar(null);
      }
    });
  }

  let temporizador = null;

  function programar() {
    clearTimeout(temporizador);
    actualizarSalidas();
    temporizador = setTimeout(() => ejecutar(null), 350);
  }

  function fijar(selector, valor) {
    $(selector).value = String(valor);
    actualizarSalidas();
  }

  /* ------------------------------------------------------------------ */
  /* Bitácora                                                           */
  /* ------------------------------------------------------------------ */

  function signo(valor) {
    return `${valor > 0 ? "+" : "−"}${numero(Math.abs(valor))} %`;
  }

  function registrar(nombre, opciones, resultado) {
    bitacora.push({ nombre, opciones, resultado });
    const cuerpo = $("#cuerpo-bitacora");
    cuerpo.innerHTML = bitacora.map((fila) => {
      const delta = -fila.resultado.deltas.costo_pct;
      const clase = delta <= 0 ? "delta-bueno" : "delta-malo";
      return `<tr title="${fila.opciones.dias} días · umbral ${fila.opciones.umbralRiego} % · ruido ×${fila.opciones.escalaRuido}">
        <td>${fila.nombre}</td>
        <td>${numero(fila.resultado.agro.totales.agua_l)} L</td>
        <td>${numero(fila.resultado.agro.totales.costo_total_bs)} Bs</td>
        <td class="${clase}">${signo(delta)}</td>
      </tr>`;
    }).join("");
  }

  function descargarCSV() {
    if (!bitacora.length) return;
    const cabecera = [
      "prueba", "dias", "umbral_riego_pct", "t_min_c", "t_max_c",
      "hum_min_pct", "hum_max_pct", "tarifa_bs_kwh", "agua_bs_l",
      "horas_luz_fijo", "ec_fijo", "ruido_relativo", "hopfield",
      "agua_onoff_l", "agua_agrotech_l", "energia_onoff_kwh",
      "energia_agrotech_kwh", "costo_onoff_bs", "costo_agrotech_bs",
      "rendimiento_onoff_pct", "rendimiento_agrotech_pct",
      "fuera_onoff_pct", "fuera_agrotech_pct", "delta_costo_pct",
    ];
    const filas = bitacora.map(({ nombre, opciones, resultado }) => [
      nombre, opciones.dias, opciones.umbralRiego,
      opciones.tOpt[0], opciones.tOpt[1],
      opciones.thetaOpt[0], opciones.thetaOpt[1],
      opciones.tarifa, opciones.precioAgua, opciones.horasLuz,
      opciones.ecFijo, opciones.escalaRuido,
      opciones.usarHopfield ? "si" : "no",
      resultado.onoff.totales.agua_l, resultado.agro.totales.agua_l,
      resultado.onoff.totales.energia_kwh, resultado.agro.totales.energia_kwh,
      resultado.onoff.totales.costo_total_bs, resultado.agro.totales.costo_total_bs,
      resultado.onoff.totales.rendimiento, resultado.agro.totales.rendimiento,
      resultado.onoff.totales.tiempo_fuera_rango_pct,
      resultado.agro.totales.tiempo_fuera_rango_pct,
      -resultado.deltas.costo_pct,
    ]);
    const contenido = [cabecera, ...filas]
      .map((fila) => fila.join(";"))
      .join("\r\n");
    const blob = new Blob([`\ufeff${contenido}`], { type: "text/csv;charset=utf-8" });
    const enlace = document.createElement("a");
    enlace.href = URL.createObjectURL(blob);
    enlace.download = "agrotech_pruebas.csv";
    enlace.click();
    URL.revokeObjectURL(enlace.href);
  }

  /* ------------------------------------------------------------------ */
  /* Pruebas rápidas                                                    */
  /* ------------------------------------------------------------------ */

  function restaurarControles() {
    for (const [selector, valor] of Object.entries(VALORES_INICIALES)) {
      $(selector).value = String(valor);
    }
    $("#in-hopfield").checked = true;
    actualizarSalidas();
  }

  const PRUEBAS = {
    tarifa() {
      restaurarControles();
      fijar("#in-tarifa", 1.2);
      ejecutar("Tarifa +50 %");
    },
    umbral() {
      restaurarControles();
      fijar("#in-umbral", 45);
      ejecutar("Umbral ON/OFF a 45 %");
    },
    luz() {
      restaurarControles();
      fijar("#in-luz", 4);
      ejecutar("Plan de 4 h de luz");
    },
    ruido() {
      restaurarControles();
      fijar("#in-ruido", 1.5);
      $("#in-hopfield").checked = false;
      ejecutar("Ruido σ=3 sin Hopfield", () => {
        $("#in-hopfield").checked = true;
        ejecutar("Ruido σ=3 con Hopfield");
      });
    },
  };

  /* ------------------------------------------------------------------ */
  /* Reinicio                                                           */
  /* ------------------------------------------------------------------ */

  const VALORES_INICIALES = {
    "#in-dias": 30,
    "#in-umbral": 55,
    "#in-tmin": 19,
    "#in-tmax": 29,
    "#in-hmin": 58,
    "#in-hmax": 80,
    "#in-tarifa": 0.8,
    "#in-agua": 0.0035,
    "#in-luz": 3,
    "#in-ec": 1.8,
    "#in-ruido": 1,
  };

  function volverAReales() {
    pausar();
    estado.modo = "real";
    estado.actual = seriesReales;
    estado.dias = datos.meta.dias;
    estado.dia = estado.dias;
    $("#linea-tiempo").max = String(estado.dias);
    for (const [selector, valor] of Object.entries(VALORES_INICIALES)) {
      $(selector).value = String(valor);
    }
    $("#in-hopfield").checked = true;
    actualizarSalidas();
    actualizarBandas(leerOpciones());
    actualizarInsignia();
    render();
    estadoListo("Corrida documentada cargada · nov 2026 (ERA5)");
  }

  /* ------------------------------------------------------------------ */
  /* Eventos                                                            */
  /* ------------------------------------------------------------------ */

  function conectarEventos() {
    $("#btn-play").addEventListener("click", alternarReproduccion);
    $("#btn-reiniciar").addEventListener("click", reiniciar);
    $("#btn-reiniciar-lab").addEventListener("click", volverAReales);
    $("#btn-ejecutar").addEventListener("click", () => ejecutar("Prueba manual"));
    $("#btn-csv").addEventListener("click", descargarCSV);

    $("#linea-tiempo").addEventListener("input", (evento) => {
      pausar();
      estado.dia = Number(evento.target.value);
      render();
    });

    $$(".velocidades button").forEach((boton) => {
      boton.addEventListener("click", () => {
        estado.velocidad = Number(boton.dataset.velocidad);
        $$(".velocidades button").forEach((otro) => otro.classList.toggle("activa", otro === boton));
      });
    });

    $("#btn-tema").addEventListener("click", () => {
      document.body.classList.toggle("oscuro");
      refrescarColores();
      dibujarGrafico();
    });

    $("#btn-pantalla").addEventListener("click", alternarPresentacion);

    $$("#laboratorio input").forEach((control) => {
      control.addEventListener("input", () => {
        ajustarBandas();
        programar();
      });
    });

    $$("[data-prueba]").forEach((boton) => {
      boton.addEventListener("click", () => {
        const prueba = PRUEBAS[boton.dataset.prueba];
        if (prueba) prueba();
      });
    });

    $$(".variables button").forEach((boton) => {
      boton.addEventListener("click", () => {
        variableGrafico = boton.dataset.variable;
        $$(".variables button").forEach((otro) => {
          otro.classList.toggle("activa", otro === boton);
        });
        dibujarGrafico();
      });
    });

    window.addEventListener("resize", dibujarGrafico);

    document.addEventListener("keydown", (evento) => {
      const activo = document.activeElement;
      const escribiendo = activo && (activo.tagName === "INPUT"
        || activo.tagName === "TEXTAREA" || activo.tagName === "SELECT");

      if (evento.key === " " && !escribiendo) {
        evento.preventDefault();
        alternarReproduccion();
      } else if (evento.key === "ArrowRight" && !escribiendo) {
        evento.preventDefault();
        pausar();
        estado.dia = Math.min(estado.dia + 0.5, estado.dias);
        render();
      } else if (evento.key === "ArrowLeft" && !escribiendo) {
        evento.preventDefault();
        pausar();
        estado.dia = Math.max(estado.dia - 0.5, 0);
        render();
      } else if (evento.key.toLowerCase() === "r" && !escribiendo) {
        reiniciar();
      } else if (["1", "2", "3", "4"].includes(evento.key) && !escribiendo) {
        const valor = { 1: 1, 2: 2, 3: 4, 4: 8 }[evento.key];
        estado.velocidad = valor;
        $$(".velocidades button").forEach((boton) => {
          boton.classList.toggle("activa", Number(boton.dataset.velocidad) === valor);
        });
      } else if (evento.key.toLowerCase() === "f" && !escribiendo) {
        alternarPresentacion();
      }
    });

    document.addEventListener("fullscreenchange", () => {
      if (!document.fullscreenElement) document.body.classList.remove("presentacion");
    });
  }

  function alternarPresentacion() {
    const activo = !document.body.classList.contains("presentacion");
    document.body.classList.toggle("presentacion", activo);
    if (activo && !document.fullscreenElement && document.documentElement.requestFullscreen) {
      document.documentElement.requestFullscreen().catch(() => {});
    }
    if (!activo && document.fullscreenElement && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
    setTimeout(dibujarGrafico, 80);
  }

  /* ------------------------------------------------------------------ */
  /* Arranque                                                           */
  /* ------------------------------------------------------------------ */

  function iniciar() {
    paneles.onoff = crearPanel("onoff");
    paneles.agro = crearPanel("agro");

    const linea = $("#linea-tiempo");
    linea.max = String(datos.meta.dias);
    linea.value = String(datos.meta.dias);

    actualizarBandas(leerOpciones());
    actualizarSalidas();
    actualizarInsignia();
    refrescarColores();
    estadoListo("Corrida documentada cargada · nov 2026 (ERA5)");
    render();

    conectarEventos();
    requestAnimationFrame(bucle);
  }

  try {
    iniciar();
  } catch (error) {
    const caja = $("#lab-estado");
    if (caja) {
      caja.className = "lab-estado";
      caja.textContent = `Error al iniciar el panel: ${error.message}`;
    }
    throw error;
  }
})();
