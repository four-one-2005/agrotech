/*!
 * motor.js — Motor de simulación de AgroTech.
 *
 * Traducción fiel de simulador.py (balance de energía, evapotranspiración
 * FAO-56, balance de agua y crecimiento), difusa.py (superficie Mamdani
 * interpolada) y hopfield.py (limpiador de lecturas). Se ejecuta igual en el
 * navegador y en Node, de modo que la validación numérica se hace con el
 * mismo código que usa el panel.
 *
 * No depende de librerías externas.
 */
(function (global) {
  "use strict";

  const MINUTOS_DIA = 1440;

  /* Coeficientes por defecto: copia exacta de simulador.Parametros. */
  const PARAMETROS = Object.freeze({
    area_suelo_m2: 120.0,
    volumen_m3: 432.0,
    area_cubierta_m2: 288.0,
    transmitancia_cubierta: 0.65,
    factor_sombra: 0.4,
    u_global_w_m2k: 5.5,
    ach_infiltracion: 0.75,
    caudal_extractores_m3h: 14000.0,
    capacidad_termica_j_k: 2.0e6,
    t_inicial: 24.0,

    potencia_calefactor_w: 4000.0,
    potencia_lampara_w: 900.0,
    potencia_ventilador_w: 1000.0,

    theta_inicial: 70.0,
    capacidad_sustrato_l_m2: 7.2,
    flujo_riego_l_min: 8.0,
    capacidad_campo: 82.0,
    k_drenaje: 0.1,
    kc_cultivo: 0.85,

    ph_inicial: 6.0,
    ph_objetivo: 6.0,
    tau_ph_min: 600.0,
    ec_inicial: 1.8,
    tau_ec_min: 240.0,

    edad_inicial_dias: 30.0,
    rue_g_mj: 1.5,
    fraccion_par: 0.45,
    fraccion_seca: 0.06,

    t_opt: [19.0, 29.0],
    t_lim: [12.0, 38.0],
    theta_opt: [58.0, 80.0],
    theta_lim: [25.0, 95.0],
    ph_opt: [5.5, 6.5],
    ph_lim: [4.5, 8.0],
    ec_opt: [1.55, 2.25],
    ec_lim: [0.8, 3.2],

    costo_agua_bs_l: 0.0035,
    costo_energia_bs_kwh: 0.8,
    costo_nutrientes_bs_ec_dia: 0.3,

    sigma_theta: 2.0,
    sigma_ph: 0.1,
    sigma_t: 0.35,
    sigma_ec: 0.0008,
  });

  const CAMPOS_SERIE = [
    "t_int", "theta", "ph", "ec", "agua", "ventilador", "calefactor",
    "luz", "crecimiento", "potencial", "agua_l", "energia_kwh",
    "costo_bs", "fuera_pct", "vpd",
  ];

  const ETAPAS = ["estrés hídrico", "floración", "crecimiento normal"];
  const KC_ETAPA = [0.75, 1.05, 0.85];

  /* Constantes físicas (simulador.py). */
  const CP_AIRE = 1005.0;
  const RHO_AIRE = 1.2;
  const SIGMA = 2.04e-10;
  const GAMMA = 0.0645;

  /* ------------------------------------------------------------------ */
  /* Utilidades numéricas                                                */
  /* ------------------------------------------------------------------ */

  function parametros(extra) {
    return Object.assign({}, PARAMETROS, extra || {});
  }

  function limitar(valor, minimo, maximo) {
    return valor < minimo ? minimo : (valor > maximo ? maximo : valor);
  }

  function factorOptimo(valor, opt, lim) {
    if (opt[0] <= valor && valor <= opt[1]) return 1.0;
    if (valor < opt[0]) {
      if (valor <= lim[0]) return 0.0;
      return (valor - lim[0]) / (opt[0] - lim[0]);
    }
    if (valor >= lim[1]) return 0.0;
    return (lim[1] - valor) / (lim[1] - opt[1]);
  }

  /* Equivalente a numpy.interp: interpolación lineal con extremos fijos. */
  function interpolar(x, xp, fp) {
    const n = xp.length;
    if (n === 1 || x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    let bajo = 0;
    let alto = n - 1;
    while (alto - bajo > 1) {
      const medio = (bajo + alto) >> 1;
      if (xp[medio] <= x) bajo = medio;
      else alto = medio;
    }
    const tramo = (x - xp[bajo]) / (xp[alto] - xp[bajo]);
    return fp[bajo] + tramo * (fp[alto] - fp[bajo]);
  }

  function presionSaturacion(t) {
    return 0.6108 * Math.exp((17.27 * t) / (t + 237.3));
  }

  /* Evapotranspiración de referencia horaria (mm/h), FAO-56. */
  function etoHoraria(t, rh, radiacionWm2, vientoMs) {
    t = Number(t);
    rh = limitar(Number(rh), 5.0, 100.0);
    vientoMs = Math.max(Number(vientoMs), 0.0);

    const es = presionSaturacion(t);
    const ea = (es * rh) / 100.0;
    const delta = (4098.0 * es) / Math.pow(t + 273.16, 2);

    const rsMj = radiacionWm2 * 0.0036;
    const rns = 0.77 * rsMj;
    const rnl = SIGMA * Math.pow(t + 273.16, 4)
      * (0.34 - 0.14 * Math.sqrt(Math.max(ea, 0.0)));
    const rn = Math.max(rns - rnl, 0.0);

    const numerador = 0.408 * delta * rn
      + GAMMA * (37.0 / (t + 273.0)) * vientoMs * (es - ea);
    const denominador = delta + GAMMA * (1.0 + 0.34 * vientoMs);
    if (denominador <= 0.0) return 0.0;
    return Math.max(numerador / denominador, 0.0);
  }

  /* ------------------------------------------------------------------ */
  /* Decodificación de datos embebidos                                   */
  /* ------------------------------------------------------------------ */

  function bytesBase64(texto) {
    const binario = global.atob(texto);
    const bytes = new Uint8Array(binario.length);
    for (let i = 0; i < binario.length; i += 1) {
      bytes[i] = binario.charCodeAt(i);
    }
    return bytes;
  }

  function base64AArray(texto, tipo) {
    const bytes = bytesBase64(texto);
    return new tipo(bytes.buffer, bytes.byteOffset, bytes.length / tipo.BYTES_PER_ELEMENT);
  }

  const b64Float64 = (texto) => base64AArray(texto, Float64Array);
  const b64Float32 = (texto) => base64AArray(texto, Float32Array);
  const b64Int8 = (texto) => base64AArray(texto, Int8Array);
  const b64Int16 = (texto) => base64AArray(texto, Int16Array);
  const b64Uint8 = (texto) => base64AArray(texto, Uint8Array);

  /* Ruido estandarizado empaquetado como enteros de 16 bits. */
  function decodificarRuido(crudo) {
    const escala = crudo.escala || 1000;
    const salida = {};
    for (const clave of ["theta", "ph", "t", "ec"]) {
      const enteros = b64Int16(crudo[clave]);
      const valores = new Float64Array(enteros.length);
      for (let i = 0; i < enteros.length; i += 1) {
        valores[i] = enteros[i] / escala;
      }
      salida[clave] = valores;
    }
    return salida;
  }

  /* ------------------------------------------------------------------ */
  /* Lógica difusa                                                       */
  /* ------------------------------------------------------------------ */

  class ControladorDifuso {
    constructor(datos) {
      this.mh = datos.malla_h;
      this.mt = datos.malla_t;
      this.superficieAgua = datos.agua;
      this.superficieVentilador = datos.ventilador;
      this.nh = this.mh.length;
      this.nt = this.mt.length;
      this.h0 = this.mh[0];
      this.t0 = this.mt[0];
      this.dh = this.mh[1] - this.mh[0];
      this.dt = this.mt[1] - this.mt[0];
    }

    /* Bilineal, igual que scipy.interpolate.RegularGridInterpolator. */
    _interpolar(superficie, humedad, temperatura) {
      const h = limitar(humedad, this.h0, this.mh[this.nh - 1]);
      const t = limitar(temperatura, this.t0, this.mt[this.nt - 1]);
      let i = Math.floor((h - this.h0) / this.dh);
      let j = Math.floor((t - this.t0) / this.dt);
      if (i < 0) i = 0;
      if (i > this.nh - 2) i = this.nh - 2;
      if (j < 0) j = 0;
      if (j > this.nt - 2) j = this.nt - 2;

      const f00 = superficie[i * this.nt + j];
      const f10 = superficie[(i + 1) * this.nt + j];
      const f01 = superficie[i * this.nt + j + 1];
      const f11 = superficie[(i + 1) * this.nt + j + 1];
      const a = (h - this.mh[i]) / this.dh;
      const b = (t - this.mt[j]) / this.dt;
      return (f00 * (1 - a) + f10 * a) * (1 - b) + (f01 * (1 - a) + f11 * a) * b;
    }

    calcular(humedad, temperatura) {
      return [
        this._interpolar(this.superficieAgua, humedad, temperatura),
        this._interpolar(this.superficieVentilador, humedad, temperatura),
      ];
    }
  }

  /* ------------------------------------------------------------------ */
  /* Red de Hopfield y limpiador de lecturas                             */
  /* ------------------------------------------------------------------ */

  const NIVELES = 32;
  const RANGO_THETA = [20.0, 100.0];
  const RANGO_PH = [4.0, 8.0];

  class LimpiadorLecturas {
    constructor(datos, ventana) {
      this.w = datos.pesos;
      this.codigosTheta = datos.codigos_theta;
      this.codigosPh = datos.codigos_ph;
      this.ventana = ventana || 5;
      this.historial = [];
      this.n = 64;
    }

    _nivel(valor, rango) {
      const proporcion = (limitar(valor, rango[0], rango[1]) - rango[0]) / (rango[1] - rango[0]);
      return Math.round(proporcion * (NIVELES - 1));
    }

    _codificar(theta, ph) {
      const patron = new Float64Array(this.n);
      const nivelTheta = this._nivel(theta, RANGO_THETA);
      const nivelPh = this._nivel(ph, RANGO_PH);
      for (let i = 0; i < NIVELES; i += 1) {
        patron[i] = this.codigosTheta[nivelTheta * NIVELES + i];
        patron[NIVELES + i] = this.codigosPh[nivelPh * NIVELES + i];
      }
      return patron;
    }

    _recuperar(patron) {
      const estado = Float64Array.from(patron);
      const w = this.w;
      for (let paso = 0; paso < 40; paso += 1) {
        let cambio = false;
        for (let i = 0; i < this.n; i += 1) {
          let suma = 0;
          const fila = i * this.n;
          for (let j = 0; j < this.n; j += 1) suma += w[fila + j] * estado[j];
          const nuevo = suma >= 0 ? 1 : -1;
          if (nuevo !== estado[i]) {
            estado[i] = nuevo;
            cambio = true;
          }
        }
        if (!cambio) break;
      }
      return estado;
    }

    _decodificar(patron) {
      let mejorTheta = 0;
      let mejorPh = 0;
      let maxTheta = -Infinity;
      let maxPh = -Infinity;
      for (let nivel = 0; nivel < NIVELES; nivel += 1) {
        let sumaT = 0;
        let sumaP = 0;
        for (let i = 0; i < NIVELES; i += 1) {
          sumaT += patron[i] * this.codigosTheta[nivel * NIVELES + i];
          sumaP += patron[NIVELES + i] * this.codigosPh[nivel * NIVELES + i];
        }
        if (sumaT > maxTheta) { maxTheta = sumaT; mejorTheta = nivel; }
        if (sumaP > maxPh) { maxPh = sumaP; mejorPh = nivel; }
      }
      return [
        RANGO_THETA[0] + (mejorTheta / (NIVELES - 1)) * (RANGO_THETA[1] - RANGO_THETA[0]),
        RANGO_PH[0] + (mejorPh / (NIVELES - 1)) * (RANGO_PH[1] - RANGO_PH[0]),
      ];
    }

    static _mediana(valores) {
      const orden = valores.slice().sort((a, b) => a - b);
      const medio = orden.length >> 1;
      if (orden.length % 2 === 1) return orden[medio];
      return 0.5 * (orden[medio - 1] + orden[medio]);
    }

    llamar(theta, ph) {
      this.historial.push([theta, ph]);
      if (this.historial.length > this.ventana) this.historial.shift();
      const medianaTheta = LimpiadorLecturas._mediana(this.historial.map((v) => v[0]));
      const medianaPh = LimpiadorLecturas._mediana(this.historial.map((v) => v[1]));

      const recuperado = this._recuperar(this._codificar(theta, ph));
      const [thetaHop, phHop] = this._decodificar(recuperado);

      if (Math.abs(thetaHop - medianaTheta) <= 10.0 && Math.abs(phHop - medianaPh) <= 0.9) {
        return [0.5 * thetaHop + 0.5 * medianaTheta, 0.5 * phHop + 0.5 * medianaPh];
      }
      return [medianaTheta, medianaPh];
    }
  }

  /* ------------------------------------------------------------------ */
  /* Controladores                                                       */
  /* ------------------------------------------------------------------ */

  class ControlOnOff {
    constructor(opciones) {
      const op = opciones || {};
      this.intervalo = 10;
      this.agua = 0.0;
      this.ventilador = 0.0;
      this.calefactor = 0.0;
      this.umbralRiego = op.umbralRiego === undefined ? 55.0 : op.umbralRiego;
      this.horasLuz = op.horasLuz === undefined ? 3.0 : op.horasLuz;
      this.ecObjetivo = op.ecObjetivo === undefined ? 1.8 : op.ecObjetivo;
      this.dtMin = 1.0;
    }

    decidir(minuto, dia, tMed, thetaMed) {
      if (minuto % this.intervalo === 0) {
        this.agua = thetaMed < this.umbralRiego ? 1.0 : (thetaMed > 88.0 ? 0.0 : this.agua);
        this.ventilador = tMed > 31.0 ? 1.0 : (tMed < 29.0 ? 0.0 : this.ventilador);
        this.calefactor = tMed < 18.5 ? 1.0 : (tMed > 19.5 ? 0.0 : this.calefactor);
      }
      const hora = (minuto % MINUTOS_DIA) / 60.0;
      return {
        agua: this.agua,
        ventilador: this.ventilador,
        calefactor: this.calefactor,
        luz: hora < this.horasLuz ? 1.0 : 0.0,
        ec_objetivo: this.ecObjetivo,
        kc: PARAMETROS.kc_cultivo,
      };
    }
  }

  class ControlAgroTech {
    constructor(difuso, pronT, pronR, radiacion, planEc, planLuz, etapaHora) {
      this.difuso = difuso;
      this.pronT = pronT;
      this.pronR = pronR;
      this.radiacion = radiacion;
      this.planEc = planEc;
      this.planLuz = planLuz;
      this.etapaHora = etapaHora;
      this.dia = -1;
      this.luzUsada = 0.0;
      this.calefactor = 0.0;
      this.dtMin = 1.0;
    }

    decidir(minuto, dia, tMed, thetaMed) {
      if (dia !== this.dia) {
        this.dia = dia;
        this.luzUsada = 0.0;
      }

      const [aguaBase, ventiladorBase] = this.difuso.calcular(thetaMed, tMed);
      let agua = aguaBase;
      let ventilador = ventiladorBase;

      if (this.pronT[minuto] >= 31.0) {
        ventilador = Math.max(ventilador, 0.75);
      }
      agua *= 1.0 + 0.15 * (this.pronR[minuto] / 1000.0);

      let etapa = 2;
      if (this.etapaHora) {
        const indice = Math.min(Math.floor(minuto / 60), this.etapaHora.length - 1);
        etapa = this.etapaHora[indice];
        if (etapa === 0) agua *= 1.25;
      }

      if (tMed < 18.5) this.calefactor = 1.0;
      else if (tMed > 19.5) this.calefactor = 0.0;

      const hora = (minuto % MINUTOS_DIA) / 60.0;
      const indiceDia = Math.min(dia, this.planLuz.length - 1);
      const objetivo = this.planLuz[indiceDia] * 60.0;
      let luz = 0.0;
      if (this.luzUsada < objetivo && this.radiacion[minuto] < 250.0
          && (hora >= 18.0 || hora < 6.0)) {
        luz = 1.0;
        this.luzUsada += this.dtMin;
      }

      return {
        agua,
        ventilador,
        calefactor: this.calefactor,
        luz,
        ec_objetivo: this.planEc[Math.min(dia, this.planEc.length - 1)],
        kc: KC_ETAPA[etapa] === undefined ? PARAMETROS.kc_cultivo : KC_ETAPA[etapa],
      };
    }
  }

  /* ------------------------------------------------------------------ */
  /* Simulación                                                          */
  /* ------------------------------------------------------------------ */

  function climaPorPaso(clima, pasos, pasoMin) {
    const dt = pasoMin === undefined ? 1.0 : pasoMin;
    const n = Math.min(pasos, Math.ceil((clima.t.length * 60) / dt));
    const horas = new Float64Array(clima.t.length);
    for (let i = 0; i < horas.length; i += 1) horas[i] = i;
    const hrFuente = clima.hr || new Float64Array(clima.t.length).fill(75.0);
    const vientoFuente = clima.viento || new Float64Array(clima.t.length).fill(8.0);
    const tExt = new Float64Array(n);
    const rad = new Float64Array(n);
    const hr = new Float64Array(n);
    const viento = new Float64Array(n);
    for (let k = 0; k < n; k += 1) {
      const m = (k * dt) / 60.0;
      tExt[k] = interpolar(m, horas, clima.t);
      rad[k] = interpolar(m, horas, clima.rad);
      hr[k] = interpolar(m, horas, hrFuente);
      viento[k] = interpolar(m, horas, vientoFuente);
    }
    return { tExt, rad, hr, viento, n };
  }

  function climaPorMinuto(clima, minutos) {
    return climaPorPaso(clima, minutos, 1.0);
  }

  function simular(control, climaMin, p, opciones) {
    const op = opciones || {};
    const n = climaMin.n;
    const dt = op.pasoMin === undefined ? 1.0 : op.pasoMin;
    const dias = (n * dt) / MINUTOS_DIA;
    const limpiador = op.limpiador || null;

    if ("dtMin" in control) control.dtMin = dt;

    /* Ruido estandarizado común a todas las corridas: así dos pruebas
       comparan los controladores bajo la misma realización de sensores. */
    const ruido = op.ruido || { theta: null, ph: null, t: null, ec: null };
    const ruidoTheta = (k) => (ruido.theta ? ruido.theta[k] * p.sigma_theta : 0);
    const ruidoPh = (k) => (ruido.ph ? ruido.ph[k] * p.sigma_ph : 0);
    const ruidoT = (k) => (ruido.t ? ruido.t[k] * p.sigma_t : 0);
    const ruidoEc = (k) => (ruido.ec ? ruido.ec[k] * p.sigma_ec : 0);

    const serie = {};
    for (const campo of CAMPOS_SERIE) serie[campo] = new Float64Array(n);

    const area = p.area_suelo_m2;
    const cap = p.capacidad_sustrato_l_m2;

    let tInt = p.t_inicial;
    let theta = p.theta_inicial;
    let ph = p.ph_inicial;
    let ec = p.ec_inicial;
    let crecimiento = 0.0;
    let potencial = 0.0;
    let aguaL = 0.0;
    let aguaDrenadaL = 0.0;
    let energiaKWh = 0.0;
    let nutrientesBs = 0.0;
    let etTotal = 0.0;
    let vpdSuma = 0.0;
    let minutosFuera = 0;
    let minutosHumedadFuera = 0;
    let minutosTempFuera = 0;

    for (let k = 0; k < n; k += 1) {
      let tMed = tInt + ruidoT(k);
      let thetaMed = theta + ruidoTheta(k);
      let phMed = ph + ruidoPh(k);
      if (limpiador) {
        const limpio = limpiador.llamar(thetaMed, phMed);
        thetaMed = limpio[0];
        phMed = limpio[1];
      }

      const minuto = Math.round(k * dt);
      const dia = Math.floor(minuto / MINUTOS_DIA);
      const accion = control.decidir(minuto, dia, tMed, thetaMed, phMed);
      const agua = limitar(accion.agua, 0.0, 1.0);
      const fan = limitar(accion.ventilador, 0.0, 1.0);
      const cal = limitar(accion.calefactor, 0.0, 1.0);
      const luz = accion.luz ? 1.0 : 0.0;
      const ecObjetivo = accion.ec_objetivo === undefined ? p.ec_inicial : accion.ec_objetivo;
      const kc = accion.kc === undefined ? p.kc_cultivo : accion.kc;

      /* Condiciones interiores */
      const hrInt = limitar(climaMin.hr[k] + 15.0 - 10.0 * fan, 45.0, 96.0);
      const vientoInt = 0.10 + 0.40 * fan;
      const radiacionInt = p.transmitancia_cubierta * (1.0 - p.factor_sombra) * climaMin.rad[k];

      /* Evapotranspiración (FAO-56) */
      const eto = etoHoraria(tInt, hrInt, radiacionInt, vientoInt);
      const etc = Math.min(eto * kc, 1.5);
      const vpd = Math.max(presionSaturacion(tInt) * (1.0 - hrInt / 100.0), 0.0);
      etTotal += (etc * dt) / 60.0;
      vpdSuma += vpd * dt;

      /* Balance de energía */
      const ach = p.ach_infiltracion + (p.caudal_extractores_m3h / p.volumen_m3) * fan;
      const conductancia = p.u_global_w_m2k * p.area_cubierta_m2
        + (RHO_AIRE * CP_AIRE * ach * p.volumen_m3) / 3600.0;
      const calorLatente = 680.6 * etc * area;
      const calorSolar = radiacionInt * area;
      const calorSensible = Math.max(calorSolar - calorLatente, 0.0);
      const calorCalefactor = p.potencia_calefactor_w * cal;
      const perdida = conductancia * (tInt - climaMin.tExt[k]);
      tInt += ((calorSensible + calorCalefactor - perdida) * 60.0 * dt)
        / p.capacidad_termica_j_k;
      tInt = limitar(tInt, -5.0, 60.0);

      /* Balance de agua en el sustrato */
      const dRiego = ((p.flujo_riego_l_min * agua * dt) / area) / cap * 100.0;
      const dEt = (-(etc * dt / 60.0)) / cap * 100.0;
      let dDrenaje = 0.0;
      if (theta > p.capacidad_campo) {
        dDrenaje = -p.k_drenaje * (theta - p.capacidad_campo) * dt;
      }
      theta = limitar(theta + dRiego + dEt + dDrenaje, 0.0, 100.0);

      /* pH y conductividad eléctrica */
      ph += ((p.ph_objetivo - ph) * dt) / p.tau_ph_min;
      ph += 0.00002 * (ec - 1.8) * 60.0 * dt;
      ec += ((ecObjetivo - ec) * dt) / p.tau_ec_min;
      ec += ruidoEc(k);

      /* Crecimiento por radiación absorbida */
      const parMj = p.fraccion_par * radiacionInt * 0.0036;
      const indice = factorOptimo(tInt, p.t_opt, p.t_lim)
        * factorOptimo(theta, p.theta_opt, p.theta_lim)
        * factorOptimo(ph, p.ph_opt, p.ph_lim)
        * factorOptimo(ec, p.ec_opt, p.ec_lim);
      crecimiento += (p.rue_g_mj * parMj * indice * dt) / 60.0;
      potencial += (p.rue_g_mj * parMj * dt) / 60.0;

      /* Consumo y costos */
      aguaL += p.flujo_riego_l_min * agua * dt;
      aguaDrenadaL += ((-dDrenaje) / 100.0) * cap * area;
      energiaKWh += ((p.potencia_ventilador_w * fan
        + p.potencia_calefactor_w * cal
        + p.potencia_lampara_w * luz) / 1000.0 * dt) / 60.0;
      nutrientesBs += (ecObjetivo * p.costo_nutrientes_bs_ec_dia * dt) / MINUTOS_DIA;

      const fueraTemp = !(p.t_opt[0] <= tInt && tInt <= p.t_opt[1]);
      const fueraHum = !(p.theta_opt[0] <= theta && theta <= p.theta_opt[1]);
      if (fueraTemp || fueraHum) minutosFuera += 1;
      if (fueraHum) minutosHumedadFuera += 1;
      if (fueraTemp) minutosTempFuera += 1;

      serie.t_int[k] = tInt;
      serie.theta[k] = theta;
      serie.ph[k] = ph;
      serie.ec[k] = ec;
      serie.agua[k] = agua;
      serie.ventilador[k] = fan;
      serie.calefactor[k] = cal;
      serie.luz[k] = luz;
      serie.crecimiento[k] = crecimiento;
      serie.potencial[k] = potencial;
      serie.agua_l[k] = aguaL;
      serie.energia_kwh[k] = energiaKWh;
      serie.costo_bs[k] = aguaL * p.costo_agua_bs_l
        + energiaKWh * p.costo_energia_bs_kwh + nutrientesBs;
      serie.fuera_pct[k] = (100.0 * minutosFuera) / (k + 1);
      serie.vpd[k] = vpd;
    }

    const costoAgua = aguaL * p.costo_agua_bs_l;
    const costoEnergia = energiaKWh * p.costo_energia_bs_kwh;
    const totales = {
      agua_l: aguaL,
      agua_drenada_l: aguaDrenadaL,
      agua_neta_l: aguaL - aguaDrenadaL,
      agua_mm: aguaL / area,
      et_total_mm: etTotal,
      vpd_medio_kpa: vpdSuma / (n * dt),
      energia_kwh: energiaKWh,
      costo_agua_bs: costoAgua,
      costo_energia_bs: costoEnergia,
      costo_nutrientes_bs: nutrientesBs,
      costo_total_bs: costoAgua + costoEnergia + nutrientesBs,
      rendimiento: potencial > 0.0 ? (100.0 * crecimiento) / potencial : 0.0,
      biomasa_g_m2: crecimiento,
      kg_m2: crecimiento / p.fraccion_seca / 1000.0,
      tiempo_fuera_rango_pct: (100.0 * minutosFuera) / n,
      tiempo_fuera_temperatura_pct: (100.0 * minutosTempFuera) / n,
      tiempo_fuera_humedad_pct: (100.0 * minutosHumedadFuera) / n,
      tiempo_humedad_optima_pct: (100.0 * (n - minutosHumedadFuera)) / n,
    };

    return { totales, serie, dias };
  }

  /* Remuestrea una serie completa a ``muestras`` puntos equiespaciados. */
  function muestrear(serie, muestras) {
    const primero = serie.t_int.length;
    const m = Math.max(2, Math.min(muestras, primero));
    const salida = { m, n: primero };
    for (const campo of CAMPOS_SERIE) {
      const origen = serie[campo];
      const destino = new Float32Array(m);
      for (let i = 0; i < m; i += 1) {
        const k = Math.round((i * (primero - 1)) / (m - 1));
        destino[i] = origen[k];
      }
      salida[campo] = destino;
    }
    return salida;
  }

  /* ------------------------------------------------------------------ */
  /* Comparación completa (ON/OFF frente a AgroTech)                     */
  /* ------------------------------------------------------------------ */

  function delta(onoff, agro) {
    return {
      agua_pct: (100.0 * (onoff.agua_l - agro.agua_l)) / onoff.agua_l,
      energia_pct: (100.0 * (onoff.energia_kwh - agro.energia_kwh)) / onoff.energia_kwh,
      costo_pct: (100.0 * (onoff.costo_total_bs - agro.costo_total_bs)) / onoff.costo_total_bs,
      rendimiento_pct: (100.0 * (agro.rendimiento - onoff.rendimiento)) / onoff.rendimiento,
      cosecha_pct: (100.0 * (agro.kg_m2 - onoff.kg_m2)) / onoff.kg_m2,
      fuera_pct: onoff.tiempo_fuera_rango_pct > 0
        ? (100.0 * (agro.tiempo_fuera_rango_pct - onoff.tiempo_fuera_rango_pct))
          / onoff.tiempo_fuera_rango_pct
        : 0.0,
    };
  }

  function ejecutarComparacion(datos, opciones) {
    const op = opciones || {};
    const dias = limitar(Math.round(op.dias || datos.meta.dias), 1, datos.meta.dias);
    const p = parametros({
      t_opt: op.tOpt || PARAMETROS.t_opt.slice(),
      theta_opt: op.thetaOpt || PARAMETROS.theta_opt.slice(),
      costo_energia_bs_kwh: op.tarifa === undefined ? PARAMETROS.costo_energia_bs_kwh : op.tarifa,
      costo_agua_bs_l: op.precioAgua === undefined ? PARAMETROS.costo_agua_bs_l : op.precioAgua,
      sigma_theta: PARAMETROS.sigma_theta * (op.escalaRuido === undefined ? 1 : op.escalaRuido),
      sigma_ph: PARAMETROS.sigma_ph * (op.escalaRuido === undefined ? 1 : op.escalaRuido),
      sigma_t: PARAMETROS.sigma_t * (op.escalaRuido === undefined ? 1 : op.escalaRuido),
      sigma_ec: PARAMETROS.sigma_ec * (op.escalaRuido === undefined ? 1 : op.escalaRuido),
    });

    const minutos = dias * MINUTOS_DIA;
    const climaMin = climaPorPaso(datos.clima, minutos, 1.0);
    const pronT = new Float64Array(minutos);
    const pronR = new Float64Array(minutos);
    for (let k = 0; k < minutos; k += 1) {
      const h = Math.min(Math.floor(k / 60), datos.pronostico.t.length - 1);
      pronT[k] = datos.pronostico.t[h];
      pronR[k] = datos.pronostico.rad[h];
    }

    const difuso = new ControladorDifuso(datos.difusa);
    const planEc = datos.plan.ec.slice(0, dias);
    const planLuz = datos.plan.luz.slice(0, dias);
    const etapa = datos.etapa.slice(0, dias * 24);

    const limpiador = op.usarHopfield === false
      ? null
      : new LimpiadorLecturas(datos.hopfield, 5);

    const base = simular(
      new ControlOnOff({
        umbralRiego: op.umbralRiego,
        horasLuz: op.horasLuz,
        ecObjetivo: op.ecFijo,
      }),
      climaMin, p, { ruido: datos.ruido },
    );

    const agro = simular(
      new ControlAgroTech(difuso, pronT, pronR, climaMin.rad, planEc, planLuz, etapa),
      climaMin, p, { ruido: datos.ruido, limpiador },
    );

    return {
      dias,
      parametros: p,
      onoff: { totales: base.totales, serie: base.serie },
      agro: { totales: agro.totales, serie: agro.serie },
      deltas: delta(base.totales, agro.totales),
    };
  }

  /* ------------------------------------------------------------------ */
  /* API pública                                                         */
  /* ------------------------------------------------------------------ */

  const API = {
    MINUTOS_DIA,
    PARAMETROS,
    CAMPOS_SERIE,
    ETAPAS,
    KC_ETAPA,
    parametros,
    factorOptimo,
    interpolar,
    presionSaturacion,
    etoHoraria,
    b64Float64,
    b64Float32,
    b64Int8,
    b64Int16,
    b64Uint8,
    decodificarRuido,
    ControlOnOff,
    ControlAgroTech,
    ControladorDifuso,
    LimpiadorLecturas,
    climaPorPaso,
    climaPorMinuto,
    simular,
    muestrear,
    ejecutarComparacion,
    delta,
  };

  global.AgroTech = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
