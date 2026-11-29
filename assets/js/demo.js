/* Live demo: the two-channel int8 EEGNet runs here, in the browser, on two hours of
   CHB-MIT EEG from one child (chb01_03 with a seizure, chb01_01 without). Weights, windows and the TFLite interpreter's own answers
   come from assets/data/demo-data.js (made by code/site/make_demo_data.py).

   Part 1 is the model: plain integer arithmetic, the same steps TFLite takes for
   this graph, so no machine-learning library is loaded. Part 2 is the player. */

/* =================== Part 1: the int8 model =================== */
const D = window.DEMO;
const b64 = s => Int8Array.from(atob(s), c => (c.charCodeAt(0) << 24) >> 24);
const RECS = D.recordings.map(r => ({ ...r, X: b64(r.x) }));   // each: windows x 2 x 512, int8
const WIN = 2 * 512;
let REC = RECS[0], X = REC.X, N = REC.start_s.length;
const LAYERS = D.model.layers.map(L => L.w ? { ...L, W: b64(L.w) } : L);
const rnd = v => Math.sign(v) * Math.floor(Math.abs(v) + 0.5);   // half away from zero
const clamp8 = v => v < -128 ? -128 : v > 127 ? 127 : v;
const requant = (acc, L, o) => clamp8(rnd(acc * (L.s_in * L.s_w[o] / L.s_out)) + L.z_out);

/* Run one window. a is laid out time-major: a[(h*T + t)*C + c]. Returns the int8 output. */
function runModel(i) {
  let H = 2, T = 512, C = 1;
  let a = Int32Array.from(X.subarray(i * WIN, (i + 1) * WIN));    // already [h][t], C = 1
  const pools = [4, 8];
  for (const L of LAYERS) {
    if (L.op === "CONV_2D") {
      const [co, kh, kw, ci] = L.w_shape, pl = (kw - 1) >> 1, Ho = H - kh + 1;
      const out = new Int32Array(Ho * T * co);
      for (let h = 0; h < Ho; h++) for (let t = 0; t < T; t++) for (let o = 0; o < co; o++) {
        let acc = L.b[o];
        for (let k = 0; k < kw; k++) {
          const tt = t + k - pl; if (tt < 0 || tt >= T) continue;
          for (let c = 0; c < ci; c++) acc += (a[(h * T + tt) * C + c] - L.z_in) * L.W[((o * kh) * kw + k) * ci + c];
        }
        out[(h * T + t) * co + o] = requant(acc, L, o);
      }
      a = out; H = Ho; C = co;
    } else if (L.op === "DEPTHWISE_CONV_2D") {
      const [, kh, kw, co] = L.w_shape, mult = co / C, pl = (kw - 1) >> 1;
      const Ho = kh > 1 ? H - kh + 1 : H;
      const out = new Int32Array(Ho * T * co);
      for (let h = 0; h < Ho; h++) for (let t = 0; t < T; t++) for (let o = 0; o < co; o++) {
        const c = Math.floor(o / mult);
        let acc = L.b[o];
        if (kh > 1) {                                  // across the two electrodes
          for (let r = 0; r < kh; r++) acc += (a[((h + r) * T + t) * C + c] - L.z_in) * L.W[(r * kw) * co + o];
        } else {                                       // along time, same padding
          for (let k = 0; k < kw; k++) {
            const tt = t + k - pl; if (tt < 0 || tt >= T) continue;
            acc += (a[(h * T + tt) * C + c] - L.z_in) * L.W[k * co + o];
          }
        }
        out[(h * T + t) * co + o] = requant(acc, L, o);
      }
      a = out; H = Ho; C = co;
    } else if (L.op === "ELU") {
      for (let j = 0; j < a.length; j++) {
        const v = (a[j] - L.z_in) * L.s_in;
        a[j] = clamp8(rnd((v > 0 ? v : Math.expm1(v)) / L.s_out) + L.z_out);
      }
    } else if (L.op === "AVERAGE_POOL_2D") {
      const k = pools.shift(), To = Math.floor(T / k), out = new Int32Array(H * To * C);
      for (let h = 0; h < H; h++) for (let t = 0; t < To; t++) for (let c = 0; c < C; c++) {
        let s = 0; for (let j = 0; j < k; j++) s += a[(h * T + t * k + j) * C + c];
        out[(h * To + t) * C + c] = clamp8(s > 0 ? Math.floor((s + (k >> 1)) / k) : -Math.floor((-s + (k >> 1)) / k));
      }
      a = out; T = To;
    } else if (L.op === "FULLY_CONNECTED") {
      let acc = L.b[0];
      for (let j = 0; j < a.length; j++) acc += (a[j] - L.z_in) * L.W[j];
      a = Int32Array.of(requant(acc, L, 0));
    } else if (L.op === "LOGISTIC") {
      const v = (a[0] - L.z_in) * L.s_in;
      a = Int32Array.of(clamp8(rnd(1 / (1 + Math.exp(-v)) / L.s_out) + L.z_out));
    }
  }
  return a[0];
}
const toProb = q => (q - D.out_zero) * D.out_scale;

function useRecording(k) { REC = RECS[k]; X = REC.X; N = REC.start_s.length; }
if (typeof document === "undefined") { module.exports = { runModel, useRecording, RECS, D }; }
else {
/* =================== Part 2: the player =================== */
const ACC = getComputedStyle(document.documentElement);
const BONE = "#E7E3D6", MOSS = "#8E9B8A", EMBER = "#E3A33B", LINE = "rgba(142,155,138,.28)";
const FS = D.fs, WS = D.win_s, TH = D.threshold;
const VIEW = 20;                                        // seconds of trace on screen
let DUR, SZ0, SZ1, HAS_SZ, JUMP;

const st = { t: 0, playing: false, speed: 10 };
/* Switch to recording k and forget everything the model has heard so far. */
function load(k) {
  useRecording(k);
  DUR = N * WS;
  HAS_SZ = REC.seizures_s.length > 0;
  [SZ0, SZ1] = HAS_SZ ? REC.seizures_s[0] : [Infinity, Infinity];
  // where the skip button goes: the seizure, or else the first false alarm (found from the
  // TFLite answers in the data file; the page still works every score out for itself)
  let first = -1;
  for (let i = 1; i < N && first < 0; i++) if (toProb(REC.tflite_q[i]) >= TH && toProb(REC.tflite_q[i - 1]) >= TH) first = i;
  JUMP = HAS_SZ ? SZ0 - 30 : Math.max(0, (first >= 0 ? first * WS : 0) - 30);
  Object.assign(st, { t: 0, q: new Int16Array(N).fill(-999), flag: new Uint8Array(N), alarm: new Uint8Array(N), ms: 0, runs: 0, same: 0 });
  $("rec-name").textContent = REC.recording.replace(".edf", "").replace("chb01_", "recording ");
  $("skip").textContent = HAS_SZ ? "Skip to 30 s before the seizure" : "Skip to 30 s before the first false alarm";
  $("cap-sz").textContent = HAS_SZ ? `Shaded: the seizure as marked by the hospital, ${fmt(SZ0)} to ${fmt(SZ1)}.` : "The hospital marked no seizure in this hour, so every alarm is a false one.";
  document.querySelectorAll("[data-rec]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.rec === k));
  setPlaying(false);
}
const $ = id => document.getElementById(id);
const fmt = s => { s = Math.max(0, Math.floor(s)); return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };

/* Run every window that has finished by time t and not been run yet. */
function catchUp(t) {
  const last = Math.min(N, Math.floor(t / WS)) - 1;
  for (let i = 0; i <= last; i++) {
    if (st.q[i] !== -999) continue;
    const t0 = performance.now();
    st.q[i] = runModel(i);
    st.ms += performance.now() - t0; st.runs++;
    if (st.q[i] === REC.tflite_q[i]) st.same++;
    st.flag[i] = toProb(st.q[i]) >= TH ? 1 : 0;
    const need = D.alarm_rule[0], of = D.alarm_rule[1];
    let n = 0; for (let j = Math.max(0, i - of + 1); j <= i; j++) n += st.flag[j];
    st.alarm[i] = n >= need ? 1 : 0;
  }
  return last;
}

/* Alarm events so far: runs of alarm windows. Real if any window touches the seizure. */
function events(last) {
  const ev = []; let s = -1;
  for (let i = 0; i <= last + 1; i++) {
    const on = i <= last && st.alarm[i];
    if (on && s < 0) s = i;
    if (!on && s >= 0) { let real = false; for (let j = s; j < i; j++) if (REC.seizure_frac[j] > 0) real = true; ev.push({ s, e: i, real }); s = -1; }
  }
  return ev;
}

/* ---- canvases ---- */
function fit(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) {
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [g, r.width, r.height];
}

function sample(ch, n) {                               // n = sample number in the hour
  const i = Math.floor(n / 512), k = n % 512;
  return (X[i * WIN + ch * 512 + k] - D.in_zero) * D.in_scale;
}

function drawTrace(last) {
  const [g, w, h] = fit($("trace"));
  g.clearRect(0, 0, w, h);
  const t1 = Math.max(st.t, VIEW), t0 = t1 - VIEW, px = w / VIEW;
  const x = s => (s - t0) * px;
  // seizure as marked by the hospital
  if (SZ1 > t0 && SZ0 < t1) {
    g.fillStyle = "rgba(227,163,59,.10)";
    g.fillRect(Math.max(0, x(SZ0)), 0, Math.min(w, x(SZ1)) - Math.max(0, x(SZ0)), h);
  }
  // 4-second window grid, and the alarm state of each finished window
  for (let s = Math.ceil(t0 / WS) * WS; s <= t1; s += WS) {
    g.strokeStyle = LINE; g.lineWidth = 1; g.beginPath(); g.moveTo(x(s) + .5, 0); g.lineTo(x(s) + .5, h); g.stroke();
    const i = s / WS;
    if (i < N && i <= last && st.alarm[i]) { g.fillStyle = EMBER; g.fillRect(x(s), h - 4, WS * px, 4); }
  }
  // the window being listened to right now
  const cur = Math.floor(st.t / WS) * WS;
  if (st.t < DUR) { g.strokeStyle = "rgba(231,227,214,.5)"; g.setLineDash([3, 4]); g.strokeRect(x(cur) + .5, 4.5, WS * px - 1, h - 13); g.setLineDash([]); }
  // two electrodes
  const rows = [h * 0.28, h * 0.72], gain = h * 0.032;
  const n0 = Math.max(0, Math.floor(t0 * FS)), n1 = Math.min(N * 512, Math.floor(Math.min(st.t, DUR) * FS));
  const step = Math.max(1, Math.floor((n1 - n0) / (w * 2)));
  for (let ch = 0; ch < 2; ch++) {
    g.beginPath(); g.lineWidth = 1.1; g.strokeStyle = BONE;
    let first = true;
    for (let n = n0; n < n1; n += step) {
      const yy = rows[ch] - Math.max(-6.5, Math.min(6.5, sample(ch, n))) * gain;
      const xx = x(n / FS);
      first ? g.moveTo(xx, yy) : g.lineTo(xx, yy); first = false;
    }
    g.stroke();
    g.fillStyle = MOSS; g.font = "12px ui-monospace, Menlo, monospace"; g.fillText(D.channels[ch], 8, rows[ch] - h * 0.17);
  }
  if (SZ1 > t0 && SZ0 < t1) { g.fillStyle = EMBER; g.font = "500 11px 'Instrument Sans', system-ui"; g.fillText("SEIZURE, AS MARKED BY THE HOSPITAL", Math.max(8, x(SZ0) + 8), h - 12); }
}

function drawHour(last) {
  const [g, w, h] = fit($("hour"));
  g.clearRect(0, 0, w, h);
  const top = 18, base = h - 22, px = w / DUR;
  // score axis: 0.25 at base, 0.65 at top (scores in this hour stay inside it)
  const LO = 0.25, HI = 0.65;
  const y = p => base - Math.max(0, Math.min(1, (p - LO) / (HI - LO))) * (base - top);
  if (HAS_SZ) g.fillStyle = "rgba(227,163,59,.16)", g.fillRect(SZ0 * px, top, Math.max(2, (SZ1 - SZ0) * px), base - top);
  const bw = Math.max(1, WS * px - (WS * px > 3 ? 0.6 : 0));
  for (let i = 0; i <= last; i++) {
    const p = toProb(st.q[i]);
    g.fillStyle = st.flag[i] ? EMBER : "rgba(142,155,138,.55)";
    g.fillRect(i * WS * px, y(p), bw, base - y(p));
  }
  // threshold
  g.strokeStyle = BONE; g.setLineDash([4, 4]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, Math.round(y(TH)) + .5); g.lineTo(w, Math.round(y(TH)) + .5); g.stroke(); g.setLineDash([]);
  g.fillStyle = MOSS; g.font = "11px ui-monospace, Menlo, monospace";
  g.fillText(`alarm level ${TH.toFixed(2)}`, 6, y(TH) - 6);
  g.textAlign = "right"; g.fillText(`score axis ${LO} to ${HI}`, w - 6, base - 6); g.textAlign = "left";
  // alarms
  for (const ev of events(last)) {
    const xx = ev.s * WS * px;
    g.fillStyle = ev.real ? EMBER : BONE;
    g.beginPath(); g.moveTo(xx, top - 2); g.lineTo(xx - 5, top - 11); g.lineTo(xx + 5, top - 11); g.closePath(); g.fill();
  }
  // baseline, minutes, playhead
  g.strokeStyle = LINE; g.beginPath(); g.moveTo(0, base + .5); g.lineTo(w, base + .5); g.stroke();
  g.fillStyle = MOSS;
  for (let m = 0; m <= 60; m += 10) { const xx = m * 60 * px; g.fillText(`${m} min`, Math.min(w - 40, Math.max(0, xx - (m ? 14 : 0))), h - 6); }
  const ph = Math.min(st.t, DUR) * px;
  g.fillStyle = BONE; g.fillRect(Math.round(ph), top - 14, 1, base - top + 14);
}

function updateText(last) {
  $("clock").textContent = `${fmt(st.t)} / ${fmt(DUR)}`;
  const i = last;
  const p = i >= 0 ? toProb(st.q[i]) : null;
  $("score").textContent = p == null ? "–" : p.toFixed(2);
  $("meter").style.width = p == null ? "0%" : `${(p * 100).toFixed(1)}%`;
  $("meter").classList.toggle("e", p != null && p >= TH);
  const on = i >= 0 && st.alarm[i];
  const s = $("state");
  s.textContent = on ? "Alarm" : "Listening";
  s.classList.toggle("on", !!on);
  const ev = events(last), real = ev.filter(e => e.real), fa = ev.length - real.length;
  $("n-win").textContent = (last + 1).toLocaleString();
  $("n-alarm").textContent = ev.length;
  $("n-fa").textContent = fa;
  $("n-ms").textContent = st.runs ? (st.ms / st.runs).toFixed(2) : "–";
  $("n-same").textContent = st.runs ? `${st.same.toLocaleString()} of ${st.runs.toLocaleString()}` : "–";
  let msg;
  if (!HAS_SZ) {
    const f = ev.filter(e => !e.real);
    msg = f.length ? `${f.length === 1 ? "A false alarm" : f.length + " false alarms"} so far, the first at ${fmt((f[0].s + 1) * WS)}. Nobody was having a seizure. The model heard something in these two channels that looked like one to it.`
                   : "No seizure in this hour. Any alarm the detector raises here is a false one. Let it play, or skip ahead.";
  } else if (real.length) {
    const at = (real[0].s + 1) * WS;                    // alarm sounds when its window ends
    msg = `The alarm sounded at ${fmt(at)}, ${Math.round(at - SZ0)} seconds after the seizure began. The hospital's record says it lasted ${SZ1 - SZ0} seconds.`;
  } else if (st.t >= SZ0) msg = "The seizure has started. The model has to hear two of three windows above the alarm level before it calls for help.";
  else msg = `Nothing yet. The hospital marked a seizure at ${fmt(SZ0)}. Skip ahead, or let it play.`;
  $("msg").textContent = msg;
}

let lastFrame = null;
function frame(now) {
  if (st.playing) {
    if (lastFrame != null) st.t = Math.min(DUR, st.t + (now - lastFrame) / 1000 * st.speed);
    if (st.t >= DUR) setPlaying(false);
  }
  lastFrame = now;
  const last = catchUp(st.t);
  drawTrace(last); drawHour(last); updateText(last);
  requestAnimationFrame(frame);
}

function setPlaying(on) {
  st.playing = on;
  $("play").textContent = on ? "Pause" : (st.t >= DUR ? "Play again" : "Play");
  $("play").setAttribute("aria-pressed", on);
}
$("play").addEventListener("click", () => { if (st.t >= DUR) st.t = 0; setPlaying(!st.playing); });
$("skip").addEventListener("click", () => { st.t = JUMP; setPlaying(true); });
document.querySelectorAll("[data-rec]").forEach(b => b.addEventListener("click", () => load(+b.dataset.rec)));
document.querySelectorAll("[data-speed]").forEach(b => b.addEventListener("click", () => {
  st.speed = +b.dataset.speed;
  document.querySelectorAll("[data-speed]").forEach(o => o.setAttribute("aria-pressed", o === b));
}));
$("hour").addEventListener("click", e => {
  const r = e.currentTarget.getBoundingClientRect();
  st.t = Math.max(0, Math.min(DUR, (e.clientX - r.left) / r.width * DUR));
});
const lens = $("lens");
if (lens) lens.addEventListener("change", () => document.querySelectorAll("details.work").forEach(d => d.open = lens.checked));

// ?t=3010 starts at that second (handy for screenshots and for linking to the seizure)
document.querySelector(".gauge .th").style.left = `${TH * 100}%`;
load(+new URLSearchParams(location.search).get("rec") || 0);
const qt = +new URLSearchParams(location.search).get("t");
if (qt > 0) st.t = Math.min(DUR, qt);
if (new URLSearchParams(location.search).get("play") === "1") setPlaying(true);
requestAnimationFrame(frame);
}
