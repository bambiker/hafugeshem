// הפוגשם: point nowcast in the browser from the published radar frames and motion field.
const HORIZON = 90;          // minutes ahead
const RADIUS = 2;            // px around the point (~1.2 km)
// probability = wet fraction of the latest frame within this radius (px, ~0.6 km) of the trajectory origin;
// radius per lead time chosen to minimise the Brier score on IMS frames (well calibrated: 70% means rain ~70% of the time)
const PROB_R = { 0: 1, 5: 2, 10: 4, 15: 6, 20: 6, 25: 8, 30: 10, 35: 10, 40: 13, 45: 16, 50: 20, 55: 25 };
const probRadius = m => PROB_R[m] ?? 30;
const TEL_AVIV = [32.0853, 34.7818];

// analytics events for Google Tag Manager (custom-event triggers with these names)
const track = (event, data) => { try { (window.dataLayer = window.dataLayer || []).push({ event, ...data }); } catch (e) {} };

// start from the last place the user looked at (if any), not Tel Aviv
function savedPoint() {
  try {
    const p = JSON.parse(localStorage.getItem("point"));
    if (p && isFinite(p.lat) && isFinite(p.lon)) return { lat: p.lat, lon: p.lon, name: String(p.name || "").replace(/^המיקום שלי \((.*)\)$/, "$1") || "המקום ששמרתם" };
  } catch (e) {}
  return { lat: TEL_AVIV[0], lon: TEL_AVIV[1], name: "תל אביב" };
}
// the visit always opens at the user's own location; the last place picked on the map (the children's, say) stays one tap
// away, with its weather on the button. here: the user's location once known. other: the picked place, kept on the device
const isMine = p => /^המיקום שלי/.test(p.name || "");
let here = null, other = null;
try {
  other = JSON.parse(localStorage.getItem("other") || "null");
  if (!localStorage.getItem("other")) { const p = JSON.parse(localStorage.getItem("point")); if (p && !isMine(p)) other = p; }   // picked before this button existed
  if (!other || !isFinite(other.lat) || !isFinite(other.lon) || !other.name) other = null;
} catch (e) {}
function saveOther(p) { other = p && { lat: p.lat, lon: p.lon, name: p.name }; try { localStorage.setItem("other", JSON.stringify(other)); } catch (e) {} }
function savePoint() { try { localStorage.setItem("point", JSON.stringify(point)); } catch (e) {} }
let META, FRAMES = [], point = savedPoint();
let map, overlay, marker, frameIdx = 0, playTimer = null;

const mercY = lat => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI / 180) / 2));
function toPx(lat, lon) {
  const { N, S, E, W } = META.bounds, [w, h] = META.size;
  return [(lon - W) / (E - W) * w, (mercY(N) - mercY(lat)) / (mercY(N) - mercY(S)) * h];
}
function toLatLon(x, y) {
  const { N, S, E, W } = META.bounds, [w, h] = META.size;
  const my = mercY(N) - y / h * (mercY(N) - mercY(S));
  return [(2 * Math.atan(Math.exp(my)) - Math.PI / 2) * 180 / Math.PI, W + x / w * (E - W)];
}

// "YYYY-MM-DDTHH:MM:00" (Israel local time) <-> minutes on a naive clock
const parseLocal = s => Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10), +s.slice(11, 13), +s.slice(14, 16)) / 60000;
const hhmm = mins => { const d = new Date(mins * 60000); return String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0"); };
function nowIsrael() {
  const p = Object.fromEntries(new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Jerusalem", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23" })
    .formatToParts(new Date()).map(x => [x.type, x.value]));
  return parseLocal(`${p.year}-${p.month}-${p.day}T${p.hour}:${p.minute}:00`);
}

function greyOf(img) {                                   // the grey values of a picture
  const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const px = new Uint32Array(g.getImageData(0, 0, c.width, c.height).data.buffer), out = new Uint8Array(px.length);
  for (let i = 0; i < out.length; i++) out[i] = px[i];      // the lowest byte: red
  return out;
}

async function loadFrame(f) {
  const img = new Image();
  img.src = f.file;
  await img.decode();
  const lv = greyOf(img);
  return new MapFrame({ time: parseLocal(f.time), file: f.file, lv }, img.width, img.height);
}

// one map picture. The amounts and the coloured image are made only when first needed: making them for all the
// frames at once froze slow phones for seconds
class MapFrame {
  constructor(o, w, h) { Object.assign(this, o); this.w = w; this.h = h; this.table = Float32Array.from([0, ...META.levels_mm]); }
  // mm/h at a pixel. Single precision matters: nine times 0.2 in double precision averages to just under 0.2
  mm(i) { return this.table[this.lv[i]]; }
  get url() { return this._url || (this._url = colorize(this.pinned || this.lv, this.w, this.h)); }
  pin(lv) { this.pinned = lv; this._url = null; }        // the same picture with the patch around the chosen place
}
const nextTurn = () => new Promise(r => setTimeout(r, 0));   // lets the page draw and answer touches between steps

// the learned forecast: rain probability per lead on the coarse grid (one grey PNG, leads stacked), and the
// threshold above which it means rain. Up to 60 minutes it decides rain or dry on the map and at the pin.
let LEARN = null;
async function loadLearned(meta) {
  const L = meta.learned;
  if (!L) return null;
  const img = new Image(); img.src = L.file; await img.decode();
  return { ...L, P: greyOf(img) };
}
function learnedP(lead, x, y, cls = 0) {  // probability (0..1) of a class at a full-size pixel, bilinear
  if (!LEARN) return null;
  const k = LEARN.leads.indexOf(lead);
  if (k < 0) return null;
  const { w, h, ds, P } = LEARN, o = (cls * LEARN.leads.length + k) * w * h;
  const fx = Math.min(Math.max(x / ds - 0.5, 0), w - 1.001), fy = Math.min(Math.max(y / ds - 0.5, 0), h - 1.001);
  const i = Math.floor(fx), j = Math.floor(fy), ax = fx - i, ay = fy - j, q = o + j * w + i;
  return (P[q] * (1 - ax) * (1 - ay) + P[q + 1] * ax * (1 - ay) + P[q + w] * (1 - ax) * ay + P[q + w + 1] * ax * ay) / 255;
}
const learnedRain = (lead, x, y) => { const p = learnedP(lead, x, y); return p === null ? null : p >= LEARN.thr[LEARN.leads.indexOf(lead)]; };
// intensity: 0 dry, 1 rain, then each stronger class (META.learned.classes_mm; each needs the ones below it)
function learnedClass(lead, x, y) {
  const n = LEARN.classes || 1, k = LEARN.leads.indexOf(lead);
  let c = 0;
  while (c < n && learnedP(lead, x, y, c) >= (LEARN.thr_k ? LEARN.thr_k[c][k] : LEARN.thr[k])) c++;
  return c;
}
// an amount inside class c: the moved radar's own amount when it has one, kept between the class bounds and
// never above the strongest rain on the radar now (so no invented downpours); otherwise the middle of the class
function classAmount(c, a) {
  const B = LEARN.classes_shown_mm;
  if (!B || !c) return c ? Math.max(a, 0.5) : 0;
  const top = Math.max(B[B.length - 1], LEARN.max_now_mm || 0);
  const lo = Math.max(B[c - 1], META.rain_mm), hi = c < B.length ? B[c] : top;
  if (a >= META.rain_mm) return Math.min(Math.max(a, lo), Math.max(lo, hi * 0.999));
  return c < B.length ? Math.sqrt(lo * hi) : lo;
}
const levelOf = a => { let l = 0; for (let i = 0; i < META.levels_mm.length; i++) if (a >= META.levels_mm[i] - 1e-6) l = i + 1; return l; };

function colorize(lv, w, h) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"), out = g.createImageData(w, h);
  const px = new Uint32Array(out.data.buffer), rgba = new Uint32Array(256);      // alpha, blue, green, red
  META.levels_mm.forEach((v, k) => { const s = META.colors[String(v)] || META.colors[v.toFixed(1)], [r, gg, b] = [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16));
                                     rgba[k + 1] = ((200 << 24) | (b << 16) | (gg << 8) | r) >>> 0; });
  for (let i = 0; i < px.length; i++) px[i] = rgba[lv[i]];
  g.putImageData(out, 0, 0);
  return c.toDataURL();
}

function motionAt(x, y) {
  const { cy, cx, stride, u, v } = META.motion;
  const fy = Math.min(Math.max((y - cy[0]) / stride, 0), cy.length - 1.0001);
  const fx = Math.min(Math.max((x - cx[0]) / stride, 0), cx.length - 1.0001);
  const i = Math.floor(fy), j = Math.floor(fx), ay = fy - i, ax = fx - j;
  const bl = A => A[i][j] * (1 - ay) * (1 - ax) + A[i + 1][j] * ay * (1 - ax) + A[i][j + 1] * (1 - ay) * ax + A[i + 1][j + 1] * ay * ax;
  return [bl(u), bl(v)];
}

function rainAt(frame, x, y) {
  const [w, h] = META.size, xi = Math.round(x), yi = Math.round(y);
  if (xi < RADIUS || yi < RADIUS || xi >= w - RADIUS || yi >= h - RADIUS) return NaN;
  let s = 0, n = 0;
  for (let dy = -RADIUS; dy <= RADIUS; dy++) for (let dx = -RADIUS; dx <= RADIUS; dx++) { s += frame.mm((yi + dy) * w + xi + dx); n++; }
  return s / n;
}

function wetFrac(frame, x, y, r) {
  // share of rainy pixels in a (2r+1)^2 box, and the mean rain rate of those rainy pixels
  const [w, h] = META.size, xi = Math.round(x), yi = Math.round(y);
  if (xi < 0 || yi < 0 || xi >= w || yi >= h) return { p: NaN, wm: NaN };
  let wet = 0, n = 0, s = 0;
  for (let yy = Math.max(0, yi - r); yy <= Math.min(h - 1, yi + r); yy++)
    for (let xx = Math.max(0, xi - r); xx <= Math.min(w - 1, xi + r); xx++) {
      n++; const v = frame.mm(yy * w + xx); if (v >= META.rain_mm) { wet++; s += v; }
    }
  return { p: wet / n, wm: wet ? s / wet : 0 };
}

// the forecast is the area method: rain is expected when enough of the area around the place the rain comes
// from is wet (the share needed drops with the lead time, as the forecast gets vaguer). It beat the plain moved
// radar from 15 minutes on over a whole month of data. Same thresholds as verify.NB_T.
const NB_T = m => m <= 15 ? 0.4 : m <= 35 ? 0.3 : 0.2;
const SHORT_LEAD = 10;

// "maybe a drizzle": no rain expected, but the chance is at least 0.3 of its limit, or the radar has any rain within
// 12 px (~7 km) of where this place's weather comes from. Against the gauges (17/11-29/12/2026, the coming hour): when
// neither holds they got rain in 1.7% of the cases, when one does in 27%; "dry" alone was 9% (gauge_forecast_ml.py --drizzle)
const DRIZZLE_P = 0.3, DRIZZLE_PX = 12, DRIZZLE_MIN = 60;
function anyRain(frame, x, y, r) {
  const [w, h] = META.size, xi = Math.round(x), yi = Math.round(y);
  for (let yy = Math.max(0, yi - r); yy <= Math.min(h - 1, yi + r); yy++)
    for (let xx = Math.max(0, xi - r); xx <= Math.min(w - 1, xi + r); xx++) if (frame.mm(yy * w + xx) > 0) return true;
  return false;
}

function forecast(lat, lon) {
  const last = FRAMES[FRAMES.length - 1];
  let [x, y] = toPx(lat, lon);
  const [x0, y0] = [x, y];
  const out = [];
  for (let m = 0; m <= HORIZON; m++) {
    if (m % 5 === 0) {
      const r = rainAt(last, x, y), { p, wm } = wetFrac(last, x, y, probRadius(m));
      // the learned model, up to 60 minutes; beyond, its 60-minute answer holds (switching method there made
      // false breaks right at 65 minutes)
      const lastL = LEARN ? LEARN.leads[LEARN.leads.length - 1] : 0;
      const lr = m > 0 ? learnedRain(Math.min(m, lastL), x0, y0) : null;
      const maybe = m > 0 && m <= DRIZZLE_MIN && !isNaN(r) && ((lr === null ? p / NB_T(m)
        : learnedP(m, x0, y0) / LEARN.thr[LEARN.leads.indexOf(m)]) >= DRIZZLE_P || anyRain(last, x, y, DRIZZLE_PX));
      if (lr !== null && !isNaN(r)) {
        const shown = lr ? classAmount(Math.max(1, learnedClass(Math.min(m, lastL), x0, y0)), r >= META.rain_mm ? r : wm) : Math.min(r, META.rain_mm * 0.8);
        out.push({ t: last.time + m, r: shown, p, rain: lr, onPin: lr, maybe,
                   margin: learnedP(Math.min(m, lastL), x0, y0) - LEARN.thr[LEARN.leads.indexOf(Math.min(m, lastL))] });
        const [vx, vy] = motionAt(x, y); x -= vx; y -= vy;
        continue;
      }
      // now (m = 0) is what the radar shows; ahead, the area method decides, and the bar shows the rain rate:
      // where it rains, the moved radar's rate or the mean of the rainy pixels around; where dry, below the line
      // up to 10 minutes the moved radar itself wins (whole month: 61% vs 56% at 5 min), from 15 on the area method
      const rain = m <= SHORT_LEAD ? r >= META.rain_mm : p >= NB_T(m);
      const shown = isNaN(r) ? NaN : rain ? Math.max(r, wm) : Math.min(r, META.rain_mm * 0.8);
      out.push({ t: last.time + m, r: m === 0 ? r : shown, p, rain, maybe, onPin: r >= META.rain_mm });
    }
    const [vx, vy] = motionAt(x, y);   // backward trajectory, one minute per step
    x -= vx; y -= vy;
  }
  // the minute the rain starts or stops, between two 5-minute points: where the chance crosses its limit, or the middle
  // when it is not known. On 28/12/2026 it was 9% (start) and 20% (end) closer than the 5-minute point after the change
  for (let i = 1; i < out.length; i++) {
    const a = out[i - 1], b = out[i];
    if (a.rain === b.rain) continue;
    const u = Math.abs(a.margin), v = Math.abs(b.margin);
    b.at = Math.round(a.t + (b.t - a.t) * (u + v > 0 ? u / (u + v) : 0.5));
  }
  return out;
}

function observed(lat, lon) {
  const [x, y] = toPx(lat, lon);
  return FRAMES.slice(-7).map(f => ({ t: f.time, r: rainAt(f, x, y) }));
}

const motionMeasured = () => META.motion.measured.some(r => r.some(Boolean));

function kmh(lat, lon) {
  const [x, y] = toPx(lat, lon), [vx, vy] = motionAt(x, y), { N, S, E, W } = META.bounds, [w, h] = META.size;
  const kx = (E - W) / w * 111.32 * Math.cos(lat * Math.PI / 180), ky = (N - S) / h * 110.57;
  const spd = Math.hypot(vx * kx, vy * ky) * 60;
  const from = (Math.atan2(-vx * kx, vy * ky) * 180 / Math.PI + 360) % 360;
  const names = ["צפון", "צפון־מזרח", "מזרח", "דרום־מזרח", "דרום", "דרום־מערב", "מערב", "צפון־מערב"];
  return { spd, from, name: names[Math.floor((from + 22.5) / 45) % 8] };
}

// returns { state: "rain" | "dry" | "none", label, big, detail, sentence (for sharing) }
// how hard it rains, from the (composite-corrected) mm/h; null when the amount is unknown or tiny
function strength(mm) {
  if (!(mm >= 0.2)) return null;
  if (mm < 1) return { word: "טפטוף", rains: "מטפטף", emoji: "🌦️" };
  if (mm < 3) return { word: "גשם קל", rains: "יורד גשם קל", emoji: "🌧️" };
  if (mm < 8) return { word: "גשם בינוני", rains: "יורד גשם בינוני", emoji: "🌧️" };
  if (mm < 25) return { word: "גשם חזק", rains: "יורד גשם חזק", emoji: "⛈️" };
  return { word: "מבול", rains: "יורד מבול", emoji: "⛈️" };
}
// the colours of the map with the words of the forecast, from the same limits (strength). The two strongest colours
// (100 mm/h and up) are left out: they are hardly ever seen
function drawScale() {
  const el = document.getElementById("rainscale"), L = META.levels_mm.filter(v => v < 100), words = [];
  const col = v => META.colors[String(v)] || META.colors[v.toFixed(1)];
  for (const v of L) {
    const w = strength(Math.max(v, 0.2)).word.replace("גשם ", "");
    if (words.length && words[words.length - 1].w === w) words[words.length - 1].n++; else words.push({ w, n: 1 });
  }
  el.innerHTML = `<div class="bar" aria-hidden="true">${L.map(v => `<i style="background:${col(v)}"></i>`).join("")}</div>`
    + `<div class="words">${words.map(x => `<span style="flex:${x.n} 0 0">${x.w}</span>`).join("")}</div>`;
  el.hidden = false;
}
// the strongest rain in the wet spell that starts at future[i] (first 20 minutes of it)
function spellPeak(future, i) {
  let peak = NaN;
  for (let j = i; j < future.length && future[j].rain && future[j].t - future[i].t <= 20; j++)
    if (!isNaN(future[j].r)) peak = isNaN(peak) ? future[j].r : Math.max(peak, future[j].r);
  return peak;
}

// no rain coming on the radar: when ECMWF expects the next rain at this place (nwp.py outlook), or that it has none
function nextRain(p, now) {
  const o = META.outlook; if (!o || !o.hours) return null;
  const near = (a, v) => { let b = 0; a.forEach((x, i) => { if (Math.abs(x - v) < Math.abs(a[b] - v)) b = i; }); return b; };
  const i = near(o.lats, p.lat), j = near(o.lons, p.lon);
  if (Math.abs(o.lats[i] - p.lat) > 0.3 || Math.abs(o.lons[j] - p.lon) > 0.3) return null;   // outside its grid
  const h = o.hours[i * o.lons.length + j]; if (!h) return null;
  const k = h[0] ?? h[1];
  if (k === null) return { none: true };
  // a drizzle (at least 6 hours) before the rain itself is mentioned too
  return { t: parseLocal(o.t0) + k * 60, before: h[0] !== null && h[1] !== null && h[0] - h[1] >= 6 ? parseLocal(o.t0) + h[1] * 60 : null, drizzle: h[0] === null, soon: parseLocal(o.t0) + k * 60 - now < 180 };
}
function dayPart(t, now) {   // "היום בערב", "מחר בבוקר", "יום ראשון בלילה"
  const d = new Date(t * 60000), h = d.getUTCHours(), days = Math.floor(t / 1440) - Math.floor(now / 1440);
  const part = h < 5 ? "לפנות בוקר" : h < 11 ? "בבוקר" : h < 16 ? "בצהריים" : h < 18 ? "אחה\"צ" : h < 21 ? "בערב" : "בלילה";
  if (days <= 0) return h >= 21 ? "הלילה" : "היום " + part;
  if (days === 1) return "מחר " + part;
  // "next" when a Saturday is passed on the way (on a Sunday, Friday is this Friday) and the same day last week is nearer
  // than the coming one (on a Wednesday, "Tuesday" alone sounds like yesterday; on a Friday, "Sunday" is clear)
  const next = days >= 4 && (days >= 7 || d.getUTCDay() < new Date(now * 60000).getUTCDay());
  return "יום " + ["ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"][d.getUTCDay()] + (next ? " הבא " : " ") + part;
}
// the same inside a sentence, with the date when it is two days ahead or more: "ביום שלישי הבא בערב (5/1)"
function onDay(t, now) {
  const d = new Date(t * 60000);
  return dayPart(t, now).replace(/^יום/, "ביום") + (Math.floor(t / 1440) - Math.floor(now / 1440) >= 2 ? ` (${d.getUTCDate()}/${d.getUTCMonth() + 1})` : "");
}
function dryVerdict(now, p) {
  const base = { state: "dry", brief: "☀️ יבש", label: "☀️ יבש עכשיו" }, n = nextRain(p, now);
  if (!n) return { ...base, big: "שקט באופק", detail: "לא רואים גשם בשעה הקרובה. אפשר לצאת בראש שקט 😎",
                   sentence: "יבש, ולא צפוי גשם בשעה הקרובה" };
  if (n.none) return { ...base, big: "אין גשם באופק", detail: "לא צפוי גשם בימים הקרובים. אפשר לצאת בראש שקט 😎",
                       sentence: "יבש, ולא צפוי גשם בימים הקרובים" };
  const what = n.drizzle ? "טפטוף" : "גשם", clear = "בשעה הקרובה לא צפוי גשם. ";
  if (n.soon) return { ...base, label: `🌤️ יבש עכשיו · ייתכן ${what} בהמשך`, big: "אולי בשעות הקרובות",
                       detail: clear + `ייתכן ${what} אחרי זה, אז כדאי להציץ פה שוב ☂️`,
                       sentence: `יבש בשעה הקרובה. ייתכן ${what} אחרי זה` };
  const when = dayPart(n.t, now), at = onDay(n.t, now);
  return { ...base, label: `☀️ יבש עכשיו · ה${what} הבא`, big: when,
           detail: clear + `ה${what} הבא צפוי להתחיל ${at}` + (n.t - now < 1440 ? `, בערך ב־${hhmm(n.t)}` : "") +
             (n.before === null ? " 😎" : `. ייתכן טפטוף קל כבר ${onDay(n.before, now)} ☂️`),
           sentence: `יבש עכשיו. ה${what} הבא צפוי ${at}` };
}

// not "dry": a drizzle is often too weak for the radar, so it may even be falling now
function drizzleVerdict(now, p) {
  const n = nextRain(p, now), later = n && !n.none && !n.soon && !n.drizzle;
  return { state: "dry", brief: "🌦️ אולי טפטוף", label: "🌦️ לא צפוי גשם של ממש", big: "ייתכן טפטוף קל",
           detail: "אולי יטפטף קצת, אז כדאי שתהיה מטרייה בתיק ליתר ביטחון ☂️" + (later ? ` הגשם הבא צפוי להתחיל ${onDay(n.t, now)}.` : ""),
           sentence: "לא צפוי גשם של ממש, אבל ייתכן טפטוף קל" };
}

function verdict(fc, now, place = point) {   // brief: a few words for the button of the other place
  const wet = p => p.rain;
  const future = fc.filter(p => p.t >= now - 2);
  if (!future.length)
    return { state: "none", label: "😴 המכ\"ם קצת מנמנם", big: "רגע…", detail: "הנתונים האחרונים ישנים מדי בשביל תחזית. נסו לרענן עוד כמה דקות.", sentence: "נתוני המכ\"ם לא עדכניים כרגע" };
  if (future.every(p => isNaN(p.r)))
    return { state: "none", label: "🛰️ מחוץ לטווח", big: "אין נתונים", detail: "המקום הזה רחוק מדי מהמכ\"ם. נסו מקום קרוב יותר.", sentence: "אין נתוני מכ\"ם למקום הזה" };
  const at = p => Math.max(p.at ?? p.t, Math.round(now));                  // to the minute, never in the past
  const inMin = p => Math.max(0, Math.round(at(p) - now));
  const minsText = m => m <= 1 ? "ממש עוד רגע" : `בעוד ${m} דק'`;
  if (wet(future[0])) {
    const st = strength(spellPeak(future, 0));
    const nowLabel = st ? `${st.emoji} ${st.rains} עכשיו` : "☔ יורד עכשיו";
    const nowSent = st ? st.rains : "יורד גשם";
    const wetAfter = q => future.find(p => p.t > q.t && wet(p));
    const stop = future.find((p, i) => !wet(p) && wet(future[i - 1]) && !(wetAfter(p) && at(wetAfter(p)) - at(p) < 3));   // a minute or two is no break
    if (!stop) return { state: "rain", brief: `${st ? st.emoji : "☔"} ${st ? st.word : "גשם"} עכשיו`, label: nowLabel, big: "אין הפוגה באופק", detail: "נראה שהגשם נשאר איתנו לפחות שעה. מטרייה, מגפיים ותה חם ☕",
                        sentence: `${nowSent}, ולא צפויה הפסקה בשעה הקרובה` };
    const back = wetAfter(stop);
    const last = future[future.length - 1];
    const detail = `בערך ב־${hhmm(at(stop))}. ` + (back
      ? `אחר כך יש חלון יבש של כ־${at(back) - at(stop)} דק' (עד ${hhmm(at(back))}) – זה הזמן לצאת 🏃`
      : `ואז יבש לפחות עד ${hhmm(last.t)} 🎉`);
    return { state: "rain", brief: `${st ? st.emoji : "☔"} ${st ? st.word : "גשם"} עכשיו`, label: `${nowLabel} · ההפוגה מתקרבת`, big: minsText(inMin(stop)), detail,
             sentence: `${nowSent}. צפוי להיפסק בעוד כ־${inMin(stop)} דקות (${hhmm(at(stop))})` + (back ? `, וחוזר בערך ב־${hhmm(at(back))}` : "") };
  }
  const next = future.find(p => wet(p));
  const nst = next ? strength(spellPeak(future, future.indexOf(next))) : null;
  const coming = nst ? nst.word : "גשם";
  // the area method can expect rain while the moved radar (the map) passes just by: then say "in the area"
  let near = false;
  if (next) { near = true; const i0 = future.indexOf(next);
    for (let j = i0; j < future.length && future[j].rain && future[j].t - next.t <= 20; j++) if (future[j].onPin) near = false; }
  if (!next) return future.some(p => p.maybe) ? drizzleVerdict(now, place) : dryVerdict(now, place);
  if (near) return { state: "dry", brief: `🌧️ אולי ${coming} ${minsText(inMin(next))}`, label: "🌤️ יבש עכשיו · ייתכן גשם באזור", big: minsText(inMin(next)),
           detail: `בערך ב־${hhmm(at(next))} יהיה גשם בסביבה, לא בטוח שבדיוק אצלכם. ` + (inMin(next) >= 15
             ? `יש לכם לפחות ${inMin(next)} דק' יבשות 🏃` : "ליציאה קצרה – עדיף למהר ☂️"),
           sentence: `יבש עכשיו. ייתכן גשם באזור בעוד כ־${inMin(next)} דקות (${hhmm(at(next))})` };
  return { state: "dry", brief: `${nst ? nst.emoji : "🌧️"} ${coming} ${minsText(inMin(next))}`, label: `🌤️ יבש עכשיו · ${coming} בדרך`, big: minsText(inMin(next)),
           detail: `בערך ב־${hhmm(at(next))}. ` + (inMin(next) >= 15
             ? `יש לכם כ־${inMin(next)} דק' יבשות – אם צריך לצאת, עכשיו זה הזמן 🏃`
             : `נשארו רק כ־${inMin(next)} דק': ליציאה קצרה – רוצו! אחרת עדיף לחכות להפוגה ☕`),
           sentence: `יבש עכשיו. ${coming} צפוי בעוד כ־${inMin(next)} דקות (${hhmm(at(next))})` };
}

function draw(obs, fc, now) {
  // bars = rain intensity every 5 minutes (gray = measured, blue = rain expected, green = dry expected);
  // purple line = chance of rain. Left axis: mm/h (log scale); right axis: chance in %.
  const c = document.getElementById("chart"), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const F = (w, px) => `${w} ${px}px Rubik, system-ui`;
  const pts = [...obs.map(p => ({ ...p, past: true })), ...fc.slice(1)];   // the latest frame is a measurement too
  const t0 = pts[0].t - 2.5, t1 = pts[pts.length - 1].t + 2.5;
  const pad = { l: 46, r: 42, t: 24, b: 22 };
  const maxR = Math.max(2, ...pts.map(p => p.r || 0));
  const yv = r => H - pad.b - Math.log1p(r) / Math.log1p(maxR) * (H - pad.t - pad.b);
  const xv = t => pad.l + (t - t0) / (t1 - t0) * (W - pad.l - pad.r);
  const bw = Math.max(3, (W - pad.l - pad.r) / pts.length - 2);
  const lastT = obs[obs.length - 1].t;
  // past | forecast zones
  const split = xv(lastT + 2.5);
  g.fillStyle = "#f5f3ff"; g.fillRect(split, pad.t - 16, W - pad.r - split, H - pad.b - pad.t + 16);
  g.font = F(600, 11.5); g.textAlign = "center";
  g.fillStyle = "#94a3b8"; g.fillText("מה היה", (pad.l + split) / 2 - 10, pad.t - 5);
  g.fillStyle = "#6d28d9"; g.fillText("תחזית", (split + W - pad.r) / 2 + 10, pad.t - 5);
  // axis titles
  g.save(); g.translate(12, (pad.t + H - pad.b) / 2); g.rotate(-Math.PI / 2);
  g.fillStyle = "#475569"; g.font = F(600, 11); g.fillText('מ"מ לשעה', 0, 0); g.restore();
  g.save(); g.translate(W - 6, (pad.t + H - pad.b) / 2); g.rotate(-Math.PI / 2);
  g.fillStyle = "#6d28d9"; g.font = F(600, 11); g.fillText("סיכוי לגשם", 0, 0); g.restore();
  // times under the bars: every 15, 30 or 60 minutes, whatever fits without touching, at round times
  g.font = F(400, 11);
  const perMin = (W - pad.l - pad.r) / (t1 - t0), need = g.measureText("00:00").width + 8;
  const every = [15, 30, 60].find(m => m * perMin >= need) || 120;
  // bars
  pts.forEach((p, i) => {
    if (!isNaN(p.r)) {
      g.fillStyle = p.past ? "#cbd5e1" : ((p.rain ?? p.r >= META.rain_mm) ? "#2563eb" : "#86efac");
      const top = yv(Math.max(p.r, 0.03));
      g.beginPath();
      if (g.roundRect) g.roundRect(xv(p.t) - bw / 2, top, bw, H - pad.b - top, [Math.min(3, bw / 2), Math.min(3, bw / 2), 0, 0]);
      else g.rect(xv(p.t) - bw / 2, top, bw, H - pad.b - top);
      g.fill();
    }
    if (p.t % every === 0) { g.fillStyle = "#64748b"; g.font = F(400, 11); g.fillText(hhmm(p.t), xv(p.t), H - 6); }
  });
  // rain threshold
  g.strokeStyle = "#94a3b8"; g.setLineDash([4, 3]); g.beginPath();
  g.moveTo(pad.l, yv(META.rain_mm)); g.lineTo(W - pad.r, yv(META.rain_mm)); g.stroke(); g.setLineDash([]);
  // now
  if (now >= t0 && now <= t1) {
    g.strokeStyle = "#ef4444"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(xv(now), pad.t - 2); g.lineTo(xv(now), H - pad.b); g.stroke(); g.lineWidth = 1;
    g.font = F(700, 10.5); g.textAlign = "center";
    const tw = g.measureText("עכשיו").width + 10;
    g.fillStyle = "#ef4444"; g.beginPath();
    if (g.roundRect) g.roundRect(xv(now) - tw / 2, pad.t - 17, tw, 15, 7); else g.rect(xv(now) - tw / 2, pad.t - 17, tw, 15);
    g.fill(); g.fillStyle = "#fff"; g.fillText("עכשיו", xv(now), pad.t - 6);
  }
  // chance of rain (right axis)
  const pv = p => H - pad.b - p * (H - pad.t - pad.b);
  const fp = fc.filter(p => !isNaN(p.p));
  if (fp.length > 1) {
    g.strokeStyle = "#7c3aed"; g.lineWidth = 2.5; g.lineJoin = "round"; g.beginPath();
    fp.forEach((p, i) => i ? g.lineTo(xv(p.t), pv(p.p)) : g.moveTo(xv(p.t), pv(p.p))); g.stroke(); g.lineWidth = 1;
    g.fillStyle = "#5b21b6"; g.textAlign = "center"; g.font = F(600, 10.5);
    fp.forEach((p, i) => { if (i % 3 === 0 && i) g.fillText(Math.round(p.p * 100) + "%", xv(p.t), Math.max(pad.t + 24, pv(p.p) - 6)); });
    g.font = F(400, 10.5); g.textAlign = "left"; g.fillStyle = "#6d28d9";
    [0, 0.5, 1].forEach(q => g.fillText(q * 100 + "%", W - pad.r + 3, pv(q) + 4));
  }
  // left axis: mm/h
  g.textAlign = "right"; g.fillStyle = "#475569"; g.font = F(400, 10.5);
  [0.2, 1, 5, 20, 50].filter(v => v <= maxR * 1.05).forEach(v => g.fillText(String(v), pad.l - 4, yv(v) + 4));
}

// first visit with no location: ask clearly instead of silently showing Tel Aviv
let asking = false;
function showAsk(msg) {
  asking = true;
  document.getElementById("hero").className = "card hero ask";
  document.getElementById("ask").hidden = false;
  document.querySelector(".heroGrid").hidden = true;
  document.getElementById("where").textContent = "";
  document.getElementById("locate").hidden = true; const box = document.getElementById("there"); if (box) box.hidden = true;
  document.getElementById("askmsg").textContent = msg || "";
  if (marker) marker.setOpacity(0);
}
function stopAsking() {
  if (!asking) return;
  asking = false;
  document.getElementById("ask").hidden = true;
  document.querySelector(".heroGrid").hidden = false;
  document.getElementById("locate").hidden = false;
  if (marker) marker.setOpacity(1);
}

// the two buttons under the place's name: here | the other place and its weather. With no other place, or no known
// location to switch from, only the location button
function drawPlaces(now) {
  const box = document.getElementById("there"); if (!box) return;           // an older page kept by the browser
  const two = !!(here && other), mine = isMine(point), loc = document.getElementById("locate");
  // the button of the place not shown now says its weather and how hard it rains, from the same forecast as the big
  // text (the exact one, not the cells drawn on the map)
  const say = p => { const b = verdict(forecast(p.lat, p.lon), now, p).brief; return b ? ` · ${b}` : ""; };
  loc.textContent = two ? "📍 כאן" + (mine ? "" : say(here)) : "📍 למיקום שלי";
  loc.classList.toggle("on", two && mine);
  box.hidden = !two; box.parentNode.classList.toggle("two", two);
  if (!two) return;
  box.classList.toggle("on", !mine);
  document.getElementById("theregoname").textContent = mine ? other.name : point.name;
  document.getElementById("theregosay").textContent = mine ? say(other) : "";
}
function goTo(p) { point = p; savePoint(); map.setView([p.lat, p.lon], Math.max(map.getZoom(), 9), { animate: false }); update(); }

function update() {
  if (asking) return;
  const now = nowIsrael(), last = FRAMES[FRAMES.length - 1];
  const fc = forecast(point.lat, point.lon), obs = observed(point.lat, point.lon);
  const v = verdict(fc, now);
  window.lastSentence = v.sentence;
  document.getElementById("where").textContent = point.name;
  drawPlaces(now);
  document.getElementById("hero").className = "card hero " + v.state;
  document.getElementById("label").textContent = v.label;
  document.getElementById("big").textContent = v.big;
  document.getElementById("detail").textContent = v.detail;
  const age = Math.round(now - last.time);
  document.getElementById("sub").innerHTML = (age > 25
      ? `<span class="stale">⚠️ המכ"ם מ־${hhmm(last.time)}, לפני ${age} דק' – קצת ישן</span>`
      : `<span>📡 מכ"ם מ־${hhmm(last.time)} · לפני ${age} דק'</span>`) +
    ` <button id="refresh" title="בדיקה אם יש נתוני מכ&quot;ם חדשים">🔄 רענון</button>`;
  const k = kmh(point.lat, point.lon);
  // speeds come from the radar pictures: with no rain on the map there is nothing to measure (all zeros), and with no
  // rain within ~50 km there is nothing to tell about "your" rain
  const moving = motionMeasured(), near = moving && wetFrac(last, ...toPx(point.lat, point.lon), 80).p > 0.002;
  document.getElementById("motion").hidden = !near;
  document.getElementById("arrowtip").hidden = !moving;
  document.getElementById("motion").textContent = k.spd < 3 ? "💨 הגשם באזור שלכם כמעט עומד במקום"
    : `💨 הגשם באזור שלכם נוסע בכ־${k.spd.toFixed(0)} קמ"ש, ומגיע מ${k.name}`;
  draw(obs, fc, now);
  if (marker) marker.setLatLng([point.lat, point.lon]);
  pinCells();
}

// forecast maps for the next hour: the latest frame moved along the motion field (backward trajectories on a
// coarse grid, interpolated to every pixel), the same method as the point forecast
const MAP_FC_MIN = 60;
let FC_FRAMES = [];
const mapFrames = () => FRAMES.concat(FC_FRAMES);

async function makeForecastFrames(stale) {              // one frame at a time; null when newer data arrived meanwhile
  const last = FRAMES[FRAMES.length - 1], [w, h] = META.size, G = 8;
  const nx = Math.ceil(w / G) + 1, ny = Math.ceil(h / G) + 1;
  const X = new Float32Array(nx * ny), Y = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { X[j * nx + i] = i * G; Y[j * nx + i] = j * G; }
  const out = [];
  for (let m = 1; m <= MAP_FC_MIN; m++) {
    for (let k = 0; k < X.length; k++) { const [vx, vy] = motionAt(X[k], Y[k]); X[k] -= vx; Y[k] -= vy; }
    if (m % 5) continue;
    await nextTurn();
    if (stale()) return null;
    const lv = new Uint8Array(w * h), nz = new Float32Array(w * h), N0 = cellNoise(w, h);
    for (let y = 0; y < h; y++) {
      const fy = y / G, j = Math.floor(fy), ay = fy - j;
      for (let x = 0; x < w; x++) {
        const fx = x / G, i = Math.floor(fx), ax = fx - i, k = j * nx + i;
        const ox = Math.round(X[k] * (1 - ax) * (1 - ay) + X[k + 1] * ax * (1 - ay) + X[k + nx] * (1 - ax) * ay + X[k + nx + 1] * ax * ay);
        const oy = Math.round(Y[k] * (1 - ax) * (1 - ay) + Y[k + 1] * ax * (1 - ay) + Y[k + nx] * (1 - ax) * ay + Y[k + nx + 1] * ax * ay);
        if (ox >= 0 && oy >= 0 && ox < w && oy < h) { lv[y * w + x] = last.lv[oy * w + ox]; nz[y * w + x] = N0[oy * w + ox]; }
      }
    }
    await nextTurn();
    // the learned model decides rain or dry (up to 60 minutes); amounts stay from the moved radar, and where
    // it expects rain the moved radar does not have, light rain is drawn
    if (LEARN && LEARN.leads.includes(m) && (LEARN.classes || 1) > 1) {
      cellFrame(lv, nz, m);
    } else if (LEARN && LEARN.leads.includes(m)) {
      const k = LEARN.leads.indexOf(m), T = LEARN.thr[k] * 255, light = META.levels_mm.findIndex(v => v >= 0.5) + 1;
      const { w: cw, h: ch, ds, P } = LEARN, o = k * cw * ch;
      for (let y = 0; y < h; y++) {
        const fy = Math.min(Math.max(y / ds - 0.5, 0), ch - 1.001), j = fy | 0, ay = fy - j, r0 = o + j * cw, r1 = r0 + cw;
        for (let x = 0; x < w; x++) {
          const fx = Math.min(Math.max(x / ds - 0.5, 0), cw - 1.001), i0 = fx | 0, ax = fx - i0;
          const top = P[r0 + i0] + (P[r0 + i0 + 1] - P[r0 + i0]) * ax, bot = P[r1 + i0] + (P[r1 + i0 + 1] - P[r1 + i0]) * ax;
          const i = y * w + x;
          if (top + (bot - top) * ay < T) lv[i] = 0; else if (!lv[i]) lv[i] = light;
        }
      }
    }
    out.push(new MapFrame({ time: last.time + m, fc: m, lv }, w, h));
  }
  return out;
}

// The map draws the learned forecast as rain cells, like a real radar, not as smooth areas: in each ~29 km block
// it keeps as much rain as the model expects (sum of its probabilities x its gain in CELL_GAINS, so the wet area matches the
// real one), placed where the moved radar has cells, else in a cell-sized pattern that moves with the wind.
// Checked on 40 rain events: as good as the smooth drawing within 10 km at every lead, better for moderate rain (gains set again on 24 events for each new model; the six on
// 12 moments of the storm of 28-29/12/2026, and on 7 others they were as good or better than the three at every lead).
// The words at the pin keep the smooth probability (more exact there); pinCells() makes the map agree with them.
const CELL_BLOCK = 48, CELL_ADV = 0.6, CELL_NOISE = 0.12, CELL_MINP = { 3: 0.05, 6: 0.02 },
  CELL_GAINS = { 3: [1, 1.2, 1.2], 6: [1, 1.25, 1.5, 2, 3, 3] };   // per class, by the number of classes (six since 31/12/2026)
let NOISE = null;
function cellNoise(w, h) {
  if (NOISE && NOISE.length === w * h) return NOISE;
  let seed = 12345;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  let a = new Float32Array(w * h), b = new Float32Array(w * h);
  for (let i = 0; i < a.length; i++) a[i] = rnd() + rnd() + rnd() - 1.5;
  const R = 3;                                    // box blur x2 in both directions ~ gaussian, cells ~3-5 km
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < h; y++) { let acc = 0; const o = y * w;
      for (let x = -R; x < w; x++) { if (x + R < w) acc += a[o + x + R]; if (x - R - 1 >= 0) acc -= a[o + x - R - 1]; if (x >= 0) b[o + x] = acc; } }
    for (let x = 0; x < w; x++) { let acc = 0;
      for (let y = -R; y < h; y++) { if (y + R < h) acc += b[(y + R) * w + x]; if (y - R - 1 >= 0) acc -= b[(y - R - 1) * w + x]; if (y >= 0) a[y * w + x] = acc; } }
  }
  let ss = 0; for (let i = 0; i < a.length; i++) ss += a[i] * a[i];
  const sd = Math.sqrt(ss / a.length) || 1;
  for (let i = 0; i < a.length; i++) a[i] /= sd;
  return (NOISE = a);
}
function cellFrame(lv, nz, m) {
  const [w, h] = META.size, k = LEARN.leads.indexOf(m), { w: cw, h: ch, ds, P } = LEARN, n = LEARN.classes, nl = LEARN.leads.length;
  const B = LEARN.classes_shown_mm || [META.rain_mm, 2, 6];
  const mm = lv.map(l => l), lvmm = i => (mm[i] ? META.levels_mm[mm[i] - 1] : 0);
  const pf = new Float32Array(w * h), cls = new Uint8Array(w * h), allowed = new Uint8Array(w * h).fill(1);
  const BINS = 512, LO = -1, HI = 2.2, hist = new Uint32Array(BINS), sc = new Float32Array(CELL_BLOCK * CELL_BLOCK);
  for (let c = 0; c < n; c++) {
    const o = (c * nl + k) * cw * ch, minp = c ? CELL_MINP[n] || 0.05 : 0.15, gain = (CELL_GAINS[n] || [])[c] || 1.2;
    if (c && !allowed.includes(1)) break;         // nothing this strong anywhere: done
    for (let y = 0; y < h; y++) {                 // this class's probability on the full grid, bilinear
      const fy = Math.min(Math.max(y / ds - 0.5, 0), ch - 1.001), j = fy | 0, ay = fy - j, r0 = o + j * cw, r1 = r0 + cw;
      for (let x = 0; x < w; x++) {
        if (c && !allowed[y * w + x]) continue;   // stronger classes only where the weaker one is drawn
        const fx = Math.min(Math.max(x / ds - 0.5, 0), cw - 1.001), i0 = fx | 0, ax = fx - i0;
        const top = P[r0 + i0] + (P[r0 + i0 + 1] - P[r0 + i0]) * ax, bot = P[r1 + i0] + (P[r1 + i0 + 1] - P[r1 + i0]) * ax;
        pf[y * w + x] = (top + (bot - top) * ay) / 255;
      }
    }
    const thr = c ? levelOf(B[c]) : 1;            // the map stores amounts rounded down to a level: compare levels
    for (let by = 0; by < h; by += CELL_BLOCK) for (let bx = 0; bx < w; bx += CELL_BLOCK) {
      const y1 = Math.min(h, by + CELL_BLOCK), x1 = Math.min(w, bx + CELL_BLOCK);
      let sum = 0, cnt = 0, q = 0;
      if (c) {                                    // expected amount in the block, from the coarse cells: the same sum, faster
        const cy1 = Math.min(ch, Math.ceil(y1 / ds)), cx1 = Math.min(cw, Math.ceil(x1 / ds));
        for (let j = Math.floor(by / ds); j < cy1; j++) for (let i = Math.floor(bx / ds); i < cx1; i++) sum += P[o + j * cw + i];
        sum *= ds * ds / 255;
        if (Math.round(sum * gain) < 1) continue;
      }
      hist.fill(0);
      for (let y = by; y < y1; y++) for (let x = bx; x < x1; x++, q++) {
        const i = y * w + x, p = pf[i];
        if (!c) sum += p;
        if (!allowed[i] || p < minp) { sc[q] = -Infinity; continue; }
        const v = p + (mm[i] >= thr ? CELL_ADV : 0) + CELL_NOISE * nz[i];
        sc[q] = v; cnt++;
        hist[Math.min(BINS - 1, Math.max(0, ((v - LO) / (HI - LO) * BINS) | 0))]++;
      }
      let want = Math.min(cnt, Math.round(sum * gain));
      if (!want) continue;
      let cut = BINS - 1, got = hist[cut];      // the score above which the block's wanted number of pixels lie
      while (got < want && cut > 0) got += hist[--cut];
      const vcut = LO + cut / BINS * (HI - LO);
      q = 0;
      for (let y = by; y < y1; y++) for (let x = bx; x < x1; x++, q++) if (sc[q] >= vcut) cls[y * w + x] = c + 1;
    }
    for (let i = 0; i < w * h; i++) allowed[i] = cls[i] === c + 1 ? 1 : 0;
  }
  const cache = new Map();
  for (let i = 0; i < w * h; i++) {
    const c = cls[i];
    if (!c) { lv[i] = 0; continue; }
    const key = c * 64 + mm[i];
    let l = cache.get(key);
    if (l === undefined) { l = levelOf(classAmount(c, lvmm(i))); cache.set(key, l); }
    lv[i] = l;
  }
}
// the map agrees with the words at the pin: a small patch (~2 km) around it shows what the text says there
let PIN_PATCHED = null;
function pinCells() {
  if (!FC_FRAMES.length || !LEARN || (LEARN.classes || 1) < 2) return;
  const [w, h] = META.size, [px, py] = toPx(point.lat, point.lon).map(Math.round), R = 3;
  const key = px + "," + py;
  if (PIN_PATCHED === key) return;
  PIN_PATCHED = key;
  for (const f of FC_FRAMES) {
    if (!f.lv || !LEARN.leads.includes(f.fc)) continue;
    const lv = f.lv.slice();
    if (px >= 0 && py >= 0 && px < w && py < h) {
      const c = learnedRain(f.fc, px, py) ? Math.max(1, learnedClass(f.fc, px, py)) : 0;   // as the words say
      const here = lv[py * w + px] ? META.levels_mm[lv[py * w + px] - 1] : 0;
      const l = c ? (lv[py * w + px] && learnedClassOfLevel(here) === c ? lv[py * w + px] : levelOf(classAmount(c, here))) : 0;
      for (let y = Math.max(0, py - R); y <= Math.min(h - 1, py + R); y++)
        for (let x = Math.max(0, px - R); x <= Math.min(w - 1, px + R); x++)
          if ((x - px) ** 2 + (y - py) ** 2 <= R * R) lv[y * w + x] = l;
    }
    f.pin(lv);
  }
  const cur = mapFrames()[frameIdx];
  if (cur && cur.fc) overlay.setUrl(cur.url);
}
const learnedClassOfLevel = a => { const B = LEARN.classes_shown_mm; let c = 0; while (B && c < B.length && a >= B[c]) c++; return c; };

function timeline() {
  // the bar under the slider: past frames grey, forecast frames purple, a red line at "now"
  const tl = document.querySelector(".tl");
  tl.style.setProperty("--past", FRAMES.length - 1);
  tl.style.setProperty("--fut", FC_FRAMES.length);
  document.getElementById("tlfut").hidden = !FC_FRAMES.length;
}

let DATA_TURN = 0;                                       // grows with every new set of radar frames
async function setFrames() {
  const turn = ++DATA_TURN, stale = () => turn !== DATA_TURN;
  FC_FRAMES = [];
  const sl = document.getElementById("slider"); sl.max = FRAMES.length - 1;
  showFrame(FRAMES.length - 1);
  timeline();
  await new Promise(r => setTimeout(r, 50));               // after the page has drawn
  const fc = await makeForecastFrames(stale);
  if (!fc || stale()) return;
  FC_FRAMES = fc; PIN_PATCHED = null; pinCells();
  sl.max = mapFrames().length - 1;
  // open on the frame closest to now: when the last scan is 5+ minutes old that is our estimate of now (the scan
  // moved forward 5, 10, 15... minutes), which beats the old scan at every lead (verification)
  const k = FC_FRAMES.findIndex(f => Math.abs(f.time - nowIsrael()) <= 2.5);
  if (k >= 0 && frameIdx === FRAMES.length - 1) showFrame(FRAMES.length + k);
  document.getElementById("slider").value = frameIdx;
  timeline();
  await loadOlder(stale);
  for (const f of mapFrames()) { await nextTurn(); if (stale()) return; void f.url; }   // ready for a smooth play
}

// the answer needs only the last frames; the earlier ones, for looking back on the map, come after it
const FIRST_FRAMES = 7;
async function loadOlder(stale) {
  const have = new Set(FRAMES.map(f => f.file)), want = META.frames.filter(f => !have.has(f.file));
  if (!want.length) return;
  const old = await Promise.all(want.map(loadFrame)).catch(e => { console.error(e); return null; });
  if (!old || stale()) return;
  FRAMES = old.concat(FRAMES).sort((a, b) => a.time - b.time);
  frameIdx += old.length;                                // the same picture stays on the map
  const sl = document.getElementById("slider"); sl.max = mapFrames().length - 1; sl.value = frameIdx;
  timeline();
}

function pulse() {
  const info = document.getElementById("frameinfo");
  info.classList.remove("pulse"); void info.offsetWidth; info.classList.add("pulse");
}

function showFrame(i) {
  const was = mapFrames()[frameIdx];
  frameIdx = i;
  const f = mapFrames()[i];
  overlay.setUrl(f.url);
  overlay.setOpacity(f.fc ? 0.6 : 0.75);
  document.getElementById("slider").value = i;
  const info = document.getElementById("frameinfo");
  const ago = FRAMES[FRAMES.length - 1].time - f.time;
  info.textContent = f.fc && Math.abs(f.time - nowIsrael()) <= 2.5 ? `🔮 עכשיו (הערכה) · ${hhmm(f.time)} · מכ"ם מ־${hhmm(FRAMES[FRAMES.length - 1].time)}` :
    f.fc ? `🔮 תחזית · ${hhmm(f.time)} (+${f.fc} דק')` : ago ? `⏪ לפני ${ago} דק' · ${hhmm(f.time)}` : `📡 המכ"ם האחרון · ${hhmm(f.time)}`;
  info.className = f.fc ? "fc" : "";
  if (was && !was.fc && f.fc && Math.abs(f.time - nowIsrael()) > 2.5) { info.textContent = `🔮 מכאן תחזית · ${hhmm(f.time)} (+${f.fc} דק')`; pulse(); }
}

function arrows() {
  // arrows on an even screen grid, redrawn on zoom/pan: same spacing at any zoom, so none seems to point at a place.
  // direction = where the rain moves; length = speed (longer = faster); black = measured nearby, gray = estimated
  const layer = L.layerGroup(), size = map.getSize(), GAP = 95;
  if (!motionMeasured()) return layer;                       // no rain to follow: no arrows, and no "standing" dots
  const [w, h] = META.size, { cy, cx, stride, measured } = META.motion;
  for (let sy = GAP / 2; sy < size.y; sy += GAP) for (let sx = GAP / 2; sx < size.x; sx += GAP) {
    const ll = map.containerPointToLatLng([sx, sy]), [x, y] = toPx(ll.lat, ll.lng);
    if (x < 0 || y < 0 || x >= w || y >= h) continue;
    const [vx, vy] = motionAt(x, y);
    const i = Math.min(cy.length - 1, Math.max(0, Math.round((y - cy[0]) / stride)));
    const j = Math.min(cx.length - 1, Math.max(0, Math.round((x - cx[0]) / stride)));
    const col = measured[i][j] ? "#111" : "#9aa1ab", op = measured[i][j] ? 0.85 : 0.7;
    const spd = kmh(ll.lat, ll.lng).spd;
    if (spd < 3) {
      L.circleMarker(ll, { radius: 2, color: col, fillOpacity: op, weight: 1, interactive: false }).addTo(layer);
      continue;
    }
    const tip = map.latLngToContainerPoint(toLatLon(x + vx * 30, y + vy * 30));
    let dx = tip.x - sx, dy = tip.y - sy; const d = Math.hypot(dx, dy) || 1;
    const len = Math.min(44, Math.max(14, spd * 0.9));       // px on screen
    dx = dx / d; dy = dy / d;
    const x0 = sx - dx * len / 2, y0 = sy - dy * len / 2, tx = sx + dx * len / 2, ty = sy + dy * len / 2;
    const head = 9, half = 5, bx = tx - dx * head, by = ty - dy * head;
    const P = (px, py) => map.containerPointToLatLng([px, py]);
    L.polyline([P(x0, y0), P(bx, by)], { color: col, weight: 2.5, opacity: op, interactive: false }).addTo(layer);
    L.polygon([P(tx, ty), P(bx - dy * half, by + dx * half), P(bx + dy * half, by - dx * half)],
      { color: col, weight: 1, fillColor: col, fillOpacity: op, opacity: op, interactive: false }).addTo(layer);
  }
  return layer;
}

function redrawArrows() {
  if (!map || !META || !META.motion) return;
  if (arrowLayer) map.removeLayer(arrowLayer);
  arrowLayer = arrows().addTo(map);
}

// the map must never trap the page: on touch screens one finger scrolls the page and two fingers move/zoom
// the map; with a mouse, the wheel zooms the map only after clicking on it
function makeMap() {
  const touch = matchMedia("(pointer: coarse)").matches;
  const m = L.map("map", { zoomControl: true, dragging: !touch, scrollWheelZoom: false });
  const el = m.getContainer();
  if (touch) {
    const hint = document.createElement("div");
    hint.className = "maphint-overlay"; hint.textContent = "כדי להזיז את המפה – שתי אצבעות 🤏";
    el.appendChild(hint);
    let timer;
    el.addEventListener("touchstart", e => { if (e.touches.length >= 2) { m.dragging.enable(); hint.classList.remove("on"); } }, { passive: true });
    el.addEventListener("touchmove", e => {
      if (e.touches.length === 1 && !m.dragging.enabled()) {
        hint.classList.add("on"); clearTimeout(timer); timer = setTimeout(() => hint.classList.remove("on"), 1300);
      }
    }, { passive: true });
    el.addEventListener("touchend", e => { if (e.touches.length === 0) m.dragging.disable(); }, { passive: true });
  } else {
    m.on("click", () => m.scrollWheelZoom.enable());
    el.addEventListener("mouseleave", () => m.scrollWheelZoom.disable());
  }
  return m;
}

// ---- backup for OpenStreetMap's map and names: our own copies, fetched only when theirs do not come ----
const addScript = src => new Promise((ok, no) => {
  const e = document.createElement("script"); e.src = src; e.onload = ok; e.onerror = no; document.head.appendChild(e);
});
let backupCode = null;
const loadBackup = () => backupCode = backupCode || addScript("backup/backup.js").catch(e => { backupCode = null; throw e; });

// A blocked site gets a picture that says so, as a normal answer: yellow and black stripes down its left side
const stripes = Object.assign(document.createElement("canvas"), { width: 1, height: 256 }).getContext("2d", { willReadFrequently: true });
function isBlockedTile(img) {
  try {
    stripes.drawImage(img, 13, 0, 1, 256, 0, 0, 1, 256);
    const d = stripes.getImageData(0, 0, 1, 256).data;
    let yellow = 0, black = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] > 235 && d[i + 1] > 235 && d[i + 2] < 40) yellow++;
      else if (d[i] < 25 && d[i + 1] < 25 && d[i + 2] < 25) black++;
    }
    return yellow > 60 && black > 60;
  } catch (e) { return false; }
}

function addBackground(m) {
  const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 13, attribution: "© OpenStreetMap", crossOrigin: "anonymous" });
  let good = 0, failed = 0, state = "osm";
  const change = async why => {
    if (state !== "osm") return;
    state = "changing";
    try {
      await Promise.all([loadBackup(), addScript("backup/protomaps-leaflet.js")]);
      const layers = await backupLayers(m);
      m.removeLayer(osm);
      layers.forEach(l => l.addTo(m));
      state = "backup";
      track("map_backup", { why });
    } catch (e) { console.error(e); state = "none"; }          // offline, most likely: leave what there is
  };
  osm.on("tileload", e => { if (isBlockedTile(e.tile)) change("blocked"); else good++; });
  osm.on("tileerror", () => { if (++failed >= 4 && failed > good) change("errors"); });
  osm.addTo(m);
  setTimeout(() => { if (!good) change("silent"); }, 10000);
}

function radarOff() {
  const last = META.radar_last ? ` (התמונה האחרונה: ${META.radar_last.slice(8, 10)}/${META.radar_last.slice(5, 7)} ${META.radar_last.slice(11, 16)})` : "";
  const month = new Date().getMonth() + 1, fault = month >= 11 || month <= 4;     // in the rainy months it is not the summer break
  document.getElementById("hero").className = "card hero dry";
  document.getElementById("label").textContent = fault ? "📡 המכ\"ם לא משדר כרגע" : "🏖️ המכ\"ם בחופשת קיץ";
  document.getElementById("big").textContent = "";
  document.getElementById("detail").textContent = (fault ? "יש תקלה או תחזוקה במכ\"ם הגשם של השירות המטאורולוגי, ובלעדיו אי אפשר לתת תחזית לשעה הקרובה. הדף יתעדכן לבד כשהמכ\"ם יחזור 🙏"
    : "השירות המטאורולוגי מפעיל את מכ\"ם הגשם רק בעונת הגשמים, ובקיץ כמעט אין פה גשם. נתראה בחורף 🌧️") + last;
  document.getElementById("chart").style.display = "none";
  document.querySelector(".chartbox").style.display = "none";
  // nothing to show on the map or to say about a place: no map, no player, no tips about them, no place buttons
  for (const e of [document.querySelector(".mapcard"), document.getElementById("motion").closest(".card"), document.getElementById("locate")?.parentElement]) if (e) e.style.display = "none";
  window.lastSentence = null;
  // back to the forecast by itself when the radar is on again
  setInterval(async () => { try { if ((await (await getData()).json()).radar_active) location.reload(); } catch (e) { console.error(e); } }, 120000);
}

async function init() {
  const early = window.firstData && await window.firstData.catch(() => null);     // asked for in the page's head
  META = await (early && early.ok ? early : await getData()).json();
  if (META.radar_active === false) { radarOff(); return; }
  drawScale();
  [FRAMES, LEARN] = await Promise.all([Promise.all(META.frames.slice(-FIRST_FRAMES).map(loadFrame)),
                                       loadLearned(META).catch(e => { console.error(e); return null; })]);
  const { N, S, E, W } = META.bounds;
  map = makeMap().setView([31.9, 34.95], 8);
  addBackground(map);
  overlay = L.imageOverlay(FRAMES[FRAMES.length - 1].url, [[S, W], [N, E]], { opacity: 0.75 }).addTo(map);
  map.attributionControl.setPrefix(false);
  redrawArrows();
  map.on("zoomend moveend resize", redrawArrows);
  marker = L.marker([point.lat, point.lon]).addTo(map);
  map.on("click", e => { track("map_click"); stopAsking(); point = { lat: e.latlng.lat, lon: e.latlng.lng, name: "מאתר את שם המקום…" }; update(); nameThePoint(point); });
  // not animated: during the animation Leaflet drops the move to the user's new location, and the map stayed at the old one
  try { if (localStorage.getItem("point")) map.setView([point.lat, point.lon], 9, { animate: false }); } catch (e) {}
  const sl = document.getElementById("slider");
  sl.oninput = () => showFrame(+sl.value);
  const stopPlay = () => { clearTimeout(playTimer); playTimer = null; document.getElementById("play").textContent = "▶ הפעלה"; };
  document.getElementById("play").onclick = () => {
    if (playTimer) { stopPlay(); return; }
    document.getElementById("play").textContent = "⏸ עצירה"; track("play");
    // a slow beat at "now" and at the end, and a clear restart, so the switch to the forecast and the loop are easy to see
    const tick = () => {
      const n = mapFrames().length, now = FRAMES.length - 1;
      let wait = 450;
      if (frameIdx === now) wait = 1300;
      if (frameIdx >= n - 1) {
        const info = document.getElementById("frameinfo");
        playTimer = setTimeout(() => { info.textContent = "🔁 מתחילים מחדש…"; info.className = ""; pulse();
                                       playTimer = setTimeout(() => { showFrame(0); playTimer = setTimeout(tick, 700); }, 800); }, 1300);
        return;
      }
      playTimer = setTimeout(() => { showFrame(frameIdx + 1); tick(); }, wait);
    };
    if (frameIdx >= mapFrames().length - 1) showFrame(0);
    tick();
  };
  const step = d => { if (playTimer) stopPlay(); track("step");
                      showFrame(Math.max(0, Math.min(mapFrames().length - 1, frameIdx + d))); };
  document.getElementById("back").onclick = () => step(-1);
  document.getElementById("fwd").onclick = () => step(1);
  sl.addEventListener("pointerdown", () => { if (playTimer) stopPlay(); });
  document.getElementById("locate").onclick = () => { track("locate"); if (here && !isMine(point)) { goTo(here); locateMe(true); } else locateMe(false); };
  if (document.getElementById("there")) {
  document.getElementById("therego").onclick = () => { track("other_place"); goTo({ ...other }); };
  document.getElementById("therex").onclick = () => { track("other_place_remove"); saveOther(null); if (here && !isMine(point)) goTo(here); else update(); };
  }
  setFrames();
  // with location permission already given, wait for the location instead of showing another place first
  let granted = false;
  try { granted = navigator.geolocation && navigator.permissions && (await navigator.permissions.query({ name: "geolocation" })).state === "granted"; } catch (e) {}
  let state = "prompt", hasSaved = false;
  try { hasSaved = !!localStorage.getItem("point"); } catch (e) {}
  try { if (navigator.permissions) state = (await navigator.permissions.query({ name: "geolocation" })).state; } catch (e) {}
  document.getElementById("askloc").onclick = () => {
    track("ask_locate");
    document.getElementById("askmsg").textContent = "🛰️ מאתרים…";
    locateMe(true).then(ok => { if (!ok) showAsk("לא קיבלנו מיקום (אולי הוא חסום בהגדרות הדפדפן). אין בעיה – אפשר לבחור על המפה 👇"); });
  };
  document.getElementById("askmap").onclick = () => {
    track("ask_map");
    document.getElementById("askmsg").textContent = "👇 לחצו על המקום שלכם במפה";
    document.getElementById("map").scrollIntoView({ behavior: "smooth", block: "center" });
  };
  if (granted) {
    document.getElementById("where").textContent = "מאתרים…";
    document.getElementById("label").textContent = "🛰️ מחפשים אתכם על המפה…";
    if (!(await locateMe(true))) { if (hasSaved) update(); else showAsk("לא הצלחנו לקבל את המיקום. נסו שוב, או בחרו על המפה 👇"); }
  } else if (hasSaved) update();
  else showAsk(state === "denied" ? "המיקום חסום בהגדרות הדפדפן – אפשר לבחור על המפה 👇" : "");
  setInterval(update, 60000);
  window.addEventListener("resize", update);
  // fetch newer radar data while the page stays open, and when coming back to it
  setInterval(() => { if (!document.hidden) refreshData(); }, 60000);
  // back after 10 minutes or more (home to work, with the page left open): a new visit, at the current location
  let left = 0;
  document.addEventListener("visibilitychange", async () => {
    if (document.hidden) { left = Date.now(); return; }
    refreshData();
    if (!here || !left || Date.now() - left < 10 * 60000) return;
    try { if ((await navigator.permissions.query({ name: "geolocation" })).state === "granted") locateMe(true); } catch (e) {}
  });
}

let arrowLayer = null, refreshing = false;
document.addEventListener("click", async e => {
  const b = e.target.closest("#refresh"); if (!b) return;
  track("refresh");
  b.disabled = true; b.textContent = "⏳ בודק…";
  const before = META.frames[META.frames.length - 1].time;
  await refreshData();
  const b2 = document.getElementById("refresh");      // update() redraws the line
  if (b2 && META.frames[META.frames.length - 1].time === before) { b2.textContent = "✓ אין עדיין חדש"; setTimeout(update, 2500); }
});
async function refreshData() {
  if (refreshing || !META) return;
  refreshing = true;
  try {
    const meta = await (await getData()).json();
    const lastOld = META.frames[META.frames.length - 1].time, lastNew = meta.frames[meta.frames.length - 1].time;
    if (lastNew === lastOld) return;
    // all the frames again: each build corrects their amounts anew (colour levels are the same in every build)
    const [frames, learned] = await Promise.all([Promise.all(meta.frames.map(loadFrame)),
                                                 loadLearned(meta).catch(e => { console.error(e); return null; })]);
    META = meta; FRAMES = frames; LEARN = learned;                   // the learned forecast belongs to its radar frame
    if (playTimer) document.getElementById("play").click();
    redrawArrows();
    setFrames();
    update();
    if (typeof drawVerification === "function") drawVerification();
  } catch (e) { console.error(e); } finally { refreshing = false; }
}

init().finally(() => window.loadStats && window.loadStats()).catch(e => { document.getElementById("label").textContent = "😵 משהו השתבש בטעינה. נסו לרענן את הדף"; console.error(e); });

// ---- install as an app (PWA) ----
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(console.error);
(() => {
  const btn = document.getElementById("install"), help = document.getElementById("ioshelp");
  const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
  if (standalone) return;                                  // already installed and running as an app
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  let deferred = null;
  window.addEventListener("beforeinstallprompt", e => { e.preventDefault(); deferred = e; btn.hidden = false; });
  window.addEventListener("appinstalled", () => { btn.hidden = true; deferred = null; track("app_installed"); });
  // Without an install prompt (Safari; a link opened inside WhatsApp, Instagram or Facebook; Firefox, Samsung
  // and other browsers; Chrome after an earlier "no"), the button shows how to install by hand instead.
  const ua = navigator.userAgent;
  const inApp = /FBAN|FBAV|FB_IAB|Instagram|Line\/|WhatsApp|Telegram|; wv\)/i.test(ua);
  const mobile = ios || /android/i.test(ua);
  const helpText = () =>
    ios && inApp ? 'הקישור נפתח בתוך אפליקציה אחרת. פותחים אותו ב־<b>Safari</b> (בתפריט <b>⋯</b> או <b>⎙</b>: "פתיחה ב־Safari"), ושם: כפתור השיתוף <b>⎙</b> ← <b>"הוספה למסך הבית"</b>.'
    : ios ? null
    : inApp ? 'הקישור נפתח בתוך אפליקציה אחרת, ושם אי אפשר להתקין. פותחים אותו בדפדפן (בתפריט <b>⋮</b>: "פתיחה ב־Chrome" או "פתיחה בדפדפן"), ושם לוחצים שוב על 📲.'
    : 'בתפריט הדפדפן <b>⋮</b> (למעלה או למטה) בוחרים <b>"התקנת אפליקציה"</b> או <b>"הוספה למסך הבית"</b>. זהו, יש לכם אפליקציה 🎉';
  if (ios) btn.hidden = false;                             // Safari has no install prompt: show instructions
  else if (mobile) setTimeout(() => { if (!deferred) btn.hidden = false; }, inApp ? 0 : 4000);
  btn.onclick = async () => {
    track("install_click");
    if (deferred) { deferred.prompt(); await deferred.userChoice; deferred = null; btn.hidden = true; return; }
    const t = helpText();
    if (t) document.getElementById("ioshelp-text").innerHTML = t;
    help.hidden = false;
  };
  document.getElementById("ioshelp-close").onclick = () => { help.hidden = true; };
})();

// ---- verification: success rate by lead time, forecast vs persistence ----
let verPeriod = "recent", verMetric = "csi";
const METRIC_TEXT = {
  csi: ["הצלחה", 'מתוך המקומות שבהם ירד גשם או שחזינו גשם, בכמה צדקנו.'],
  pod: ["גשם שתפסנו", "מכל הגשם שירד בפועל, כמה חזינו מראש."],
  far: ["אזעקות שווא", "מכל הפעמים שאמרנו \"יירד גשם\", בכמה הוא לא ירד (נמוך = טוב)."],
};
function verData() {
  if (verPeriod === "recent") return META.verification;
  return META.stats && META.stats[verPeriod];
}
document.getElementById("verdetails")?.addEventListener("toggle", e => { if (e.target.open && typeof drawVerification === "function") { drawVerification(); track("open_accuracy"); } });

// lab mode: experimental lines meant only for the site owner for now. Turned on once per device with ?lab=1
// (and off with ?lab=0); remembered on that device.
const LAB = (() => {
  try {
    const q = new URLSearchParams(location.search).get("lab");
    if (q === "1") localStorage.setItem("lab", "1");
    if (q === "0") localStorage.removeItem("lab");
    return localStorage.getItem("lab") === "1";
  } catch (e) { return false; }
})();

// which lines of the accuracy chart are shown (a tap on the legend hides one). Remembered on this device.
const DEFAULT_LINES = ["adv", "area", "per", "ecm"];
const SHOWN = new Set((() => { try { return JSON.parse(localStorage.getItem("lines4")) || DEFAULT_LINES; } catch (e) { return DEFAULT_LINES; } })());
document.addEventListener("click", e => {
  const t = e.target.closest(".legend .tog"); if (!t) return;
  const k = t.dataset.line;
  SHOWN.has(k) ? SHOWN.delete(k) : SHOWN.add(k);
  track("toggle_line", { line: k, shown: SHOWN.has(k) });
  try { localStorage.setItem("lines4", JSON.stringify([...SHOWN])); } catch (e2) {}
  drawVerification(); if (GAUGES) drawGauges();
});

// what the learned model was trained on; how well it does is in the charts
function labInfo() {
  const d = META && META.learned_model; if (!d) return "";
  const day = t => `${+t.slice(8, 10)}/${+t.slice(5, 7)}/${t.slice(0, 4)}`;
  return `<br>🧪 <b>הלמידה:</b> הפוגשם למד מתמונות מכ"ם של ימי גשם בין ${day(d.from)} ל־${day(d.to)}.`;
}

const FEW_CASES = 15;        // map points with rain (seen or forecast) per forecast, for the record of the whole map; on land it is 3
function drawVerification() {
  const V = verData(), info = document.getElementById("verinfo");
  const c = document.getElementById("verchart"), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight; c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const pick = key => !V ? [] : (V[verMetric] || (verMetric === "csi" ? { advection: V.advection, persistence: V.persistence } : {}))[key] || [];
  // with ECMWF data, all three lines are on the ECMWF grid points, so they are compared on the same places
  // only when ECMWF covers most lead times; otherwise the lines would stop after a few points
  const ecmMode = !!V && (pick("g_ecmwf") || []).filter(v => v !== null).length >= 8;
  document.getElementById("ecmlegend").hidden = !ecmMode;
  // "הפוגשם" is the forecast the site gives: the area method (since 14/12). The plain moved radar it replaced is
  // kept as a line for comparison (toggle key "area")
  // the main forecast: the moved radar up to SHORT_LEAD minutes, the area method beyond
  const advOnly = pick(ecmMode ? "g_advection" : "advection"), areaM = pick(ecmMode ? "g_area" : "area");
  const leadsV = (V && V.leads) || [];
  let adv = areaM.some(v => v !== null) ? areaM.map((v, i) => (leadsV[i] ?? 99) <= SHORT_LEAD ? advOnly[i] : v) : advOnly;
  // since 17/12 the site's forecast is the learned model up to 60 minutes; where it has no score, the method before
  const lrnMain = pick(ecmMode ? "g_learned" : "learned") || [];
  const oldMain = adv;
  if (lrnMain.some(v => v !== null)) adv = lrnMain.map((v, i) => v ?? oldMain[i]);
  const per = pick(ecmMode ? "g_persistence" : "persistence");
  const ecm = ecmMode ? pick("g_ecmwf") : [];
  const area = advOnly;                       // the plain moved radar
  document.getElementById("arealegend").hidden = !area.some(v => v !== null);
  if (!V || !adv.some(v => v !== null)) {
    info.textContent = verPeriod === "recent" ? "בשעתיים האחרונות כמעט לא ירד גשם, אז אין על מה להיבחן 🌤️"
      : "עוד אין מספיק תחזיות שנבדקו בתקופה הזו. אנחנו אוספים נתונים בכל יום גשום ⏳";
    info.innerHTML += labInfo();      // the learned model's info shows even without new checks
    VCHART = null; showVerTip(null);
    return;
  }
  const when = verPeriod === "recent" ? `נתוני המכ"ם מ־${hhmm(parseLocal(V.from))} עד ${hhmm(parseLocal(V.to))}`
             : verPeriod === "today" ? "היום" : `מ־${V.from.split("-").reverse().join("/")}`;
  info.innerHTML = `${when}: בדקנו ${ecmMode ? V.nwp_forecasts : V.forecasts} תחזיות מול מה שהמכ"ם הראה בפועל${V.land ? " ביבשה" : ""}.<br>` +
    `<b>${METRIC_TEXT[verMetric][0]}</b> = ${METRIC_TEXT[verMetric][1]}` +
    // a nearly dry period: a few small spots decide the score, and ECMWF may have none
    (Math.max(...(V.cases || [Infinity])) / Math.max(1, V.forecasts) < (V.land ? 3 : FEW_CASES) ? `<br>🌤️ ${verPeriod === "recent" ? "בשעתיים האחרונות" : verPeriod === "today" ? "היום" : "בתקופה הזו"} כמעט לא ירד גשם, אז הציונים עוד לא אומרים הרבה.` : "") + labInfo();
  const pad = { l: 40, r: 16, t: 12, b: 34 }, L = V.leads, maxL = L[L.length - 1];
  const xv = t => pad.l + t / maxL * (W - pad.l - pad.r), yv = p => H - pad.b - p / 100 * (H - pad.t - pad.b);
  g.font = "11px Rubik, system-ui"; g.fillStyle = "#667085"; g.strokeStyle = "#e4e7ec"; g.lineWidth = 1;
  g.textAlign = "right";
  for (let p = 0; p <= 100; p += 25) { g.beginPath(); g.moveTo(pad.l, yv(p)); g.lineTo(W - pad.r, yv(p)); g.stroke(); g.fillText(p + "%", pad.l - 6, yv(p) + 4); }
  g.textAlign = "center";
  L.forEach(t => { if (t % 10 === 0 || t === 5) g.fillText(String(t), xv(t), H - pad.b + 14); });
  g.fillText("דקות קדימה", (pad.l + W - pad.r) / 2, H - 4);
  const line = (arr, col, w, dash) => {
    g.setLineDash(dash || []);
    g.strokeStyle = col; g.lineWidth = w; g.beginPath(); let started = false;
    arr.forEach((v, i) => { if (v === null) return; const x = xv(L[i]), y = yv(v); started ? g.lineTo(x, y) : g.moveTo(x, y); started = true; });
    g.stroke(); g.setLineDash([]); g.fillStyle = col;
    if (!dash) arr.forEach((v, i) => { if (v !== null) { g.beginPath(); g.arc(xv(L[i]), yv(v), 3, 0, 7); g.fill(); } });
  };
  const on = k => SHOWN.has(k), none = [];
  // for the tooltip: every line that is drawn, with its values per lead
  VCHART = { L, xv, W, series: [["adv", adv, "#2563eb"], ["per", per, "#94a3b8"], ["ecm", ecmMode ? ecm : none, "#e8710a"],
    ["area", area, "#0e9384"]].filter(([k, arr]) => on(k) && arr.some(v => v !== null)) };
  if (verTipI != null) showVerTip(verTipI);
  document.querySelectorAll(".legend .tog").forEach(el => el.classList.toggle("off", !on(el.dataset.line)));
  line(on("per") ? per : none, "#94a3b8", 2);
  if (ecmMode && on("ecm")) line(ecm, "#e8710a", 2.5);
  line(on("area") ? area : none, "#0e9384", 2);
  if (on("adv")) line(adv, "#2563eb", 2.5);
  g.font = "600 11px Rubik, system-ui";
  [0, 2, 5, L.length - 1].filter(i => i < L.length).forEach(i => {
    const a = on("adv") ? adv[i] : null, p = ecmMode ? (on("ecm") ? ecm[i] : null) : (on("per") ? per[i] : null); if (a == null) return;   // label ours and the strongest rival
    const aAbove = p == null || a >= p;
    g.fillStyle = "#2563eb"; g.fillText(a.toFixed(0) + "%", xv(L[i]), yv(a) + (aAbove ? -8 : 16));
    if (p != null) { g.fillStyle = ecmMode ? "#e8710a" : "#667085"; g.fillText(p.toFixed(0) + "%", xv(L[i]), yv(p) + (aAbove ? 16 : -8)); }
  });
}
// tooltip: hover (or touch) the chart to see every line's value at that lead time
let VCHART = null, verTipI = null;
function showVerTip(i) {
  const tip = document.getElementById("vertip"), vx = document.getElementById("verx");
  if (!VCHART || i == null || i >= VCHART.L.length) { tip.hidden = vx.hidden = true; verTipI = null; return; }
  verTipI = i;
  const name = k => (document.querySelector(`.legend .tog[data-line="${k}"]`)?.textContent || k).trim();
  const rows = VCHART.series.map(([k, arr, col]) => [name(k), arr[i], col]).filter(r => r[1] != null).sort((a, b) => b[1] - a[1]);
  if (!rows.length) { tip.hidden = vx.hidden = true; return; }
  tip.innerHTML = `<b>${VCHART.L[i]} דקות קדימה</b>` + rows.map(([n, v, col]) =>
    `<div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-left:6px"></span>${n}: <b>${v.toFixed(1)}%</b></div>`).join("");
  const x = VCHART.xv(VCHART.L[i]);
  vx.style.left = x + "px"; vx.hidden = false; tip.hidden = false;
  const tw = tip.offsetWidth;   // put the box on the side of the line with more room
  tip.style.left = (x + 12 + tw < VCHART.W ? x + 12 : Math.max(0, x - 12 - tw)) + "px";
}
(() => {
  const c = document.getElementById("verchart");
  const at = e => {
    if (!VCHART) return null;
    const r = c.getBoundingClientRect(), px = e.clientX - r.left;
    let best = 0;
    VCHART.L.forEach((t, k) => { if (Math.abs(VCHART.xv(t) - px) < Math.abs(VCHART.xv(VCHART.L[best]) - px)) best = k; });
    return best;
  };
  c.addEventListener("pointermove", e => showVerTip(at(e)));
  c.addEventListener("pointerdown", e => showVerTip(at(e)));
  c.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") showVerTip(null); });
  document.addEventListener("pointerdown", e => { if (!document.getElementById("verwrap").contains(e.target)) showVerTip(null); });
})();
["verperiod", "vermetric"].forEach(id => document.getElementById(id).addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  document.querySelectorAll(`#${id} button`).forEach(x => x.classList.toggle("on", x === b));
  if (id === "verperiod") verPeriod = b.dataset.v; else verMetric = b.dataset.v;
  if (META) drawVerification();
}));
window.addEventListener("load", () => { const t = setInterval(() => { if (META) { clearInterval(t); drawVerification(); } }, 200); });
window.addEventListener("resize", () => META && drawVerification());

// ---- share the app on WhatsApp ----
(() => {
  const URL_ = "https://bambiker.github.io/hafugeshem/";
  const a = document.getElementById("whatsapp");
  const text = () => {
    const v = window.lastSentence;
    const now = v && !point.name.startsWith("מאתר") ? `${point.name}: ${v}\n\n` : "";
    return `${now}☔ הפוגשם – אומר לכם מתי הגשם עוצר (ומתי הוא חוזר), לפי המכ"ם בזמן אמת.\nשווה לשמור:\n${URL_}`;
  };
  const refresh = () => { a.href = "https://wa.me/?text=" + encodeURIComponent(text()); };
  a.addEventListener("click", () => track("share_whatsapp"));
  refresh();
  a.addEventListener("click", refresh);            // pick up the latest forecast just before opening
  new MutationObserver(refresh).observe(document.getElementById("hero"), { childList: true, characterData: true, subtree: true });
})();

// ---- place name for a chosen point (OpenStreetMap Nominatim, in Hebrew) ----
const placeCache = new Map();
let namesDownUntil = 0, ownNames = null;
async function ownName(lat, lon) {
  ownNames = ownNames || (async () => {
    await loadBackup();
    return backupPlaces(await (await fetch("backup/places.json")).json());
  })().catch(e => { ownNames = null; throw e; });
  return (await ownNames)(lat, lon);
}
async function placeName(lat, lon) {
  const key = lat.toFixed(3) + "," + lon.toFixed(3);
  if (placeCache.has(key)) return placeCache.get(key);
  if (Date.now() < namesDownUntil) return ownName(lat, lon);
  const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&zoom=16&accept-language=he&lat=${lat}&lon=${lon}`;
  let j;
  try {
    const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 4000);
    const r = await fetch(url, { signal: stop.signal });
    if (!r.ok) throw new Error("names: " + r.status);
    j = await r.json();
    clearTimeout(timer);
  } catch (e) {
    namesDownUntil = Date.now() + 10 * 60000;             // do not make every tap wait for a server that is down
    return ownName(lat, lon);
  }
  const a = j.address || {};
  const town = a.city || a.town || a.village || a.hamlet || a.municipality || a.county;
  const part = a.suburb || a.neighbourhood || a.quarter || a.city_district;
  let name = town ? (part && part !== town ? `${part}, ${town}` : town)
                  : (a.state || (j.name) || (a.country ? `ליד ${a.country}` : null));
  if (!name) name = "בים";   // Nominatim has no address over the sea
  placeCache.set(key, name);
  return name;
}
function locateMe(auto) {
  return new Promise(resolve => {
    if (!navigator.geolocation) return resolve(false);
    const from = point;
    navigator.geolocation.getCurrentPosition(p => {
      here = { lat: p.coords.latitude, lon: p.coords.longitude, name: "המיקום שלי" };
      if (point !== from) { update(); return resolve(true); }    // another place was picked while waiting: stay there
      point = here;
      stopAsking();
      map.setView([point.lat, point.lon], 10); update(); nameThePoint(point); resolve(true);
    }, () => { if (!auto) alert("לא הצלחנו לקבל את המיקום. אפשר ללחוץ על המפה במקום 🙂"); resolve(false); },
    { timeout: auto ? 8000 : 20000, maximumAge: 5 * 60000 });
  });
}

async function nameThePoint(p) {
  const fallback = `${p.lat.toFixed(3)}, ${p.lon.toFixed(3)}`;
  let name;
  try { name = await placeName(p.lat, p.lon); } catch (e) { name = null; }
  if (point !== p) return;                 // the user already picked another point
  if (p.name === "המיקום שלי") p.name = name ? `המיקום שלי (${name})` : p.name;
  else p.name = name || fallback;
  savePoint();
  if (!isMine(p)) saveOther(p);
  update();
}

// ---- contact form: sent by Web3Forms to the site's mailbox (the access key is public by design; the address is not in the page) ----
(() => {
  const KEY = "c0e0bd7b-25b0-4b16-9ab7-cc0ad09e7ea6";
  const dlg = document.getElementById("contactdlg"), form = document.getElementById("contactform");
  const status = document.getElementById("cstatus"), send = document.getElementById("csend");
  document.getElementById("contact").onclick = () => { status.textContent = ""; send.disabled = false; dlg.showModal(); };
  document.getElementById("cclose").onclick = () => dlg.close();
  form.addEventListener("submit", async e => {
    e.preventDefault();
    const msg = document.getElementById("cmsg").value.trim(), mail = document.getElementById("cmail").value.trim();
    if (!msg) return;
    send.disabled = true; status.textContent = "שולחים… ✈️";
    try {
      const body = { access_key: KEY, subject: "הפוגשם – פנייה מהאתר", from_name: "הפוגשם",
                     message: msg, "מקום שנבחר": point.name, botcheck: "" };
      if (mail) { body.email = mail; body.replyto = mail; }
      const r = await fetch("https://api.web3forms.com/submit", {
        method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body),
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.success) throw new Error(j.message || r.status);
      status.textContent = "✓ הגיע! תודה 🙏"; track("contact_sent");
      document.getElementById("cmsg").value = "";
      setTimeout(() => dlg.close(), 1500);
    } catch (err) {
      console.error(err); status.textContent = "אופס, השליחה לא הצליחה. נסו שוב עוד מעט."; send.disabled = false;
    }
  });
})();


// lab mode only: the radar and the forecasts against the IMS rain gauges (gauge_check.py, daily, `gauges` branch)
const GAUGE_URL = "https://raw.githubusercontent.com/bambiker/hafugeshem/gauges/gauges.json";
let GAUGES = null, gTip = null, gShow = null;
const G_SEL = { period: "all", metric: "csi", rain: "all", ref: "gauges" };
const G_LINES = [["adv", "learned", "#2563eb", "הפוגשם"], ["area", "advection", "#0e9384", 'הזזת מכ"ם לפי הרוח'],
                 ["per", "persistence", "#94a3b8", '"מה שהיה הוא שיהיה"'], ["ecm", "ecmwf", "#e8710a", "ECMWF"]];
const gScore = (n, metric) => {
  const [h, mi, f] = n || [0, 0, 0], [a, b] = metric === "pod" ? [h, h + mi] : metric === "far" ? [f, h + f] : [h, h + mi + f];
  return b ? 100 * a / b : null;
};
async function drawGauges() {
  const el = document.getElementById("gaugelab");
  if (!LAB || !el) return;
  el.hidden = false;
  if (!GAUGES) {
    el.textContent = "🧪 טוען בדיקה מול מדי הגשם…";
    try { GAUGES = await (await fetch(GAUGE_URL + "?t=" + Math.floor(Date.now() / 600000))).json(); }
    catch (e) { el.textContent = "🧪 הבדיקה מול מדי הגשם עוד לא זמינה"; return; }
  }
  const S = GAUGES[G_SEL.period], mm = G_SEL.metric === "mm", heavy = !mm && G_SEL.rain === "heavy", D = mm ? S.shown : heavy ? S.heavy : S;
  const dd = d => d ? d.slice(8, 10) + "/" + d.slice(5, 7) : "?";
  const seg = (key, opts) => `<span class="seg" data-g="${key}">` + opts.map(([v, t]) =>
    `<button data-v="${v}" class="${G_SEL[key] === v ? "on" : ""}">${t}</button>`).join("") + `</span>`;
  let h = `<b>🧪 מול מדי הגשם של השמ"ט</b> (רק במצב מעבדה)
    <div class="row" style="margin:8px 0">${mm ? seg("ref", [["gauges", "מול המדים"], ["radar", 'מול המכ"ם']]) : seg("rain", [["all", "כל הגשם"], ["heavy", "רק גשם חזק"]])}
    ${seg("metric", [["csi", "הצלחה"], ["pod", "תפסנו"], ["far", "שווא"], ["mm", "כמות"]])}
    ${seg("period", [["week", "7 ימים"], ["all", "מההתחלה"]])}</div>`;
  if (!S.days || !D) {
    el.innerHTML = h + `<div class="note">${S.days ? (mm ? "הכמויות עוד לא חושבו לתקופה הזו." : "הגשם החזק עוד לא חושב לתקופה הזו.") : "לא ירד גשם במדים בתקופה הזו."}</div>`;
    return;
  }
  h += `<div class="note">${S.days} ימי גשם, ${dd(S.from)}–${dd(S.to)}, ${GAUGES.stations} תחנות (עודכן ב־${dd(GAUGES.made)} ${GAUGES.made.slice(11, 16)}). ` + (mm ? "כמות = כמה מהגשם שחזינו חופף למה שירד."
      : heavy
      ? `חזק = לפחות ${GAUGES.heavy_mm} מ"מ ב־10 דקות במד.`
      : `גשם = לפחות ${GAUGES.gauge_mm} מ"מ ב־10 דקות במד.`) + `</div>
    <div id="gwrap" style="position:relative"><canvas id="gchart" style="width:100%;height:240px;display:block;touch-action:pan-y"></canvas>
      <div id="gx" hidden></div><div id="gtip" hidden dir="rtl"></div></div>
    <div class="legend">${G_LINES.map(([k, , col, nm]) => `<span class="tog${SHOWN.has(k) ? "" : " off"}" data-line="${k}"><span class="sw" style="background:${col}"></span>${nm}</span>`).join("")}</div>`;
  if (mm) h += `<div class="note" style="margin-top:10px"><b>איך מחושב האחוז?</b> בכל תחנה ובכל 10 דקות משווים שני מספרים: כמה חזינו וכמה ירד. סוכמים את הקטן מהשניים בכל המקרים, ומחלקים בסכום של הגדול מהשניים.
    <br>חזינו 2 מ"מ וירד 1 מ"מ: 50%. חזינו 1 מ"מ וירדו 2 מ"מ: גם 50%. חזינו גשם ולא ירד, או להפך: 0%. כשהיה יבש וגם חזינו יבש, זה לא נספר.</div>`;
  const td = v => `<td style="padding:2px 6px">${v == null ? "–" : Math.round(v) + "%"}</td>`, th = t => `<th style="text-align:right;font-weight:600;padding:2px 6px">${t}</th>`;
  const row = (nm, k) => { if (mm) return `<tr><td>${nm}</td>${td(D.now[k]?.[0])}<td>${D.now[k] ? "פי " + D.now[k][1].toFixed(2) : "–"}</td></tr>`;
    const o = S.now[k], n = heavy ? D.now[k] : o.n;
    return `<tr><td>${nm}</td>${td(gScore(n, "csi"))}${td(gScore(n, "pod"))}${td(gScore(n, "far"))}${heavy ? "" : `<td>פי ${(o.sum_x / (o.sum_g || 1)).toFixed(2)}</td>`}</tr>`; };
  h += `<div style="margin-top:12px"><b>המכ"ם עצמו מול המדים</b></div><table style="border-collapse:collapse;width:100%;margin:4px 0">
    <tr>${(mm ? ["", "חפיפה", 'סה"כ מול המד'] : ["", "הצלחה", "תפס", "שווא", ...(heavy ? [] : ["כמות"])]).map(th).join("")}</tr>${row('מכ"ם גולמי', "raw")}${mm ? row('מכ"ם באתר, אחרי הכיול', "corrected") : ""}${row('מכ"ם משולב', "composite")}</table>
    <div class="note">המכ"ם המשולב כבר מתוקן לפי המדים, אז הוא לא נבחן כאן באופן בלתי תלוי.` +
    (mm ? " כל הכמויות הן כמו שמוצגות באתר, אחרי הכיול. מול המכ\"ם: התחזית מול התמונה המכוילת שהגיעה אחר כך, באותן תחנות." : "") +
    (S.learned_in_training_days ? ` ⚠️ ${S.learned_in_training_days} מהימים היו באימון של הפוגשם, ושם הציון שלו אופטימי.` : "") + `</div>`;
  el.innerHTML = h;
  // the chart: the same four lines and colours as the main one
  const c = document.getElementById("gchart"), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr);
  const L = GAUGES.leads, p = { l: 40, r: 16, t: 12, b: 34 }, x = t => p.l + t / L[L.length - 1] * (W - p.l - p.r), y = v => H - p.b - v / 100 * (H - p.t - p.b);
  g.font = "11px Rubik, system-ui"; g.fillStyle = "#667085"; g.strokeStyle = "#e4e7ec"; g.textAlign = "right";
  for (let v = 0; v <= 100; v += 25) { g.beginPath(); g.moveTo(p.l, y(v)); g.lineTo(W - p.r, y(v)); g.stroke(); g.fillText(v + "%", p.l - 6, y(v) + 4); }
  g.textAlign = "center"; L.forEach(t => g.fillText(t, x(t), H - p.b + 14)); g.fillText("דקות קדימה", (p.l + W - p.r) / 2, H - 4);
  const lines = G_LINES.filter(([k, m]) => SHOWN.has(k) && (mm ? D[G_SEL.ref] : D.forecast)[m]).map(([k, m, col, nm]) => [nm, col, L.map(l => mm ? D[G_SEL.ref][m][l]?.[0] : gScore(D.forecast[m][l], G_SEL.metric)), k]);
  [...lines].reverse().forEach(([, col, v, k]) => {
    g.strokeStyle = g.fillStyle = col; g.lineWidth = k === "adv" ? 2.5 : 2; g.beginPath(); let on = false;
    v.forEach((q, i) => { if (q != null) { on ? g.lineTo(x(L[i]), y(q)) : g.moveTo(x(L[i]), y(q)); on = true; } }); g.stroke();
    v.forEach((q, i) => { if (q != null) { g.beginPath(); g.arc(x(L[i]), y(q), 3, 0, 7); g.fill(); } });
  });
  // the balloon: as on the main chart, with its looks
  const tip = document.getElementById("gtip"), gx = document.getElementById("gx");
  tip.style.cssText = document.getElementById("vertip").style.cssText; gx.style.cssText = document.getElementById("verx").style.cssText;
  const show = i => {
    gTip = i;
    const rows = i == null ? [] : lines.filter(l => l[2][i] != null).sort((a, b) => b[2][i] - a[2][i]);
    tip.hidden = gx.hidden = !rows.length;
    if (!rows.length) return;
    tip.innerHTML = `<b>${L[i]} דקות קדימה</b>` + rows.map(([nm, col, v]) =>
      `<div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-left:6px"></span>${nm}: <b>${v[i].toFixed(1)}%</b></div>`).join("");
    const px = x(L[i]), tw = tip.offsetWidth;
    gx.style.left = px + "px";
    tip.style.left = (px + 12 + tw < W ? px + 12 : Math.max(0, px - 12 - tw)) + "px";
  };
  gShow = show;
  c.onpointermove = c.onpointerdown = e => { const px = e.clientX - c.getBoundingClientRect().left;
    show(L.reduce((b, t, i) => Math.abs(x(t) - px) < Math.abs(x(L[b]) - px) ? i : b, 0)); };
  c.onpointerleave = e => { if (e.pointerType === "mouse") show(null); };
  show(gTip);
}
document.addEventListener("pointerdown", e => { if (gShow && document.getElementById("gwrap") && !e.target.closest("#gwrap")) gShow(null); });
document.getElementById("gaugelab")?.addEventListener("click", e => {
  const b = e.target.closest(".seg button"); if (!b) return;
  const k = b.parentElement.dataset.g; G_SEL[k] = b.dataset.v;
  if (k === "metric" && b.dataset.v === "mm") G_SEL.rain = "all";
  drawGauges();
});
document.getElementById("verdetails")?.addEventListener("toggle", e => { if (e.target.open) drawGauges(); });
