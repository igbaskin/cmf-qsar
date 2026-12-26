/* The live map and the live scatter plot of the steroid model.
 *
 * Everything on screen is computed here from static/demo-data.js, which holds the atoms of the 31
 * steroids, the weight of every atom in the five fields, and one coefficient per training molecule
 * and field for each attenuation factor.  The formulas are the ones of the manual: a field is a sum
 * of Gaussians on the atoms, the kernel of two molecules is the overlap integral of their fields in
 * closed form, and the co-field is the weighted sum of the fields of the training molecules.
 * docs/make_website_data.py checks that the predictions this file computes agree with the program.
 */
{
const D = window.CMF_DEMO;
const canvas = document.getElementById('map');
const scatterSvg = document.getElementById('scatter');

/* ---- the arithmetic ---------------------------------------------------- */

// width of the Gaussian of every atom of molecule m in field f: alpha, or alpha/R^2 for the steric
// field, whose atoms spread their bulk over a region set by their van der Waals radius
function widths(m, f, alpha){
  const st = D.fields[f].steric, out = new Float64Array(m.r.length);
  for (let l = 0; l < m.r.length; l++) out[l] = st ? alpha / (m.r[l] * m.r[l]) : alpha;
  return out;
}
function weightsOf(m, f){
  const out = new Float64Array(m.w.length);
  for (let l = 0; l < m.w.length; l++) out[l] = m.w[l][f];
  return out;
}
// the overlap integral of the fields of two molecules: a sum over atom pairs
function overlap(a, b, f, alpha){
  const wa = weightsOf(a, f), wb = weightsOf(b, f);
  const ba = widths(a, f, alpha), bb = widths(b, f, alpha);
  let sum = 0;
  for (let l = 0; l < wa.length; l++){
    if (wa[l] === 0) continue;
    const [xl, yl, zl] = a.xyz[l];
    for (let mm = 0; mm < wb.length; mm++){
      if (wb[mm] === 0) continue;
      const [xm, ym, zm] = b.xyz[mm];
      const d2 = (xl-xm)*(xl-xm) + (yl-ym)*(yl-ym) + (zl-zm)*(zl-zm);
      const s = ba[l] + bb[mm];
      sum += wa[l] * wb[mm] * Math.pow(2*Math.PI/s, 1.5) * Math.exp(-ba[l]*bb[mm]/(2*s)*d2);
    }
  }
  return sum;
}
const trainMols = D.molecules.filter(m => m.train);
const predCache = new Map();
// the predicted activity of one molecule: its kernel row with the training set, weighted
function predict(i, mi){
  const key = i + '/' + mi;
  if (predCache.has(key)) return predCache.get(key);
  const model = D.models[mi], x = D.molecules[i];
  let y = model.bias;
  for (let f = 0; f < D.fields.length; f++){
    const norm = Math.sqrt(overlap(x, x, f, model.alpha));
    if (!(norm > 0)) continue;
    for (let k = 0; k < trainMols.length; k++){
      const a = model.factors[f][k];
      if (a) y += a * overlap(x, trainMols[k], f, model.alpha) / norm;
    }
  }
  predCache.set(key, y);
  return y;
}
// a sum of Gaussians evaluated on the points of the slice, in the plane z = 0 of the frame
function gaussiansOnPlane(m, f, alpha, scale, grid, out){
  const w = weightsOf(m, f), b = widths(m, f, alpha);
  for (let l = 0; l < w.length; l++){
    if (w[l] === 0) continue;
    const [ax, ay, az] = m.xyz[l], half = b[l] / 2, amp = w[l] * scale;
    const reach = Math.sqrt(26 / b[l]);                 // beyond this the term is below 1e-5
    if (Math.abs(az) > reach) continue;
    const i0 = Math.max(0, Math.floor((ax - reach - grid.x0) / grid.step));
    const i1 = Math.min(grid.nx - 1, Math.ceil((ax + reach - grid.x0) / grid.step));
    const j0 = Math.max(0, Math.floor((ay - reach - grid.y0) / grid.step));
    const j1 = Math.min(grid.ny - 1, Math.ceil((ay + reach - grid.y0) / grid.step));
    for (let j = j0; j <= j1; j++){
      const dy = grid.y0 + j * grid.step - ay, row = j * grid.nx;
      for (let i = i0; i <= i1; i++){
        const dx = grid.x0 + i * grid.step - ax;
        out[row + i] += amp * Math.exp(-half * (dx*dx + dy*dy + az*az));
      }
    }
  }
  return out;
}
const fieldCache = new Map();
function cofieldPlane(f, mi, grid){
  const key = 'c' + f + '/' + mi;
  if (fieldCache.has(key)) return fieldCache.get(key);
  const model = D.models[mi], out = new Float64Array(grid.nx * grid.ny);
  for (let k = 0; k < trainMols.length; k++)
    gaussiansOnPlane(trainMols[k], f, model.alpha, model.factors[f][k], grid, out);
  fieldCache.set(key, out);
  return out;
}
function molfieldPlane(i, f, mi, grid){
  const key = 'm' + i + '/' + f + '/' + mi;
  if (fieldCache.has(key)) return fieldCache.get(key);
  const out = gaussiansOnPlane(D.molecules[i], f, D.models[mi].alpha, 1,
                               grid, new Float64Array(grid.nx * grid.ny));
  fieldCache.set(key, out);
  return out;
}

/* ---- the grid, taken from the training molecules ----------------------- */

const STEP = 0.18;
const grid = (() => {
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (const m of trainMols) for (const [x, y] of m.xyz){
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  x0 -= 2.2; x1 += 2.2; y0 -= 2.2; y1 += 2.2;
  const nx = Math.round((x1 - x0) / STEP), ny = Math.round((y1 - y0) / STEP);
  return {x0, y0, nx, ny, step: STEP};
})();

/* ---- drawing ----------------------------------------------------------- */

// a red-white-blue scale: red where more of the field raises the predicted affinity
function colour(t){
  const u = Math.max(-1, Math.min(1, t));
  if (u >= 0) return [247 - 70*u, 247 - 180*u, 247 - 184*u];
  return [247 + 214*u, 247 + 145*u, 247 + 74*u];
}
const el = id => document.getElementById(id);
const state = () => ({
  kind: el('kind').value, f: +el('field').value, mi: +el('alpha').selectedIndex,
  mol: +el('molecule').value, iso: +el('iso').value
});

function draw(){
  const s = state(), model = D.models[s.mi];
  let Z, title;
  const co = cofieldPlane(s.f, s.mi, grid);
  if (s.kind === 'cofield'){
    Z = co;
    title = 'co-field of the model';
  } else if (s.kind === 'molfield'){
    Z = molfieldPlane(s.mol, s.f, s.mi, grid);
    title = 'field of ' + D.molecules[s.mol].name;
  } else {
    const x = molfieldPlane(s.mol, s.f, s.mi, grid);
    Z = new Float64Array(grid.nx * grid.ny);
    for (let i = 0; i < Z.length; i++) Z[i] = co[i] * x[i];
    title = 'co-field times the field of ' + D.molecules[s.mol].name;
  }

  let vmax = 0;
  for (let i = 0; i < Z.length; i++){ const a = Math.abs(Z[i]); if (a > vmax) vmax = a; }
  vmax = vmax || 1;
  const level = vmax * s.iso / 100;

  const off = document.createElement('canvas');
  off.width = grid.nx; off.height = grid.ny;
  const octx = off.getContext('2d'), img = octx.createImageData(grid.nx, grid.ny);
  for (let j = 0; j < grid.ny; j++){
    for (let i = 0; i < grid.nx; i++){
      const v = Z[j * grid.nx + i];
      const [r, g, b] = colour(v / vmax);
      // the pixel row of the image runs downwards, the grid upwards
      const p = ((grid.ny - 1 - j) * grid.nx + i) * 4;
      const faint = Math.abs(v) < level;
      img.data[p] = faint ? 247 - (247-r)*0.25 : r;
      img.data[p+1] = faint ? 247 - (247-g)*0.25 : g;
      img.data[p+2] = faint ? 247 - (247-b)*0.25 : b;
      img.data[p+3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  const scale = 3, W = grid.nx * scale, H = grid.ny * scale;
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, W, H);

  // the skeleton of the molecule on screen, projected on the same plane
  const px = x => (x - grid.x0) / grid.step * scale;
  const py = y => H - (y - grid.y0) / grid.step * scale;
  const m = D.molecules[s.mol];
  ctx.strokeStyle = '#14161a'; ctx.fillStyle = '#14161a'; ctx.lineCap = 'round';
  for (const [a, b] of m.bonds){
    const heavy = m.el[a] !== 'H' && m.el[b] !== 'H';
    ctx.lineWidth = heavy ? 2.4 : 1.1;
    ctx.globalAlpha = heavy ? 0.95 : 0.5;
    ctx.beginPath();
    ctx.moveTo(px(m.xyz[a][0]), py(m.xyz[a][1]));
    ctx.lineTo(px(m.xyz[b][0]), py(m.xyz[b][1]));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (let l = 0; l < m.el.length; l++){
    if (m.el[l] === 'H') continue;
    ctx.beginPath();
    ctx.arc(px(m.xyz[l][0]), py(m.xyz[l][1]), m.el[l] === 'O' ? 4 : 3, 0, 7);
    ctx.fillStyle = m.el[l] === 'O' ? '#0b5d63' : '#14161a';
    ctx.fill();
  }
  // a scale bar of 5 angstrom
  ctx.fillStyle = '#14161a'; ctx.globalAlpha = 0.8;
  ctx.fillRect(14, H - 20, 5 / grid.step * scale, 3);
  ctx.font = '13px Inter, Arial, sans-serif';
  ctx.fillText('5 Å', 14, H - 26);
  ctx.globalAlpha = 1;

  const yp = predict(s.mol, s.mi), obs = D.molecules[s.mol].obs;
  el('readout').innerHTML =
    `<b>${title}</b>, ${D.fields[s.f].label.toLowerCase()} field, ` +
    `α = ${model.alpha}, λ = ${model.lam}, q² = ${model.q2}. ` +
    `${D.molecules[s.mol].name} (${D.molecules[s.mol].train ? 'training' : 'test'} molecule): ` +
    `measured ${obs.toFixed(2)}, predicted ${yp.toFixed(2)}.`;
  drawScatter(s.mi, s.mol);
}

/* ---- observed against predicted, for the same model -------------------- */

function drawScatter(mi, highlight){
  if (!scatterSvg) return;
  const W = 300, H = 300, pad = 36;
  const pts = D.molecules.map((m, i) => ({x: m.obs, y: predict(i, mi), train: m.train, i, n: m.name}));
  const lo = Math.min(...pts.flatMap(p => [p.x, p.y])) - 0.3;
  const hi = Math.max(...pts.flatMap(p => [p.x, p.y])) + 0.3;
  const sx = v => pad + (v - lo) / (hi - lo) * (W - pad - 8);
  const sy = v => H - pad - (v - lo) / (hi - lo) * (H - pad - 8);
  const ticks = [];
  for (let t = Math.ceil(lo); t <= hi; t++) ticks.push(t);
  scatterSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  scatterSvg.innerHTML =
    `<line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" stroke="var(--rule)" stroke-width="1"/>` +
    ticks.map(t => `<text x="${sx(t)}" y="${H - pad + 16}" font-size="11" text-anchor="middle" fill="var(--muted)">${t}</text>` +
      `<text x="${pad - 8}" y="${sy(t) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${t}</text>`).join('') +
    `<text x="${(W + pad) / 2}" y="${H - 4}" font-size="12" text-anchor="middle" fill="var(--muted)">measured pK</text>` +
    `<text x="12" y="${(H - pad) / 2}" font-size="12" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 12 ${(H - pad) / 2})">predicted pK</text>` +
    pts.map(p => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${p.i === highlight ? 6 : 4}" ` +
      `fill="${p.train ? 'var(--teal)' : 'none'}" stroke="var(--teal)" stroke-width="1.4" ` +
      `opacity="${p.i === highlight ? 1 : 0.75}"><title>${p.n}: measured ${p.x.toFixed(2)}, predicted ${p.y.toFixed(2)}</title></circle>`).join('');
}

/* ---- the controls ------------------------------------------------------ */

el('field').innerHTML = D.fields.map((f, i) => `<option value="${i}">${f.label}</option>`).join('');
el('alpha').innerHTML = D.models.map(m => `<option>${m.alpha}</option>`).join('');
el('alpha').selectedIndex = 2;
el('molecule').innerHTML = D.molecules
  .map((m, i) => `<option value="${i}">${m.name}${m.train ? '' : ' (test)'}</option>`).join('');
el('molecule').value = String(D.molecules.findIndex(m => !m.train));
for (const id of ['kind', 'field', 'alpha', 'molecule', 'iso'])
  el(id).addEventListener('input', draw);
draw();
}
