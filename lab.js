"use strict";
// Shared math helpers for the room-calibration labs. 3x3 matrices are row-major arrays of 9.
const D2R = Math.PI / 180, R2D = 180 / Math.PI;
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const scl = (a, s) => [a[0]*s, a[1]*s, a[2]*s], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const len = a => Math.hypot(a[0], a[1], a[2]), nrm = a => scl(a, 1 / len(a));
const mv = (R, v) => [R[0]*v[0]+R[1]*v[1]+R[2]*v[2], R[3]*v[0]+R[4]*v[1]+R[5]*v[2], R[6]*v[0]+R[7]*v[1]+R[8]*v[2]];
const mvT = (R, v) => [R[0]*v[0]+R[3]*v[1]+R[6]*v[2], R[1]*v[0]+R[4]*v[1]+R[7]*v[2], R[2]*v[0]+R[5]*v[1]+R[8]*v[2]];
const mm = (a, b) => { const r = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r.push(a[i*3]*b[j]+a[i*3+1]*b[3+j]+a[i*3+2]*b[6+j]); return r; };
const tr3 = R => [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
const rx = t => { const c = Math.cos(t), s = Math.sin(t); return [1,0,0, 0,c,-s, 0,s,c]; };
const ry = t => { const c = Math.cos(t), s = Math.sin(t); return [c,0,s, 0,1,0, -s,0,c]; };
const rz = t => { const c = Math.cos(t), s = Math.sin(t); return [c,-s,0, s,c,0, 0,0,1]; };
const cols = (x, y, z) => [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
function rotAxis(ax, ang) { // Rodrigues
  const n = len(ax); if (n < 1e-12 || Math.abs(ang) < 1e-15) return [1,0,0, 0,1,0, 0,0,1];
  const [x, y, z] = scl(ax, 1 / n), c = Math.cos(ang), s = Math.sin(ang), C = 1 - c;
  return [c + x*x*C, x*y*C - z*s, x*z*C + y*s, y*x*C + z*s, c + y*y*C, y*z*C - x*s, z*x*C - y*s, z*y*C + x*s, c + z*z*C];
}
const rotVec = w => rotAxis(w, len(w));
const rotAngle = R => Math.acos(Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) / 2)));
// ZYX: R = Rz(yaw) Ry(pitch) Rx(roll)
const ypr = R => [Math.atan2(R[3], R[0]), Math.asin(Math.max(-1, Math.min(1, -R[6]))), Math.atan2(R[7], R[8])];
// 4x4 rigid transforms as {R, t}
const T = (R, t) => ({ R, t });
const tmul = (A, B) => ({ R: mm(A.R, B.R), t: add(mv(A.R, B.t), A.t) });
const tinv = A => { const Rt = tr3(A.R); return { R: Rt, t: scl(mv(Rt, A.t), -1) }; };
const tapp = (A, p) => add(mv(A.R, p), A.t);
const fromM = M => ({ R: [M[0][0], M[0][1], M[0][2], M[1][0], M[1][1], M[1][2], M[2][0], M[2][1], M[2][2]], t: [M[0][3], M[1][3], M[2][3]] });

function mulberry(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const gaussOf = r => () => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
const randUnit = g => nrm([g(), g(), g()]);

// symmetric eigen decomposition (cyclic Jacobi). Returns vals[] and vecs (vecs[k][j] = component k of eigenvector j)
function eigSym(A) {
  const n = A.length, a = A.map(r => r.slice()), v = [...Array(n)].map((_, i) => [...Array(n)].map((_, j) => i === j ? 1 : 0));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-24) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-30) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c*x - s*y; a[k][q] = s*x + c*y; }
      for (let k = 0; k < n; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c*x - s*y; a[q][k] = s*x + c*y; }
      for (let k = 0; k < n; k++) { const x = v[k][p], y = v[k][q]; v[k][p] = c*x - s*y; v[k][q] = s*x + c*y; }
    }
  }
  return { vals: a.map((r, i) => r[i]), vecs: v };
}
const eigvec = (E, j) => E.vecs.map(r => r[j]);
// plane by PCA: returns {c, n} with n = smallest-variance direction
function planePCA(pts) {
  let c = [0, 0, 0]; for (const p of pts) c = add(c, p); c = scl(c, 1 / pts.length);
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (const p of pts) { const d = sub(p, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i][j] += d[i] * d[j]; }
  const E = eigSym(C); let k = 0; for (let i = 1; i < 3; i++) if (E.vals[i] < E.vals[k]) k = i;
  return { c, n: nrm(eigvec(E, k)), vals: E.vals };
}
// Kabsch/Horn: find R,t minimizing sum |R p_i + t - q_i|^2
function kabsch(P, Q) {
  const n = P.length; let cp = [0,0,0], cq = [0,0,0];
  for (let i = 0; i < n; i++) { cp = add(cp, P[i]); cq = add(cq, Q[i]); }
  cp = scl(cp, 1 / n); cq = scl(cq, 1 / n);
  const S = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < n; i++) { const p = sub(P[i], cp), q = sub(Q[i], cq); for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a][b] += p[a] * q[b]; }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [[xx+yy+zz, yz-zy, zx-xz, xy-yx], [yz-zy, xx-yy-zz, xy+yx, zx+xz], [zx-xz, xy+yx, -xx+yy-zz, yz+zy], [xy-yx, zx+xz, yz+zy, -xx-yy+zz]];
  const E = eigSym(N); let k = 0; for (let i = 1; i < 4; i++) if (E.vals[i] > E.vals[k]) k = i;
  const [w, x, y, z] = eigvec(E, k);
  const R = [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)];
  return { R, t: sub(cq, mv(R, cp)) };
}
// dense linear solve (Gaussian elimination, partial pivoting)
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]]; if (Math.abs(M[c][c]) < 1e-14) return null;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}
// algebraic (Kasa) circle fit on 2D points
function circleFit(P) {
  let a = [[0,0,0],[0,0,0],[0,0,0]], b = [0,0,0];
  for (const [x, y] of P) { const z = x*x + y*y, r = [x, y, 1]; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) a[i][j] += r[i] * r[j]; b[i] -= r[i] * z; } }
  const s = solve(a, b); if (!s) return null;
  const cx = -s[0] / 2, cy = -s[1] / 2, r2 = cx*cx + cy*cy - s[2]; if (!(r2 > 0)) return null;
  return { c: [cx, cy], r: Math.sqrt(r2) };
}
function circle3(p1, p2, p3) {
  const ax = p1[0], ay = p1[1], bx = p2[0], by = p2[1], cx = p3[0], cy = p3[1];
  const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)); if (Math.abs(d) < 1e-12) return null;
  const a2 = ax*ax + ay*ay, b2 = bx*bx + by*by, c2 = cx*cx + cy*cy;
  const ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d, uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
  return { c: [ux, uy], r: Math.hypot(ax - ux, ay - uy) };
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(1, a.length - 1)); };
// HiDPI canvas fit: canvas keeps CSS size, returns 2D context in CSS px
function fitCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, r.width, r.height);
  return { g, w: r.width, h: r.height };
}
// view mapping: world rect -> canvas, equal scale
function viewMap(w, h, x0, x1, y0, y1, pad = 8) {
  const s = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0)), ox = (w - (x1 - x0) * s) / 2, oy = (h - (y1 - y0) * s) / 2;
  return { s, X: x => ox + (x - x0) * s, Y: y => oy + (y1 - y) * s };
}
function arrow(g, x0, y0, x1, y1, col, lw = 2, head = 7) {
  g.strokeStyle = col; g.fillStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  const a = Math.atan2(y1 - y0, x1 - x0); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - head * Math.cos(a - 0.4), y1 - head * Math.sin(a - 0.4)); g.lineTo(x1 - head * Math.cos(a + 0.4), y1 - head * Math.sin(a + 0.4)); g.closePath(); g.fill();
}
const FONT = "'IBM Plex Sans KR', 'Malgun Gothic', sans-serif", MONO = "'IBM Plex Mono', monospace";
const sgn = (v, d) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
// bind slider: <input id> + <output id-o>
function bindSlider(id, fmt, cb) {
  const i = document.getElementById(id), o = document.getElementById(id + "-o");
  const h = () => { if (o) o.textContent = fmt(+i.value); }; h();
  i.addEventListener("input", () => { h(); cb(+i.value); });
  return i;
}
// segment p->q intersects axis-aligned box (with small tolerance at the ends)
function segHitsBox(p, q, mn, mx) {
  let t0 = 0.0, t1 = 0.999; const d = sub(q, p);
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) < 1e-12) { if (p[k] < mn[k] || p[k] > mx[k]) return false; continue; }
    let a = (mn[k] - p[k]) / d[k], b = (mx[k] - p[k]) / d[k]; if (a > b) [a, b] = [b, a];
    t0 = Math.max(t0, a); t1 = Math.min(t1, b); if (t0 > t1) return false;
  }
  return true;
}
