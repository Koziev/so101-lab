// Small numerical helpers; physics world is right-handed Z-up.
export const f32 = Math.fround;
export const DEG = 180.0 / Math.PI;
export const RAD = Math.PI / 180.0;

export function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }
export function norm3(v) { return Math.hypot(v[0], v[1], v[2]); }
export function norm2(v) { return Math.hypot(v[0], v[1]); }
export function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
export function sub3(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
export function add3(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
export function scale3(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }

// quaternion xyzw -> body-to-world 3x3 row-major array
export function quatToMat(q) {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z, wx = w*x, wy = w*y, wz = w*z;
  return [
    1 - 2*(yy + zz), 2*(xy - wz), 2*(xz + wy),
    2*(xy + wz), 1 - 2*(xx + zz), 2*(yz - wx),
    2*(xz - wy), 2*(yz + wx), 1 - 2*(xx + yy),
  ];
}
export function matMulVec(R, v) {
  return [R[0]*v[0] + R[1]*v[1] + R[2]*v[2],
          R[3]*v[0] + R[4]*v[1] + R[5]*v[2],
          R[6]*v[0] + R[7]*v[1] + R[8]*v[2]];
}
export function matTransposeVec(R, v) {
  return [R[0]*v[0] + R[3]*v[1] + R[6]*v[2],
          R[1]*v[0] + R[4]*v[1] + R[7]*v[2],
          R[2]*v[0] + R[5]*v[1] + R[8]*v[2]];
}
export function matMul(A, B) {
  const C = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    C[3*i+j] = A[3*i]*B[j] + A[3*i+1]*B[3+j] + A[3*i+2]*B[6+j];
  }
  return C;
}
export function matT(A) { return [A[0],A[3],A[6],A[1],A[4],A[7],A[2],A[5],A[8]]; }
export function rotX(a) { const c=Math.cos(a), s=Math.sin(a); return [1,0,0, 0,c,-s, 0,s,c]; }
export function rotZ(a) { const c=Math.cos(a), s=Math.sin(a); return [c,-s,0, s,c,0, 0,0,1]; }
export function matToQuatXYZW(m) {
  const tr = m[0] + m[4] + m[8];
  let w, x, y, z, s;
  if (tr > 0) {
    s = Math.sqrt(tr + 1.0) * 2.0;
    w = 0.25 * s; x = (m[7] - m[5]) / s; y = (m[2] - m[6]) / s; z = (m[3] - m[1]) / s;
  } else if (m[0] > m[4] && m[0] > m[8]) {
    s = Math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0;
    w = (m[7] - m[5]) / s; x = 0.25 * s; y = (m[1] + m[3]) / s; z = (m[2] + m[6]) / s;
  } else if (m[4] > m[8]) {
    s = Math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0;
    w = (m[2] - m[6]) / s; x = (m[1] + m[3]) / s; y = 0.25 * s; z = (m[5] + m[7]) / s;
  } else {
    s = Math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0;
    w = (m[3] - m[1]) / s; x = (m[2] + m[6]) / s; y = (m[5] + m[7]) / s; z = 0.25 * s;
  }
  let q = [x, y, z, w];
  const n = Math.hypot(...q) || 1.0;
  q = q.map(v => v / n);
  if (q[3] < 0) q = q.map(v => -v);
  return q;
}
export function wrapAngle(x) { return Math.atan2(Math.sin(x), Math.cos(x)); }
export function yawFromQuat(q) {
  // projected body forward heading yaw atan2(R[1,0], R[0,0]); xyzw
  const x=q[0], y=q[1], z=q[2], w=q[3];
  const r10 = 2.0 * (x*y + z*w);
  const r00 = 1.0 - 2.0 * (y*y + z*z);
  return Math.atan2(r10, r00);
}
export function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  const d = n < 1e-9 ? 1.0 : n;
  return [q[0]/d, q[1]/d, q[2]/d, q[3]/d];
}
// Torch invrot_t: v + 2*cross(xyz, cross(xyz,v) - w*v) where quat xyzw.
export function invRotQuat(q, v) {
  const xyz = [q[0], q[1], q[2]], w = q[3];
  const c1 = [xyz[1]*v[2]-xyz[2]*v[1] - w*v[0],
              xyz[2]*v[0]-xyz[0]*v[2] - w*v[1],
              xyz[0]*v[1]-xyz[1]*v[0] - w*v[2]];
  const c2 = [xyz[1]*c1[2]-xyz[2]*c1[1],
              xyz[2]*c1[0]-xyz[0]*c1[2],
              xyz[0]*c1[1]-xyz[1]*c1[0]];
  return [v[0] + 2*c2[0], v[1] + 2*c2[1], v[2] + 2*c2[2]];
}
export function dot2(a, b) { return a[0]*b[0] + a[1]*b[1]; }
export function deg(x) { return x * DEG; }
export function rad(x) { return x * RAD; }
