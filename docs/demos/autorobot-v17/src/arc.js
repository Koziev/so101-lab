// Timed-arc evaluation constants/functions (logic_r12.py).
export function rampedIntegral(cmd, slew, durationS) {
  const c = Number(cmd), s = Number(slew), T = Number(durationS);
  if (T <= 0 || c === 0) return 0;
  const a = Math.abs(c), sign = c > 0 ? 1 : -1;
  if (s <= 0) return sign * a * T;
  const tr = a / s;
  if (tr >= T) return sign * 0.5 * s * T * T;
  return sign * a * (T - 0.5 * tr);
}
export function expectedArcYawRad(direction, vx, radius, durationS, slewYaw) {
  const sign = String(direction).toLowerCase() === 'cw' ? -1 : 1;
  return rampedIntegral(sign * Math.abs(vx) / Math.abs(radius), slewYaw, durationS);
}
export function expectedArcPathLenM(vx, durationS, slewLin) {
  return Math.abs(rampedIntegral(Math.abs(vx), slewLin, durationS));
}
export function evaluateTimedArc(metrics, seg, cfg) {
  const dur = Number(cfg.duration_s), win = cfg.window_ticks | 0;
  const direction = String(seg.direction || '').toLowerCase();
  const sign = direction === 'cw' ? -1 : 1;
  const vx = Number(seg.vx_cmd_mps ?? cfg.forward_vx_mps);
  const radius = Number(seg.radius_m ?? cfg.radius_m);
  const expYaw = expectedArcYawRad(direction, vx, radius, dur, cfg.slew_yaw_radps2);
  const yaw = metrics.signed_yaw_rad ?? NaN, fwd = metrics.forward_displacement_m ?? NaN;
  const fitR = metrics.fit_radius_m ?? NaN, fitRms = metrics.fit_rms_residual_m ?? NaN;
  const ticks = metrics.active_ticks ?? -1, activeS = metrics.active_duration_s ?? NaN;
  const safetyOk = !!metrics.safety_ok;
  const checks = {
    window_ticks_exact: ticks === win,
    duration_exact: Math.abs(activeS - dur) <= 1e-6,
    direction_sign_ok: (sign * yaw >= 0 && Math.abs(yaw) >= 0.20 && sign * yaw > 0),
    signed_yaw_in_tol: Number.isFinite(yaw) && Math.abs(yaw - expYaw) <= cfg.signed_yaw_abs_tol_rad,
    forward_displacement_ok: Number.isFinite(fwd) && fwd >= cfg.min_forward_displacement_m,
    fit_radius_ok: Number.isFinite(fitR) && fitR >= cfg.fit_radius_min_m && fitR <= cfg.fit_radius_max_m,
    fit_rms_ok: Number.isFinite(fitRms) && fitRms >= 0 && fitRms <= cfg.fit_rms_max_m,
    safety_ok: safetyOk,
  };
  const ok = Object.values(checks).every(Boolean);
  let reason = null;
  if (!ok) {
    if (!checks.safety_ok) reason = 'safety_failure';
    else if (!checks.window_ticks_exact || !checks.duration_exact) reason = 'window_not_exact_2s';
    else if (!checks.direction_sign_ok) reason = 'direction_sign_or_magnitude_failure';
    else if (!checks.signed_yaw_in_tol) reason = `signed_yaw_error:${yaw.toFixed(4)}_expected:${expYaw.toFixed(4)}`;
    else if (!checks.forward_displacement_ok) reason = `forward_displacement_below_min:${fwd.toFixed(4)}`;
    else if (!checks.fit_radius_ok) reason = `fit_radius_out_of_range:${fitR.toFixed(4)}`;
    else reason = `fit_rms_too_large:${fitRms.toFixed(4)}`;
  }
  return [!!ok, reason, { pass: !!ok, failure_cause: reason, checks,
    expected_signed_yaw_rad: expYaw, expected_path_len_m: expectedArcPathLenM(vx, dur, cfg.slew_lin_mps2),
    target_vx_mps: vx, target_wz_radps: sign * Math.abs(vx) / Math.abs(radius) }];
}
