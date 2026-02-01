import argparse
import time
from typing import Union

import numpy as np


def _require_segyio():
    try:
        import segyio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("需要安装 segyio: pip install segyio") from exc
    return segyio


def _parse_tracefield(segyio, key: Union[str, int]) -> int:
    if isinstance(key, int):
        return int(key)
    key = str(key)
    if key.isdigit():
        return int(key)
    name = key.upper()
    if hasattr(segyio.TraceField, name):
        return int(getattr(segyio.TraceField, name))
    raise ValueError(f"未知 TraceField: {key}")


def _try_parse_tracefield(segyio, key: Union[str, int]):
    try:
        return _parse_tracefield(segyio, key)
    except Exception:
        return None


def time_to_depth(t_s: Union[float, np.ndarray]) -> np.ndarray:
    t_arr = np.asarray(t_s, dtype=float)
    return 56.3176 + 163.407 * t_arr ** 2 + 874.412 * t_arr


def compute_ac_us_per_ft(den_gcc: np.ndarray, ip_gcc_mps: np.ndarray) -> np.ndarray:
    return 1e6 * 0.3048 * den_gcc / ip_gcc_mps


def compute_vp_mps(ip_gcc_mps: np.ndarray, den_gcc: np.ndarray) -> np.ndarray:
    return ip_gcc_mps / den_gcc


def compute_vs_mps(vp_mps: np.ndarray, vpvs: np.ndarray) -> np.ndarray:
    return vp_mps / vpvs


def compute_porosity_pct(ac_us_per_ft: np.ndarray, den_gcc: np.ndarray) -> np.ndarray:
    return -0.087 * ac_us_per_ft + 24.471 * den_gcc - 43.343


def compute_biot(phi_frac: np.ndarray, phi_c: float = 0.37) -> np.ndarray:
    return np.where(phi_frac <= phi_c, np.power(phi_frac / phi_c, 2 / 3), 1.0)


def compute_shv_mpa(depth_m: np.ndarray, rho_mean_gcc: float = 2.35, g: float = 9.8) -> np.ndarray:
    return rho_mean_gcc * g * depth_m / 1000.0


def compute_poisson_from_vpvs(vpvs: np.ndarray) -> np.ndarray:
    r2 = np.power(vpvs, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        pois = 0.5 * ((r2 - 2.0) / (r2 - 1.0))
    return pois


def compute_youngs_modulus_gpa(den_gcc: np.ndarray, vp_mps: np.ndarray, vs_mps: np.ndarray) -> np.ndarray:
    rho = den_gcc * 1000.0
    G = rho * np.power(vs_mps, 2)
    K = rho * (np.power(vp_mps, 2) - (4.0 / 3.0) * np.power(vs_mps, 2))
    E_pa = 9.0 * K * G / (3.0 * K + G)
    return E_pa / 1e9


def compute_stress_arrays(
    *,
    depth: np.ndarray,
    den_gcc: np.ndarray,
    ip_gcc_mps: np.ndarray,
    vpvs: np.ndarray,
    pp_pred: np.ndarray,
    rho_mean: float,
    g: float,
    phi_c: float,
    epsilon_H: float,
    epsilon_h: float,
    ymod_unit: str,
):
    valid = (den_gcc > 0) & (ip_gcc_mps > 0) & (vpvs > 0)
    den = np.where(valid, den_gcc, np.nan)
    ip = np.where(valid, ip_gcc_mps, np.nan)
    vpvs = np.where(valid, vpvs, np.nan)
    pp = np.where(valid, pp_pred, np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        ac = compute_ac_us_per_ft(den, ip)

    vp = compute_vp_mps(ip, den)
    vs = compute_vs_mps(vp, vpvs)
    pois = compute_poisson_from_vpvs(np.where(vpvs > 1.0, vpvs, np.nan))
    ymod = compute_youngs_modulus_gpa(den, vp, vs)
    phi_pct = compute_porosity_pct(ac, den)

    shv = compute_shv_mpa(depth, rho_mean, g)
    phi_frac = np.clip(phi_pct / 100.0, 0.0, 0.6)
    alpha = compute_biot(phi_frac, phi_c)

    mu = np.where((pois > 0.0) & (pois < 0.49), pois, np.nan)
    # E = ymod * (1000.0 if ymod_unit.lower() == "gpa" else 1.0)
    E = ymod

    valid2 = np.isfinite(mu) & np.isfinite(E) & np.isfinite(pp) & np.isfinite(shv) & np.isfinite(alpha)
    term1 = np.full_like(mu, np.nan, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        term1[valid2] = (mu[valid2] / (1 - mu[valid2])) * (shv[valid2] - alpha[valid2] * pp[valid2])

    sh2 = np.full_like(mu, np.nan, dtype=float)
    sh1 = np.full_like(mu, np.nan, dtype=float)
    denom = (1 - mu ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        sh2[valid2] = alpha[valid2] * pp[valid2] + term1[valid2] + (E[valid2] * epsilon_h) / denom[valid2] + (mu[valid2] * E[valid2] * epsilon_H) / denom[valid2]
        sh1[valid2] = alpha[valid2] * pp[valid2] + term1[valid2] + (E[valid2] * epsilon_H) / denom[valid2] + (mu[valid2] * E[valid2] * epsilon_h) / denom[valid2]

    return sh1, sh2, phi_pct


def parse_args():
    parser = argparse.ArgumentParser(description="直接从 Pp_pred/DEN/Ip/VpVs SEG-Y 计算 SH1/SH2 并写出 SEG-Y，同时输出孔隙度体")
    parser.add_argument("--pp_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\Results\5950_8302_sgy_pp.sgy", help="预测压力 SEG-Y")
    parser.add_argument("--den_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_density_trend_merged.sgy", help="DEN SEG-Y")
    parser.add_argument("--ip_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_impedance_trend_merged.sgy", help="Ip SEG-Y")
    parser.add_argument("--vpvs_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_vpvs_trend_merged.sgy", help="Vp/Vs SEG-Y")
    parser.add_argument("--geom_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_density_trend_merged.sgy", help="输出几何模板（默认用 den_sgy）")
    parser.add_argument("--output_sh1_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\Results\5950_8302sgy_sh1.sgy")
    parser.add_argument("--output_sh2_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\Results\5950_8302sgy_sh2.sgy")
    parser.add_argument("--output_phi_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\Results\5950_8302sgy_phi.sgy")

    parser.add_argument("--inline_key", default=21)
    parser.add_argument("--xline_key", default=1)
    parser.add_argument("--x_key", default=73)
    parser.add_argument("--y_key", default=77)
    parser.add_argument("--t0_ms", type=float, default=None)
    parser.add_argument("--t0_s", type=float, default=None)
    parser.add_argument("--t0_key", default="109")
    parser.add_argument("--t0_unit", default="ms", choices=["s", "ms", "us"])
    parser.add_argument("--t0_offset_s", type=float, default=0.0)
    parser.add_argument("--dt_us", type=float, default=None)

    parser.add_argument("--sample_start", type=int, default=0)
    parser.add_argument("--sample_end", type=int, default=None)
    parser.add_argument("--trace_start", type=int, default=0)
    parser.add_argument("--trace_stride", type=int, default=1)
    parser.add_argument("--max_traces", type=int, default=None)

    parser.add_argument("--den_scale", type=float, default=1000.0)
    parser.add_argument("--ip_scale", type=float, default=1000.0)
    parser.add_argument("--vpvs_scale", type=float, default=1.0)
    parser.add_argument("--fill_value", type=float, default=0.0, help="写入 SEG-Y 的缺失值（建议与原体层外 pad 一致，如 0）")
    parser.add_argument("--progress_every", type=int, default=200)

    parser.add_argument("--epsilon_H", type=float, default=0.65)
    parser.add_argument("--epsilon_h", type=float, default=0.53)
    parser.add_argument("--rho_mean", type=float, default=2.35)
    parser.add_argument("--g", type=float, default=9.8)
    parser.add_argument("--phi_c", type=float, default=0.37)
    parser.add_argument("--ymod_unit", default="gpa", choices=["gpa", "mpa"])
    return parser.parse_args()


def main():
    args = parse_args()
    segyio = _require_segyio()
    geom_sgy = args.geom_sgy or args.den_sgy

    t0_field = None if (args.t0_ms is not None or args.t0_s is not None) else _try_parse_tracefield(segyio, args.t0_key)

    with segyio.open(args.pp_sgy, "r", ignore_geometry=True) as pp_f, \
         segyio.open(args.den_sgy, "r", ignore_geometry=True) as den_f, \
         segyio.open(args.ip_sgy, "r", ignore_geometry=True) as ip_f, \
         segyio.open(args.vpvs_sgy, "r", ignore_geometry=True) as vpvs_f, \
         segyio.open(geom_sgy, "r", ignore_geometry=True) as geom_f:

        n_traces = geom_f.tracecount
        if den_f.tracecount != n_traces or ip_f.tracecount != n_traces or vpvs_f.tracecount != n_traces or pp_f.tracecount != n_traces:
            raise ValueError("输入 SEG-Y 的 trace 数量不一致")

        ns = geom_f.samples.size
        if den_f.samples.size != ns or ip_f.samples.size != ns or vpvs_f.samples.size != ns or pp_f.samples.size != ns:
            raise ValueError("输入 SEG-Y 的采样点数不一致")

        dt_us = float(args.dt_us) if args.dt_us is not None else float(geom_f.bin[segyio.BinField.Interval])
        dt_s = float(dt_us) / 1e6

        sample_start = max(0, int(args.sample_start))
        sample_end = int(args.sample_end) if args.sample_end is not None else ns
        sample_end = min(ns, sample_end)
        if sample_start >= sample_end:
            raise ValueError("sample_start 必须小于 sample_end")

        spec = segyio.spec()
        spec.sorting = geom_f.sorting
        spec.format = geom_f.format
        spec.samples = geom_f.samples
        spec.ilines = geom_f.ilines if hasattr(geom_f, "ilines") else None
        spec.xlines = geom_f.xlines if hasattr(geom_f, "xlines") else None
        spec.tracecount = geom_f.tracecount

        with segyio.create(args.output_sh1_sgy, spec) as dst_sh1, \
             segyio.create(args.output_sh2_sgy, spec) as dst_sh2, \
             segyio.create(args.output_phi_sgy, spec) as dst_phi:

            for dst in (dst_sh1, dst_sh2, dst_phi):
                dst.text[0] = geom_f.text[0]
                dst.bin = geom_f.bin
                for i in range(geom_f.tracecount):
                    dst.header[i] = geom_f.header[i]

            total_traces = int(args.max_traces) if args.max_traces is not None else (n_traces - int(args.trace_start) + int(args.trace_stride) - 1) // int(args.trace_stride)
            start_time = time.time()
            last_print_time = start_time
            last_print_count = 0

            processed = 0
            trace_iter = range(int(args.trace_start), n_traces, max(1, int(args.trace_stride)))
            for trace_idx in trace_iter:
                if args.max_traces is not None and processed >= int(args.max_traces):
                    break

                if args.t0_ms is not None:
                    t0_s = args.t0_ms / 1000.0
                elif args.t0_s is not None:
                    t0_s = float(args.t0_s)
                elif t0_field is None:
                    t0_s = 0.0
                else:
                    try:
                        t0_raw = float(geom_f.header[trace_idx][t0_field])
                    except Exception:
                        t0_raw = 0.0
                    if args.t0_unit == "s":
                        t0_s = t0_raw
                    elif args.t0_unit == "us":
                        t0_s = t0_raw / 1e6
                    else:
                        t0_s = t0_raw / 1000.0
                t0_s = t0_s + float(args.t0_offset_s)

                time_s_full = t0_s + np.arange(ns) * dt_s
                time_s = time_s_full[sample_start:sample_end]
                depth = time_to_depth(time_s)

                den = den_f.trace[trace_idx].astype(float)[sample_start:sample_end] / args.den_scale
                ip = ip_f.trace[trace_idx].astype(float)[sample_start:sample_end] / args.ip_scale
                vpvs = vpvs_f.trace[trace_idx].astype(float)[sample_start:sample_end] / args.vpvs_scale
                pp = pp_f.trace[trace_idx].astype(float)[sample_start:sample_end]

                sh1, sh2, phi_pct = compute_stress_arrays(
                    depth=depth,
                    den_gcc=den,
                    ip_gcc_mps=ip,
                    vpvs=vpvs,
                    pp_pred=pp,
                    rho_mean=args.rho_mean,
                    g=args.g,
                    phi_c=args.phi_c,
                    epsilon_H=args.epsilon_H,
                    epsilon_h=args.epsilon_h,
                    ymod_unit=args.ymod_unit,
                )

                vec_sh1 = np.full(ns, args.fill_value, dtype=float)
                vec_sh2 = np.full(ns, args.fill_value, dtype=float)
                vec_phi = np.full(ns, args.fill_value, dtype=float)
                sample_idx = np.arange(sample_start, sample_end, dtype=int)
                good1 = np.isfinite(sh1)
                good2 = np.isfinite(sh2)
                goodp = np.isfinite(phi_pct)
                vec_sh1[sample_idx[good1]] = sh1[good1]
                vec_sh2[sample_idx[good2]] = sh2[good2]
                vec_phi[sample_idx[goodp]] = phi_pct[goodp]

                dst_sh1.trace[trace_idx] = vec_sh1.astype(np.float32)
                dst_sh2.trace[trace_idx] = vec_sh2.astype(np.float32)
                dst_phi.trace[trace_idx] = vec_phi.astype(np.float32)

                processed += 1
                if args.progress_every > 0 and (processed == 1 or processed == total_traces or processed % args.progress_every == 0):
                    now = time.time()
                    elapsed = now - start_time
                    ratio = processed / max(total_traces, 1)
                    mins = int(elapsed // 60)
                    secs = int(elapsed % 60)
                    dt = max(now - last_print_time, 1e-6)
                    dn = processed - last_print_count
                    inst_rate = dn / dt
                    avg_rate = processed / max(elapsed, 1e-6)
                    eta_sec = (total_traces - processed) / max(avg_rate, 1e-6)
                    eta_mins = int(eta_sec // 60)
                    eta_secs = int(eta_sec % 60)
                    print(
                        f"Progress {processed}/{total_traces} ({ratio:.1%}), "
                        f"elapsed {mins:02d}:{secs:02d}, "
                        f"rate {inst_rate:.2f}/s (avg {avg_rate:.2f}/s), "
                        f"ETA {eta_mins:02d}:{eta_secs:02d}"
                    )
                    last_print_time = now
                    last_print_count = processed

    print(f"Saved SH1 SGY: {args.output_sh1_sgy}")
    print(f"Saved SH2 SGY: {args.output_sh2_sgy}")
    print(f"Saved PHI SGY: {args.output_phi_sgy}")


if __name__ == "__main__":
    main()
