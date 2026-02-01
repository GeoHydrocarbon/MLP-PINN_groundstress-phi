import argparse
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd


def _require_segyio():
    try:
        import segyio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("需要安装 segyio: pip install segyio") from exc
    return segyio


def _parse_tracefield(segyio, key: Union[str, int]) -> int:
    # 支持数字（字节位置）或 segyio.TraceField 名称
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


def compute_is(den_gcc: np.ndarray, vs_mps: np.ndarray) -> np.ndarray:
    return den_gcc * vs_mps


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


def compute_porosity_pct(ac_us_per_ft: np.ndarray, den_gcc: np.ndarray) -> np.ndarray:
    return -0.087 * ac_us_per_ft + 24.471 * den_gcc - 43.343


def compute_shv_mpa(depth_m: np.ndarray, rho_mean_gcc: float = 2.35, g: float = 9.8) -> np.ndarray:
    return rho_mean_gcc * g * depth_m / 1000.0


def _read_trace_header(f, idx: int, inline_field: int, xline_field: int, x_field: int, y_field: int) -> Tuple[int, int, float, float]:
    hdr = f.header[idx]
    return int(hdr[inline_field]), int(hdr[xline_field]), float(hdr[x_field]), float(hdr[y_field])


def parse_args():
    parser = argparse.ArgumentParser(description="从 DEN/Ip/VpVs 三个 SEG-Y 体生成特征 CSV（每条道一个文件）")
    parser.add_argument("--den_sgy", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_density_trend_merged.sgy", help="DEN SEG-Y 路径")
    parser.add_argument("--ip_sgy", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_impedance_trend_merged.sgy", help="Ip SEG-Y 路径")
    parser.add_argument("--vpvs_sgy", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_vpvs_trend_merged.sgy", help="Vp/Vs SEG-Y 路径")
    parser.add_argument("--output_dir", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\features", help="输出目录（每条道一个 *_features.csv）")
    parser.add_argument("--output_index", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\features\index.csv", help="可选：输出 trace 索引表 CSV")

    parser.add_argument("--inline_key", default=21, help="inline header 字段名或字节位置")
    parser.add_argument("--xline_key", default=1, help="xline header 字段名或字节位置")
    parser.add_argument("--x_key", default=73, help="X 坐标 header 字段名或字节位置")
    parser.add_argument("--y_key", default=77, help="Y 坐标 header 字段名或字节位置")
    parser.add_argument("--t0_ms", type=float, default=None, help="强制起始时间（ms），优先级最高")
    parser.add_argument("--t0_s", type=float, default=None, help="强制起始时间（s），优先级仅次于 --t0_ms")
    parser.add_argument("--t0_key", default="109", help="起始时间 header 字段名或字节位置（你截图里是 109）")
    parser.add_argument("--t0_unit", default="ms", choices=["s", "ms", "us"], help="t0_key 读取到的数值单位")
    parser.add_argument("--t0_offset_s", type=float, default=0.0, help="在 t0 基础上再增加偏移（秒）")
    parser.add_argument("--dt_us", type=float, default=None, help="强制采样间隔（us），不填则用 binary header Interval")

    parser.add_argument("--max_traces", type=int, default=None, help="只处理前 N 条 trace（用于快速测试）")
    parser.add_argument("--trace_start", type=int, default=0, help="从第几个 trace 开始（0-based）")
    parser.add_argument("--trace_stride", type=int, default=1, help="trace 步长（例如 10 表示每隔 10 条取一条）")
    parser.add_argument("--sample_start", type=int, default=0, help="只读取样点区间起点（0-based）")
    parser.add_argument("--sample_end", type=int, default=None, help="只读取样点区间终点（不含）")

    parser.add_argument("--den_scale", type=float, default=1000.0, help="DEN 单位缩放（kg/m3 -> g/cc 默认 /1000）")
    parser.add_argument("--ip_scale", type=float, default=1000.0, help="Ip 单位缩放（kg/m3*m/s -> g/cc*m/s 默认 /1000）")
    parser.add_argument("--vpvs_scale", type=float, default=1.0)

    parser.add_argument("--rho_mean", type=float, default=2.35)
    parser.add_argument("--g", type=float, default=9.8)
    return parser.parse_args()


def main():
    args = parse_args()
    segyio = _require_segyio()

    inline_field = _parse_tracefield(segyio, args.inline_key)
    xline_field = _parse_tracefield(segyio, args.xline_key)
    x_field = _parse_tracefield(segyio, args.x_key)
    y_field = _parse_tracefield(segyio, args.y_key)
    t0_field = None if (args.t0_ms is not None or args.t0_s is not None) else _try_parse_tracefield(segyio, args.t0_key)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with segyio.open(args.den_sgy, "r", ignore_geometry=True) as den_f, \
         segyio.open(args.ip_sgy, "r", ignore_geometry=True) as ip_f, \
         segyio.open(args.vpvs_sgy, "r", ignore_geometry=True) as vpvs_f:

        n_traces = den_f.tracecount
        if ip_f.tracecount != n_traces or vpvs_f.tracecount != n_traces:
            raise ValueError("三个 SEG-Y 的 trace 数量不一致")

        ns = den_f.samples.size
        if ip_f.samples.size != ns or vpvs_f.samples.size != ns:
            raise ValueError("三个 SEG-Y 的采样点数不一致")

        dt_us = float(args.dt_us) if args.dt_us is not None else float(den_f.bin[segyio.BinField.Interval])
        dt_s = float(dt_us) / 1e6

        index_rows = []

        sample_start = max(0, int(args.sample_start))
        sample_end = int(args.sample_end) if args.sample_end is not None else ns
        sample_end = min(ns, sample_end)
        if sample_start >= sample_end:
            raise ValueError(f"sample_start({sample_start}) 必须小于 sample_end({sample_end})")

        processed = 0
        trace_iter = range(int(args.trace_start), n_traces, max(1, int(args.trace_stride)))
        for i in trace_iter:
            if args.max_traces is not None and processed >= int(args.max_traces):
                break
            inline, xline, x, y = _read_trace_header(den_f, i, inline_field, xline_field, x_field, y_field)

            if args.t0_ms is not None:
                t0_s = args.t0_ms / 1000.0
            elif args.t0_s is not None:
                t0_s = float(args.t0_s)
            elif t0_field is None:
                t0_s = 0.0
            else:
                try:
                    t0_raw = float(den_f.header[i][t0_field])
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

            den = den_f.trace[i].astype(float)[sample_start:sample_end] / args.den_scale
            ip = ip_f.trace[i].astype(float)[sample_start:sample_end] / args.ip_scale
            vpvs = vpvs_f.trace[i].astype(float)[sample_start:sample_end] / args.vpvs_scale

            # 体是“不平层面”的层段体：层外通常用 0 填充。这里将层外统一置为 NaN，
            # 避免后续 AC/Vp/Vs/POIS/YMOD 计算出 Inf/非物理值。
            valid = (den > 0) & (ip > 0) & (vpvs > 0)
            den = np.where(valid, den, np.nan)
            ip = np.where(valid, ip, np.nan)
            vpvs = np.where(valid, vpvs, np.nan)

            with np.errstate(invalid="ignore", divide="ignore"):
                ac = compute_ac_us_per_ft(den, ip)

            vp = compute_vp_mps(ip, den)
            vs = compute_vs_mps(vp, vpvs)
            is_ = compute_is(den, vs)
            # Vp/Vs 合理范围通常 > 1；不合理值置 NaN，避免 POIS=1 等异常
            vpvs_for_pois = np.where(vpvs > 1.0, vpvs, np.nan)
            pois = compute_poisson_from_vpvs(vpvs_for_pois)
            ymod = compute_youngs_modulus_gpa(den, vp, vs)
            phi = compute_porosity_pct(ac, den)
            shv = compute_shv_mpa(depth, rho_mean_gcc=args.rho_mean, g=args.g)

            df = pd.DataFrame(
                {
                    "time_s": time_s,
                    "Depth": depth,
                    "AC": ac,
                    "DEN": den,
                    "Ip": ip,
                    "VpVs": vpvs,
                    "Vp": vp,
                    "Vs": vs,
                    "Is": is_,
                    "POIS": pois,
                    "YMOD": ymod,
                    "phi_pct": phi,
                    "SHV": shv,
                    "valid_mask": valid.astype(int),
                    "inline": inline,
                    "xline": xline,
                    "x": x,
                    "y": y,
                    "trace_idx": i,
                    "sample_idx": np.arange(sample_start, sample_end, dtype=int),
                }
            )

            out_path = out_dir / f"trace_in{inline}_xl{xline}_features.csv"
            df.to_csv(out_path, index=False)

            index_rows.append(
                {
                    "trace_idx": i,
                    "inline": inline,
                    "xline": xline,
                    "x": x,
                    "y": y,
                    "file": str(out_path),
                }
            )
            processed += 1

        if args.output_index:
            pd.DataFrame(index_rows).to_csv(args.output_index, index=False)

    print(f"Saved per-trace features to: {out_dir}")


if __name__ == "__main__":
    main()
