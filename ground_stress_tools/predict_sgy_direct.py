import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch


def _require_segyio():
    try:
        import segyio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("需要安装 segyio: pip install segyio") from exc
    return segyio


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_repo_on_path():
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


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


def build_sequences_from_features(features: np.ndarray, seq_len: int, scaler):
    mask = np.isfinite(features).all(axis=1)
    scaled = scaler.transform(np.nan_to_num(features, nan=0.0))
    sequences, idx = [], []
    for end_idx in range(seq_len, len(features) + 1):
        if not mask[end_idx - seq_len:end_idx].all():
            continue
        sequences.append(scaled[end_idx - seq_len:end_idx])
        idx.append(end_idx - 1)
    if not sequences:
        return None, None
    tensor = torch.from_numpy(np.stack(sequences)).float()
    return tensor, np.array(idx, dtype=int)


def parse_args():
    parser = argparse.ArgumentParser(description="直接从 DEN/Ip/VpVs SEG-Y 推理压力并写回 SEG-Y（不落地 features CSV）")
    parser.add_argument("--den_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_density_trend_merged.sgy")
    parser.add_argument("--ip_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_impedance_trend_merged.sgy")
    parser.add_argument("--vpvs_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_vpvs_trend_merged.sgy")
    parser.add_argument("--geom_sgy", default=None, help="输出几何模板（默认用 den_sgy）")
    parser.add_argument("--output_sgy", default=r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\Results\5950_8302_sgy_pp.sgy")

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

    parser.add_argument("--fill_value", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=200)

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--alias", default="N873_fortrain_Ip_mlp")
    parser.add_argument("--registry", default="models/registry.json")
    parser.add_argument("--scaler_path", default="models/scaler.pkl")
    return parser.parse_args()


def main():
    args = parse_args()
    _ensure_repo_on_path()
    segyio = _require_segyio()

    from predict_seismic import (
        FEATURE_COLUMNS,
        resolve_model_sources,
        load_model,
        restore_scaler,
    )

    config, config_path, checkpoint_path, scaler_path, registry_entry = resolve_model_sources(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(config, checkpoint_path, device)
    scaler = restore_scaler(Path(scaler_path), checkpoint)
    seq_len = config["data"].get("sequence_length", 1)
    batch_size = args.batch_size or config["training"]["batch_size"]

    geom_sgy = args.geom_sgy or args.den_sgy

    inline_field = _parse_tracefield(segyio, args.inline_key)
    xline_field = _parse_tracefield(segyio, args.xline_key)
    x_field = _parse_tracefield(segyio, args.x_key)
    y_field = _parse_tracefield(segyio, args.y_key)
    t0_field = None if (args.t0_ms is not None or args.t0_s is not None) else _try_parse_tracefield(segyio, args.t0_key)

    with segyio.open(args.den_sgy, "r", ignore_geometry=True) as den_f, \
         segyio.open(args.ip_sgy, "r", ignore_geometry=True) as ip_f, \
         segyio.open(args.vpvs_sgy, "r", ignore_geometry=True) as vpvs_f, \
         segyio.open(geom_sgy, "r", ignore_geometry=True) as geom_f:

        n_traces = den_f.tracecount
        if ip_f.tracecount != n_traces or vpvs_f.tracecount != n_traces:
            raise ValueError("三个 SEG-Y 的 trace 数量不一致")

        ns = den_f.samples.size
        if ip_f.samples.size != ns or vpvs_f.samples.size != ns:
            raise ValueError("三个 SEG-Y 的采样点数不一致")

        dt_us = float(args.dt_us) if args.dt_us is not None else float(den_f.bin[segyio.BinField.Interval])
        dt_s = float(dt_us) / 1e6

        sample_start = max(0, int(args.sample_start))
        sample_end = int(args.sample_end) if args.sample_end is not None else ns
        sample_end = min(ns, sample_end)
        if sample_start >= sample_end:
            raise ValueError(f"sample_start({sample_start}) 必须小于 sample_end({sample_end})")

        spec = segyio.spec()
        spec.sorting = geom_f.sorting
        spec.format = geom_f.format
        spec.samples = geom_f.samples
        spec.ilines = geom_f.ilines if hasattr(geom_f, "ilines") else None
        spec.xlines = geom_f.xlines if hasattr(geom_f, "xlines") else None
        spec.tracecount = geom_f.tracecount

        with segyio.create(args.output_sgy, spec) as dst:
            dst.text[0] = geom_f.text[0]
            dst.bin = geom_f.bin
            for i in range(geom_f.tracecount):
                dst.header[i] = geom_f.header[i]

            total_files = int(args.max_traces) if args.max_traces is not None else (n_traces - int(args.trace_start) + int(args.trace_stride) - 1) // int(args.trace_stride)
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
                        t0_raw = float(den_f.header[trace_idx][t0_field])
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

                valid = (den > 0) & (ip > 0) & (vpvs > 0)
                den = np.where(valid, den, np.nan)
                ip = np.where(valid, ip, np.nan)
                vpvs = np.where(valid, vpvs, np.nan)

                with np.errstate(invalid="ignore", divide="ignore"):
                    ac = compute_ac_us_per_ft(den, ip)

                features = np.column_stack([depth, ac, den, ip])
                if list(FEATURE_COLUMNS) != ["Depth", "AC", "DEN", "Ip"]:
                    raise ValueError(f"当前 FEATURE_COLUMNS={FEATURE_COLUMNS} 与本脚本不一致")

                sequences, idx = build_sequences_from_features(features, seq_len, scaler)
                full_pred = np.full(len(features), np.nan, dtype=float)
                if sequences is not None and idx is not None:
                    dataset = torch.utils.data.TensorDataset(sequences)
                    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
                    preds = []
                    model.eval()
                    with torch.no_grad():
                        for (batch,) in loader:
                            outputs = model(batch.to(device))
                            preds.append(outputs.cpu().numpy())
                    preds_arr = np.concatenate(preds, axis=0).squeeze(-1)
                    full_pred[idx] = preds_arr

                vec_full = np.full(ns, args.fill_value, dtype=float)
                sample_idx = np.arange(sample_start, sample_end, dtype=int)
                good = np.isfinite(full_pred)
                vec_full[sample_idx[good]] = full_pred[good]
                dst.trace[trace_idx] = vec_full.astype(np.float32)

                processed += 1
                if args.progress_every > 0 and (processed == 1 or processed == total_files or processed % args.progress_every == 0):
                    now = time.time()
                    elapsed = now - start_time
                    ratio = processed / max(total_files, 1)
                    mins = int(elapsed // 60)
                    secs = int(elapsed % 60)
                    dt = max(now - last_print_time, 1e-6)
                    dn = processed - last_print_count
                    inst_rate = dn / dt
                    avg_rate = processed / max(elapsed, 1e-6)
                    eta_sec = (total_files - processed) / max(avg_rate, 1e-6)
                    eta_mins = int(eta_sec // 60)
                    eta_secs = int(eta_sec % 60)
                    print(
                        f"Progress {processed}/{total_files} ({ratio:.1%}), "
                        f"elapsed {mins:02d}:{secs:02d}, "
                        f"rate {inst_rate:.2f}/s (avg {avg_rate:.2f}/s), "
                        f"ETA {eta_mins:02d}:{eta_secs:02d}"
                    )
                    last_print_time = now
                    last_print_count = processed

    print(f"Saved SGY: {args.output_sgy}")


if __name__ == "__main__":
    main()
