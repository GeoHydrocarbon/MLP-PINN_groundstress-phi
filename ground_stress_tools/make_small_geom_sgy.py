import argparse
from pathlib import Path
from typing import List

import numpy as np


def _require_segyio():
    try:
        import segyio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("需要安装 segyio: pip install segyio") from exc
    return segyio


def parse_args():
    parser = argparse.ArgumentParser(description="从原始 SEG-Y 裁剪出小体（前 N 道 / 小样点窗）用于快速测试")
    parser.add_argument("--input_sgy", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\inverted_vpvs_trend_merged.sgy", help="原始几何 SEG-Y（如 DEN.sgy）")
    parser.add_argument("--output_sgy", default = r"E:\AAAA工作-研一\3济阳凹陷\5超压预测\2-机器学习方法\5-PINN\data\jasondata\5950_8302sgy\small_sgys\inverted_vpvs_xl6050_6150", help="输出小体 SEG-Y")
    parser.add_argument("--max_traces", type=int, default=None, help="最多保留多少条 trace")
    parser.add_argument("--trace_start", type=int, default=0, help="从第几条 trace 开始（0-based）")
    parser.add_argument("--trace_stride", type=int, default=1, help="trace 步长（每隔多少条取一条）")
    parser.add_argument("--inline_min", type=int, default=None, help="inline 最小值（可选）")
    parser.add_argument("--inline_max", type=int, default=None, help="inline 最大值（可选）")
    parser.add_argument("--xline_min", type=int, default=6050, help="xline 最小值（可选）")
    parser.add_argument("--xline_max", type=int, default=6150, help="xline 最大值（可选）")
    parser.add_argument("--inline_key", default=21, help="inline header 字段名或字节位置")
    parser.add_argument("--xline_key", default=1, help="xline header 字段名或字节位置")
    parser.add_argument("--sample_start", type=int, default=0, help="样点起点（0-based）")
    parser.add_argument("--sample_end", type=int, default=None, help="样点终点（不含）")
    return parser.parse_args()


def _parse_tracefield(segyio, key):
    if isinstance(key, int):
        return int(key)
    key = str(key)
    if key.isdigit():
        return int(key)
    name = key.upper()
    if hasattr(segyio.TraceField, name):
        return int(getattr(segyio.TraceField, name))
    raise ValueError(f"未知 TraceField: {key}")


def main():
    args = parse_args()
    segyio = _require_segyio()

    with segyio.open(args.input_sgy, "r", ignore_geometry=True) as src:
        n_traces = src.tracecount
        ns = src.samples.size

        sample_start = max(0, int(args.sample_start))
        sample_end = int(args.sample_end) if args.sample_end is not None else ns
        sample_end = min(ns, sample_end)
        if sample_start >= sample_end:
            raise ValueError("sample_start 必须小于 sample_end")

        inline_field = _parse_tracefield(segyio, args.inline_key)
        xline_field = _parse_tracefield(segyio, args.xline_key)

        indices: List[int] = []
        i = max(0, int(args.trace_start))
        stride = max(1, int(args.trace_stride))
        max_traces = None if args.max_traces is None else int(args.max_traces)
        while i < n_traces and (max_traces is None or len(indices) < max_traces):
            hdr = src.header[i]
            inline = int(hdr[inline_field])
            xline = int(hdr[xline_field])
            inline_ok = True if args.inline_min is None else (inline >= args.inline_min)
            inline_ok = inline_ok and (True if args.inline_max is None else (inline <= args.inline_max))
            xline_ok = True if args.xline_min is None else (xline >= args.xline_min)
            xline_ok = xline_ok and (True if args.xline_max is None else (xline <= args.xline_max))
            if inline_ok and xline_ok:
                indices.append(i)
            i += stride

        if not indices:
            raise ValueError("没有选到任何 trace")

        samples = src.samples[sample_start:sample_end]

        spec = segyio.spec()
        spec.sorting = src.sorting
        spec.format = src.format
        spec.samples = samples
        spec.tracecount = len(indices)

        out_path = Path(args.output_sgy)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with segyio.create(out_path, spec) as dst:
            dst.text[0] = src.text[0]
            dst.bin = src.bin
            # 更新样点数
            try:
                dst.bin[segyio.BinField.Samples] = len(samples)
            except Exception:
                pass

            for j, src_idx in enumerate(indices):
                trace = src.trace[src_idx].astype(np.float32)[sample_start:sample_end]
                dst.trace[j] = trace
                dst.header[j] = src.header[src_idx]

    print(f"Saved small geom: {out_path}")


if __name__ == "__main__":
    main()
