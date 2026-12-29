import argparse
import json
import statistics
from pathlib import Path

import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--impl",
        choices=[
            "native",
            "triton",
            "compiled-aten",
            "triton-rounded",
        ],
        default="native",
    )
    args = parser.parse_args()

    assert torch.cuda.is_available()

    args.out.mkdir(parents=True, exist_ok=False)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    shape = (args.rows, args.cols)

    torch.manual_seed(args.seed)

    # Prepare inputs outside the measured region.
    g = torch.randn(shape, device=device, dtype=dtype)
    y = torch.softmax(
        torch.randn(shape, device=device, dtype=dtype),
        dim=-1,
    )

    op = torch.ops.aten._softmax_backward_data.default

    def native_backward(g, y):
        return op(g, y, -1, y.dtype)

    triton_version = None

    if args.impl == "native":
        impl = native_backward

    elif args.impl == "compiled-aten":
        import triton

        triton_version = triton.__version__

        impl = torch.compile(
            native_backward,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )

    else:
        import triton
        from triton_backward import triton_backward

        triton_version = triton.__version__

        def impl(g, y):
            return triton_backward(
                g,
                y,
                round_product=(args.impl == "triton-rounded"),
            )

    def backward():
        return impl(g, y)

    # 1. Warmup
    for _ in range(args.warmup):
        backward()

    torch.cuda.synchronize()

    # 2. Latency
    latencies = []

    for _ in range(args.repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(args.iters):
            backward()

        end.record()
        end.synchronize()

        latencies.append(start.elapsed_time(end) / args.iters)

    # 3. Peak additional allocated memory
    torch.cuda.synchronize()

    baseline_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    dx = backward()
    torch.cuda.synchronize()

    peak_extra_bytes = torch.cuda.max_memory_allocated(device) - baseline_bytes

    # 4. Numerical accuracy against FP64
    squared_error = 0.0
    max_abs_error = 0.0
    max_rounded_error = 0.0

    # Evaluate every element in chunks to limit memory usage.
    for start_row in range(0, args.rows, 1024):
        end_row = min(start_row + 1024, args.rows)

        g64 = g[start_row:end_row].double()
        y64 = y[start_row:end_row].double()
        dx64 = dx[start_row:end_row].double()

        ref = y64 * (g64 - (g64 * y64).sum(dim=-1, keepdim=True))

        error = dx64 - ref

        squared_error += error.square().sum().item()

        max_abs_error = max(
            max_abs_error,
            error.abs().max().item(),
        )

        rounded_ref = ref.to(dtype).double()

        max_rounded_error = max(
            max_rounded_error,
            (dx64 - rounded_ref).abs().max().item(),
        )

    rmse = (squared_error / g.numel()) ** 0.5

    del dx

    # 5. Profile one separate warmed invocation.
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        backward()
        torch.cuda.synchronize()

    trace_path = args.out / f"{args.impl}_trace.json"
    prof.export_chrome_trace(str(trace_path))

    trace = json.loads(trace_path.read_text())

    kernels = [
        {
            "name": event["name"],
            "duration_us": event.get("dur"),
        }
        for event in trace["traceEvents"]
        if event.get("cat") == "kernel"
    ]

    result = {
        "torch_version": str(torch.__version__),
        "torch_git_version": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "implementation": args.impl,
        "triton_version": triton_version,
        "gpu": torch.cuda.get_device_name(device),
        "operator_schema": str(op._schema),
        "shape": list(shape),
        "dtype": str(dtype),
        "seed": args.seed,
        "warmup": args.warmup,
        "iterations_per_repeat": args.iters,
        "latency_repeats_ms": latencies,
        "median_latency_ms": statistics.median(latencies),
        "peak_extra_memory_bytes": peak_extra_bytes,
        "peak_extra_memory_mib": peak_extra_bytes / 2**20,
        "output_memory_mib": (g.numel() * g.element_size() / 2**20),
        "rmse_vs_fp64": rmse,
        "max_abs_error_vs_fp64": max_abs_error,
        "max_abs_error_vs_rounded_fp64": max_rounded_error,
        "kernel_count": len(kernels),
        "kernels": kernels,
    }

    (args.out / "result.json").write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
