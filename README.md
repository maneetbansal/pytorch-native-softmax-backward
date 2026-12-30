# Fused BF16 Softmax Backward for PyTorch CUDA

An investigation and prototype native CUDA optimization for PyTorch
eager softmax backward, targeting contiguous BF16 tensors with a
last-dimension reduction of at most 1024 elements.

The proposed optimization eliminates intermediate tensor materialization
and premature BF16 rounding by fusing the gradient-output product into
the existing persistent CUDA backward kernel.

No `torch.compile` invocation is required to use the proposed native
optimization.

## Results

Unmodified and patched PyTorch were built from the same upstream source
revision, with identical build configurations, and benchmarked on the
same NVIDIA A40.

- PyTorch revision: `676ce37b43b870616f429fa51961dc1957d452b0`
- PyTorch version: `2.17.0a0+git676ce37`
- CUDA: 13.2
- Data type: BF16

### Native CUDA performance

| Shape | Baseline | Patched | Speedup |
|---|---:|---:|---:|
| (32768, 1024) | 620.33 µs | 308.92 µs | 2.01x |
| (128, 1024) | 16.38 µs | 10.29 µs | 1.59x |
| (32768, 1025) | 669.33 µs | 668.96 µs | 1.00x |

The 1025-column workload exercises the existing fallback implementation.

### Memory efficiency and numerical accuracy

For shape `(32768, 1024)`:

| Metric | Baseline | Patched | Improvement |
|---|---:|---:|---:|
| Peak additional CUDA allocation | 128 MiB | 64 MiB | 50% reduction |
| CUDA kernel count | 2 | 1 | 50% reduction |
| RMSE vs. FP64 reference | 3.74242e-6 | 2.65004e-6 | 29.2% reduction |
| Maximum absolute error vs. FP64 | 6.89664e-4 | 4.32211e-4 | 37.3% reduction |

The peak additional allocation includes the returned gradient tensor.
The optimization eliminates a 64 MiB intermediate allocation; it does
not reduce the size of the returned gradient.

Raw results and profiler traces are available in
[results/native-validation-a40](results/native-validation-a40/).

## Optimization opportunity

The gradient of softmax is:

```
dx = y * (g - sum(g * y))
```

where `g` is the upstream gradient and `y` is the saved softmax output.

The native CUDA implementation first materializes:

```cpp
Tensor tmp = grad * output;
```

It then invokes the backward implementation using this intermediate.

For BF16 inputs, the intermediate product is stored in BF16 before
being loaded into the backward kernel for reduction.

This introduces:

1. An additional CUDA kernel launch.
2. An intermediate allocation and associated memory traffic.
3. Premature rounding of the gradient-output product to BF16.

## Proposed native optimization

The patch modifies two files:

- `aten/src/ATen/native/cuda/SoftMax.cu`
- `aten/src/ATen/native/cuda/PersistentSoftmax.cuh`

It introduces a compile-time specialization of the existing persistent
backward kernel that accepts the original upstream gradient and
computes the gradient-output product using FP32 accumulation registers.

The optimized path is restricted to eligible contiguous, same-dtype
BF16 CUDA tensors with a last-dimension reduction of at most 1024
elements. Other cases retain the existing implementation.

The CUDA patch is available at
[patches/native-softmax-bf16.patch](patches/native-softmax-bf16.patch).

## Profiling evidence

For shape `(32768, 1024)`:

| Kernel | Baseline | Patched |
|---|---:|---:|
| Elementwise multiplication | 310.721 µs | Eliminated |
| Persistent softmax backward | 308.386 µs | 306.562 µs |

The patched profiler trace confirms that the fused specialization of
`softmax_warp_backward` executes without a separate multiplication
kernel.

Kernel durations are obtained from a separate profiled invocation;
operation latency is measured using CUDA events.

## Supporting Triton experiments

Before modifying native CUDA, a fused Triton prototype was evaluated
against the PyTorch 2.16.0+cu132 release wheel and TorchInductor.

Shape: `(32768, 1024)`, BF16, NVIDIA A40.

| Implementation | Latency | Peak extra allocation | RMSE vs. FP64 |
|---|---:|---:|---:|
| Native eager | 728.18 µs | 128 MiB | 3.74242e-6 |
| Fused Triton | 355.18 µs | 64 MiB | 2.65004e-6 |
| Compiled ATen operator | 355.63 µs | 64 MiB | 2.65004e-6 |
| Fused Triton with BF16 product rounding | 355.74 µs | 64 MiB | 3.74242e-6 |

The controlled rounding ablation preserves fusion while introducing
BF16 rounding of the intermediate product. The resulting numerical
error is nearly identical to native eager execution.

This supports the conclusion that eliminating intermediate rounding
accounts for the observed numerical improvement.

These exploratory experiments used a different PyTorch build and GPU
instance. Their latency results should not be directly compared with
the source-build validation results.

Raw results are available in
[results/exploratory-a40](results/exploratory-a40/).

## Reproduction

### Benchmark methodology

- Direct invocation of `aten::_softmax_backward_data`.
- Inputs prepared outside the measured region.
- Random seed: 42.
- Warmup iterations: 10.
- Timed iterations per repeat: 30.
- Timing repeats: 5.
- Reported latency: median of the five repeats.
- Peak additional allocated memory measured separately.
- FP64 reference computed from the actual stored BF16 inputs.
- CUDA kernel profiling performed in a separate invocation.

### Build native PyTorch

Run the following in Bash from the evidence repository.

A CUDA development environment, compatible compiler, Python 3.12,
and sufficient storage and memory are required.

```bash
EVIDENCE="$(pwd)"
WORK="$EVIDENCE/../native-repro"
BASE=676ce37b43b870616f429fa51961dc1957d452b0

mkdir -p "$WORK"

git init "$WORK/pytorch"
cd "$WORK/pytorch"

git remote add origin https://github.com/pytorch/pytorch.git
git fetch --depth 1 origin "$BASE"
git checkout --detach FETCH_HEAD

git submodule sync --recursive
git submodule update --init --recursive --depth 1 --jobs 6

python3 -m venv "$WORK/.venv"
source "$WORK/.venv/bin/activate"

python -m pip install -r requirements-build.txt -r requirements.txt

export MAX_JOBS=6
export CMAKE_GENERATOR=Ninja
export TORCH_CUDA_ARCH_LIST="8.6"

export USE_CUDA=1
export USE_KINETO=1
export USE_DISTRIBUTED=0
export USE_NCCL=0
export USE_CUDNN=0
export USE_FLASH_ATTENTION=0
export USE_MEM_EFF_ATTENTION=0
export BUILD_TEST=0

export CMAKE_PREFIX_PATH="$VIRTUAL_ENV"

python -m pip install --no-build-isolation -v -e .
```

These settings build an A40-specific development configuration with
unrelated optional features disabled. Both native variants must use
the same build configuration.

### Benchmark the unmodified build

```bash
cd "$WORK"

for shape in 32768x1024 128x1024 32768x1025; do
    python "$EVIDENCE/bench_backward.py" \
        --impl native \
        --rows "${shape%x*}" \
        --cols "${shape#*x}" \
        --out "$WORK/results/baseline/$shape"
done
```

Ensure the GPU is idle before benchmarking.

### Apply the native patch and rebuild

```bash
cd "$WORK/pytorch"

git apply --check "$EVIDENCE/patches/native-softmax-bf16.patch"
git apply "$EVIDENCE/patches/native-softmax-bf16.patch"

python -m pip install --no-build-isolation -v -e .
```

Reuse the existing build directory and build configuration for the
incremental compilation.

### Benchmark the patched build

```bash
cd "$WORK"

for shape in 32768x1024 128x1024 32768x1025; do
    python "$EVIDENCE/bench_backward.py" \
        --impl native \
        --rows "${shape%x*}" \
        --cols "${shape#*x}" \
        --out "$WORK/results/patched/$shape"
done
```

### Reproduce the supporting Triton experiments

Use a separate environment containing PyTorch `2.16.0+cu132`,
Triton `3.9.0`, and NumPy `2.6.0`.

From the evidence repository, run:

```bash
for impl in native triton compiled-aten triton-rounded; do
    python bench_backward.py \
        --impl "$impl" \
        --rows 32768 \
        --cols 1024 \
        --out "reproduced/exploratory/$impl"
done
```

The original environment details are recorded in the exploratory
results directory.

## Correctness and regression testing

Seven existing PyTorch CUDA tests passed on the patched build,
covering BF16, FP16, FP32, and masked softmax gradient behavior.

```bash
cd "$WORK/pytorch"

python test/test_nn.py -v \
    -k test_softmax_bfloat16_cuda \
    -k test_softmax_results_cuda \
    -k test_softmax_cuda \
    -k test_masked_softmax_grad_cuda
```

An additional deterministic regression test verifies intermediate
precision, non-power-of-two widths, dimension handling, and
representative fallback conditions.

```bash
git apply "$EVIDENCE/patches/softmax-regression-test.patch"

python test/test_nn.py -v \
    -k test_softmax_backward_bfloat16_fused_product_cuda
```

All eight executed tests passed on the patched build.

Test logs are included in `results/native-validation-a40/`.

## Scope and limitations

- The optimization targets native eager CUDA BF16 softmax backward.
- Performance measurements are limited to the three documented
  workloads on NVIDIA A40.
- Other dtypes, layouts, reduction dimensions, and unsupported widths
  retain the existing implementation.
- ROCm is excluded from the new fast path.
- The newly added deterministic regression test was executed on the
  patched build, not the original source build.
- The targeted tests do not constitute exhaustive PyTorch regression
  testing or multi-architecture validation.

## Repository contents

| Path | Purpose |
|---|---|
| `bench_backward.py` | Shared latency, allocation, accuracy, and profiling benchmark |
| `triton_backward.py` | Fused prototype and controlled rounding ablation |
| `patches/` | Tested native CUDA patch and regression test |
| `results/exploratory-a40/` | Exploratory release-wheel measurements |
| `results/native-validation-a40/` | Controlled native source-build measurements and test logs |