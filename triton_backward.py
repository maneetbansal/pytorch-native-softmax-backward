import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_backward_kernel(
    G,
    Y,
    DX,
    COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * COLS + cols
    mask = cols < COLS

    g = tl.load(G + offsets, mask=mask, other=0).to(tl.float32)
    y = tl.load(Y + offsets, mask=mask, other=0).to(tl.float32)

    p = g * y

    if ROUND_PRODUCT:
        p = p.to(tl.bfloat16).to(tl.float32)

    s = tl.sum(p, axis=0)

    dx = p - y * s

    tl.store(DX + offsets, dx, mask=mask)


def triton_backward(g, y, *, round_product=False):
    assert g.ndim == 2
    assert g.shape == y.shape
    assert g.is_contiguous() and y.is_contiguous()
    assert g.is_cuda and g.device == y.device
    assert g.dtype == y.dtype == torch.bfloat16

    rows, cols = g.shape

    assert rows > 0 and 0 < cols <= 1024

    dx = torch.empty_like(g)

    _softmax_backward_kernel[(rows,)](
        g,
        y,
        dx,
        COLS=cols,
        BLOCK_SIZE=triton.next_power_of_2(cols),
        ROUND_PRODUCT=round_product,
        num_warps=4,
        enable_fp_fusion=False,
    )

    return dx
