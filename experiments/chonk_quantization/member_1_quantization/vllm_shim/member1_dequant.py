"""Torch decoders for the grouped FP8/MXFP4 exports (dequantize-on-load adapter).

Both formats are weight-only with BF16 activations, so decoding a weight to BF16
before the matmul is the same computation a weight-only kernel performs. MXFP4
values times E8M0 powers of two are exactly representable in BF16; FP8 block
scales are FP32, so the decoded value is rounded once to BF16.
"""

import torch

FP8_BLOCK = 128
MXFP4_GROUP = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _matrix_shape(shape):
    rows = int(shape[0])
    cols = 1
    for dim in shape[1:]:
        cols *= int(dim)
    return rows, cols


def dequantize_fp8(weight: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    rows, cols = _matrix_shape(shape)
    if weight.dtype != torch.float8_e4m3fn:
        weight = weight.view(torch.float8_e4m3fn)
    values = weight.reshape(rows, cols).to(torch.float32)
    full = scale.to(device=values.device, dtype=torch.float32)
    full = full.repeat_interleave(FP8_BLOCK, dim=0)[:rows].repeat_interleave(FP8_BLOCK, dim=1)[:, :cols]
    return (values * full).to(torch.bfloat16).reshape(tuple(int(d) for d in shape))


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    rows, cols = _matrix_shape(shape)
    packed = packed.to(torch.uint8)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, -1)[:, :cols].long()
    table = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=packed.device)
    values = table[codes]
    exponent = scale.to(device=packed.device, dtype=torch.float32) - 127.0
    full = torch.exp2(exponent).repeat_interleave(MXFP4_GROUP, dim=1)[:, :cols]
    return (values * full).to(torch.bfloat16).reshape(tuple(int(d) for d in shape))
