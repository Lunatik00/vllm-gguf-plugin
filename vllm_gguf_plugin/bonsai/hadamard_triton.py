# SPDX-License-Identifier: Apache-2.0
"""Rotación de Hadamard de Bonsai en un solo kernel Triton (signos + FWHT + cast).

Cada programa transforma un bloque de 1024 valores de una fila: lee la activación una
vez, aplica los signos en fp32, hace la FWHT normalizada y escribe en el dtype pedido
(bf16, o fp16 directamente para Marlin en la variante B). Sustituye a los ~6 kernels de
la versión torch (``x * signos``, ``float()``, GEMM fp32 contra H, reducción split-K,
``to(dtype)``).

FWHT de 1024 como 32 × 32: con el índice i = 32·a + b, la Hadamard de Sylvester cumple
H₁₀₂₄[i, j] = H₃₂[a, a']·H₃₂[b, b'] (popcount(i & j) = popcount(a & a') + popcount(b & b')),
así que si X[a, b] = x[32a + b], H₁₀₂₄·x = vec(H₃₂ · X · H₃₂). Son dos productos de
32 × 32 × 32 en registros con H₃₂ = ±1 sin normalizar (generada en el kernel) y una
escala final 1/32. Los productos van en fp32 IEEE (FMA, sin TF32): mismo orden de
error que la referencia fp32.

Bloque general b = 2^(2t) o 2^(2t+1): se usa LADO_A × LADO_B con LADO_A·LADO_B = b.
Bonsai usa 1024.

``inversa=True`` aplica los signos después de la FWHT (h = s ⊙ H(z), tabla latente del
embedding); si no, antes (x' = H(s ⊙ x), entrada de un lineal plegado).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _hadamard_pm1(LADO: tl.constexpr):
    """H de Sylvester LADO × LADO sin normalizar (±1) en fp32."""
    i = tl.arange(0, LADO)
    y = i[:, None] & i[None, :]
    p = y & 0
    for bit in tl.static_range(0, 8):
        p ^= (y >> bit) & 1
    return 1.0 - 2.0 * p.to(tl.float32)


@triton.jit
def _rotar_hadamard_kernel(
    x_ptr,
    s_ptr,
    y_ptr,
    sx,
    sy,
    escala,
    LADO_A: tl.constexpr,
    LADO_B: tl.constexpr,
    INVERSA: tl.constexpr,
    CON_SIGNOS: tl.constexpr,
):
    fila = tl.program_id(0).to(tl.int64)
    blq = tl.program_id(1)
    a = tl.arange(0, LADO_A)
    b = tl.arange(0, LADO_B)
    off = blq * (LADO_A * LADO_B) + a[:, None] * LADO_B + b[None, :]
    x = tl.load(x_ptr + fila * sx + off).to(tl.float32)
    if CON_SIGNOS:
        s = tl.load(s_ptr + off)
    if CON_SIGNOS and not INVERSA:
        x = x * s
    t = tl.dot(_hadamard_pm1(LADO_A), x, input_precision="ieee")
    y = tl.dot(t, _hadamard_pm1(LADO_B), input_precision="ieee") * escala
    if CON_SIGNOS and INVERSA:
        y = y * s
    tl.store(y_ptr + fila * sy + off, y.to(y_ptr.dtype.element_ty))


def _lados(bloque: int) -> tuple[int, int]:
    if bloque < 256 or bloque & (bloque - 1):
        # tl.dot necesita lados >= 16
        raise ValueError(f"bloque {bloque}: el kernel Triton pide potencia de 2 >= 256")
    t = bloque.bit_length() - 1
    return 1 << (t - t // 2), 1 << (t // 2)


_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
#: código de dtype de salida del op (el esquema del op no lleva torch.dtype)
_SALIDAS = (None, torch.float16, torch.bfloat16, torch.float32)


def rotar_hadamard(
    x: torch.Tensor,
    signos: torch.Tensor | None,
    bloque: int,
    inversa: bool,
    salida: int,
) -> torch.Tensor:
    """x [m, ancho] -> [m, ancho] en ``_SALIDAS[salida]`` (0: el dtype de x).
    ``signos`` fp32 [ancho] contiguo, o None."""
    m, ancho = x.shape
    if ancho % bloque:
        raise ValueError(f"ancho {ancho} no es múltiplo del bloque {bloque}")
    if x.stride(1) != 1:
        x = x.contiguous()
    dtype = _SALIDAS[salida] or x.dtype
    y = torch.empty((m, ancho), dtype=dtype, device=x.device)
    if m == 0:
        return y
    la, lb = _lados(bloque)
    _rotar_hadamard_kernel[(m, ancho // bloque)](
        x,
        signos if signos is not None else x,
        y,
        x.stride(0),
        y.stride(0),
        1.0 / math.sqrt(bloque),
        LADO_A=la,
        LADO_B=lb,
        INVERSA=inversa,
        CON_SIGNOS=signos is not None,
        num_warps=4,
    )
    return y


def _rotar_hadamard_fake(
    x: torch.Tensor,
    signos: torch.Tensor | None,
    bloque: int,
    inversa: bool,
    salida: int,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=_SALIDAS[salida] or x.dtype, device=x.device)


def _registrar():
    if hasattr(torch.ops.vllm, "albedo_hadamard"):
        return torch.ops.vllm.albedo_hadamard
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="albedo_hadamard",
        op_func=rotar_hadamard,
        fake_impl=_rotar_hadamard_fake,
    )
    return torch.ops.vllm.albedo_hadamard


try:
    op_hadamard = _registrar()
except ImportError:  # sin vLLM (pruebas sueltas): llamada directa
    op_hadamard = rotar_hadamard


def rotar(
    x: torch.Tensor,
    signos: torch.Tensor | None,
    bloque: int,
    *,
    inversa: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Cualquier forma [..., ancho]; ``dtype`` de salida: el de x (None), fp16, bf16 o fp32."""
    if x.dtype not in _DTYPES:
        raise TypeError(f"dtype {x.dtype} no soportado")
    salida = 0 if dtype is None or dtype == x.dtype else _SALIDAS.index(dtype)
    lead = x.shape[:-1]
    y = op_hadamard(x.reshape(-1, x.shape[-1]), signos, bloque, inversa, salida)
    return y.view(*lead, x.shape[-1])
