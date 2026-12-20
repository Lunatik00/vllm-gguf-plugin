# SPDX-License-Identifier: Apache-2.0
"""Variante A de albedo: multiplicación directa sobre pesos Q2_0 con kernels Triton.

Almacenamiento (``preparar``): los mismos 2,25 bits por peso de Q2_0, separados en
dos tensores con ``n`` contiguo para que las cargas sean coalescentes:

- ``albedo_qw`` int32 [k/16, n]: la palabra (j, i) tiene los 16 códigos de las
  columnas 16j..16j+15 de la fila i, el código de la columna c en los bits
  2·(c mod 16). Son los 16 bytes de códigos de cada bloque Q2_0 leídos como cuatro
  int32 little-endian (el orden de bits de ggml, bits 0-1 primero, se conserva).
- ``albedo_d`` fp16 [k/64, n]: la escala de cada bloque.

Multiplicación: y[m, i] = Σ_b d[b, i] · Σ_{c∈b} (q[c, i] − 1) · x[m, c]. Los códigos
menos uno ({-1, 0, 1, 2}) son exactos en bf16/fp16, así que el producto interno de
cada bloque de 64 se hace con tensores de núcleo (o FMA) acumulando en fp32 y la
escala se aplica después en fp32: no se redondea ``(q−1)·d`` a bf16.

Dos kernels:
- GEMV (m ≤ ``M_GEMV``): sin tl.dot; cada programa lee un tile de códigos una vez y
  lo usa para las m filas de x. Limitado por ancho de banda: lee ~2,25 bits por peso.
- GEMM (m mayor): tiles con tl.dot, descuantizando los códigos a bf16 en registros.

La configuración de tiles es una tabla fija por m (sin autotune: así no hay
benchmarks al capturar grafos CUDA). El kernel se registra como op de torch con
implementación fake (``torch.ops.vllm.albedo_q2_0_mm``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import q2_0
from .nucleo import PesosQ2_0

#: m hasta el que se usa el kernel GEMV (sin tensores de núcleo)
M_GEMV = 4
#: filas de crudo por trozo al reempaquetar (limita la memoria temporal)
FILAS_POR_TROZO = 8192


# ---------------------------------------------------------------------------- kernels


@triton.jit
def _codigos(qw_ptr, kw0, offs_n, mask_n, N, BK: tl.constexpr):
    """Códigos menos uno [BK, BN] (int32) de las columnas kw0*16 .. kw0*16+BK."""
    offs_w = kw0 + tl.arange(0, BK // 16)
    w = tl.load(
        qw_ptr + offs_w[:, None] * N + offs_n[None, :], mask=mask_n[None, :], other=0
    )
    desp = tl.arange(0, 16) * 2
    c = (w[:, None, :] >> desp[None, :, None]) & 3
    return tl.reshape(c, (BK, w.shape[1]), can_reorder=False) - 1


@triton.jit
def _q2_0_gemv(
    x_ptr,
    qw_ptr,
    d_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BK)
    offs_b = tl.arange(0, BK // 64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    filas = tl.arange(0, BM)
    for k0 in range(0, K, BK):
        c = _codigos(qw_ptr, k0 // 16, offs_n, mask_n, N, BK).to(tl.float32)
        c = tl.reshape(c, (BK // 64, 64, BN))
        d = tl.load(
            d_ptr + (k0 // 64 + offs_b)[:, None] * N + offs_n[None, :],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        for i in tl.static_range(BM):
            if i < M:
                xi = tl.load(x_ptr + i * stride_xm + k0 + offs_k).to(tl.float32)
                xi = tl.reshape(xi, (BK // 64, 64))
                p = tl.sum(c * xi[:, :, None], axis=1)  # [BK/64, BN]
                s = tl.sum(p * d, axis=0)  # [BN]
                acc += tl.where(filas[:, None] == i, s[None, :], 0.0)
    offs_m = tl.arange(0, BM)
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & mask_n[None, :],
    )


@triton.jit
def _q2_0_gemm(
    x_ptr,
    qw_ptr,
    d_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GRUPO_M: tl.constexpr,
):
    # Orden de programas agrupado por filas de m (reuso de los tiles de W en L2).
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    por_grupo = GRUPO_M * num_n
    grupo = pid // por_grupo
    m0 = grupo * GRUPO_M
    tam = min(num_m - m0, GRUPO_M)
    pid_m = m0 + (pid % por_grupo) % tam
    pid_n = (pid % por_grupo) // tam

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, 64)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, 64):
        x = tl.load(x_ptrs + k0, mask=mask_m[:, None], other=0.0)
        c = _codigos(qw_ptr, k0 // 16, offs_n, mask_n, N, 64).to(x.dtype)
        d = tl.load(d_ptr + (k0 // 64) * N + offs_n, mask=mask_n, other=0.0)
        acc += tl.dot(x, c) * d.to(tl.float32)[None, :]
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


# ----------------------------------------------------------------------- lanzadores


def _config_gemm(m: int) -> tuple[int, int, int, int]:
    """(BM, BN, num_warps, num_stages) según m.

    Elegidas barriendo tiles en la 3090 (salidas/a/exp_gemm.log; GPU compartida, así que
    solo orientativas): gate_up 5120→34816 y down 17408→5120 con m = 16, 128, 2048.
    """
    if m <= 16:
        return 16, 64, 4, 4
    if m <= 32:
        return 32, 64, 4, 4
    if m <= 128:
        return 64, 64, 8, 3
    return 64, 128, 4, 3


def _config_gemv(m: int, k: int) -> tuple[int, int, int, int]:
    """(BM, BN, BK, num_warps) según m (salidas/a/exp_gemv.log)."""
    bm = triton.next_power_of_2(m)
    if m == 1:
        return bm, 32, 512, 4
    return bm, 16 if k > 8192 else 32, 512 if k > 8192 else 256, 2


def q2_0_mm(x: torch.Tensor, qw: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x [m, k] (bf16/fp16, contigua) @ W.T con W en el formato de ``preparar``."""
    m, k = x.shape
    n = qw.shape[1]
    assert qw.shape[0] * 16 == k and d.shape[0] * 64 == k, (x.shape, qw.shape, d.shape)
    assert x.stride(1) == 1
    y = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m == 0:
        return y
    if m <= M_GEMV:
        bm, bn, bk, nw = _config_gemv(m, k)
        while k % bk:
            bk //= 2
        grid = (triton.cdiv(n, bn),)
        _q2_0_gemv[grid](
            x, qw, d, y, m, n, k, x.stride(0), y.stride(0),
            BM=bm, BN=bn, BK=bk, num_warps=nw,
        )  # fmt: skip
        return y
    bm, bn, nw, ns = _config_gemm(m)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _q2_0_gemm[grid](
        x, qw, d, y, m, n, k, x.stride(0), y.stride(0),
        BM=bm, BN=bn, GRUPO_M=8, num_warps=nw, num_stages=ns,
    )  # fmt: skip
    return y


def _q2_0_mm_fake(x: torch.Tensor, qw: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape[0], qw.shape[1], dtype=x.dtype, device=x.device)


def _registrar() -> None:
    if hasattr(torch.ops.vllm, "albedo_q2_0_mm"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="albedo_q2_0_mm",
        op_func=q2_0_mm,
        fake_impl=_q2_0_mm_fake,
    )


try:
    _registrar()
    _op = torch.ops.vllm.albedo_q2_0_mm
except ImportError:  # sin vLLM (pruebas sueltas): llamada directa
    _op = q2_0_mm


# ---------------------------------------------------------------------- reempaquetado


def reempaquetar(crudo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [n, nb*18] (Q2_0 de ggml) -> (qw int32 [k/16, n], d fp16 [k/64, n])."""
    n, nbytes = crudo.shape
    k = q2_0.columnas(nbytes)
    nb = k // q2_0.BLOQUE
    qw = torch.empty(k // 16, n, dtype=torch.int32, device=crudo.device)
    d = torch.empty(nb, n, dtype=torch.float16, device=crudo.device)
    for f0 in range(0, n, FILAS_POR_TROZO):
        trozo = crudo[f0 : f0 + FILAS_POR_TROZO].reshape(-1, nb, q2_0.BYTES)
        f = trozo.shape[0]
        d[:, f0 : f0 + f] = trozo[..., :2].contiguous().view(torch.float16).reshape(f, nb).T
        palabras = trozo[..., 2:].contiguous().view(torch.int32).reshape(f, k // 16)
        qw[:, f0 : f0 + f] = palabras.T
    return qw, d


class Nucleo:
    nombre = "a"

    def preparar(self, capa: torch.nn.Module, pesos: PesosQ2_0) -> None:
        qw, d = reempaquetar(pesos.crudo)
        capa.register_buffer("albedo_qw", qw, persistent=False)
        capa.register_buffer("albedo_d", d, persistent=False)
        pesos.liberar(capa)

    def multiplicar(self, capa: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return _op(x, capa.albedo_qw, capa.albedo_d)
