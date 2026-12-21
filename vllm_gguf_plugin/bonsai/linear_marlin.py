# SPDX-License-Identifier: Apache-2.0
"""Variante B: Q2_0 reempaquetado a int4 simétrico (uint4b8, grupo 64) para Marlin.

Q2_0: valor = (q2 - 1) · d, con q2 en 0..3 y d fp16 por bloque de 64.
uint4b8 de Marlin: valor = (q4 - 8) · s, con q4 en 0..15 y s por grupo.
Con q4 = q2 + 7 y s = d (grupo 64 = bloque Q2_0) la conversión es exacta para los
cuatro códigos: (q2 + 7 - 8) · d = (q2 - 1) · d.

Precisión: las escalas d son fp16 y el 88 % NO es exacto en bf16 (medido en las 419 840 000
escalas del modelo), y Marlin exige escalas del mismo tipo que la activación. Por eso la
GEMM corre en fp16: ``x`` bf16 -> fp16 (exacto salvo |x| > 65504 o subnormales
< 6,1e-5), pesos fp16 exactos ((q4-8)·s con q4-8 en {-1,0,1,2}), acumulación fp32 en
Marlin, salida fp16 -> dtype de ``x``. Es lo mismo que hace llama.cpp en CUDA cuando
descuantiza a fp16 para cuBLAS.

Marlin admite grupo 64 en sm_80+ (``MARLIN_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]``
en vLLM 0.35) y todas las formas de Bonsai cumplen n % 64 == 0 y k % 128 == 0, así que
no hace falta relleno.

Memoria: el reempaquetado va por trozos de filas de salida (columnas de Marlin) en la
GPU; el diseño de Marlin es separable por columnas en múltiplos de 64 (cada fila de
mosaicos k/16 guarda las columnas en orden), así que los trozos se escriben en su
sitio del tensor final. Pico extra por capa: unos cientos de MB.
"""

from __future__ import annotations

import torch

from .nucleo import PesosQ2_0

GRUPO = 64
#: q4 = q2 + DESPLAZAMIENTO (uint4b8: valor = (q4 - 8)·s)
DESPLAZAMIENTO = 7
#: filas de salida por trozo al reempaquetar (múltiplo de 64)
FILAS_POR_TROZO = 4096


def _vllm():
    # Importar marlin_utils registra torch.ops.vllm.marlin_gemm (con implementación fake).
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils
    from vllm.scalar_type import scalar_types

    return ops, marlin_utils, scalar_types


def comprobar_forma(n: int, k: int, prefijo: str = "") -> None:
    if k % GRUPO:
        raise ValueError(f"{prefijo}: k={k} no es múltiplo de {GRUPO}")
    if not ((n % 64 == 0 and k % 128 == 0) or (n % 128 == 0 and k % 64 == 0)):
        raise ValueError(f"{prefijo}: Marlin necesita n%64, k%128 (o n%128, k%64): {n}x{k}")


def empaquetar_gptq(codigos4: torch.Tensor) -> torch.Tensor:
    """uint8 [c, k] con valores 0..15 -> int32 [k/8, c] en el formato GPTQ (8 nibbles
    consecutivos en k por palabra, el de menor k en los bits bajos)."""
    c, k = codigos4.shape
    q = codigos4.t().reshape(k // 8, 4, 2, c)  # [k/8, byte, nibble, c]
    bytes_ = q[:, :, 0, :] | (q[:, :, 1, :] << 4)  # [k/8, 4, c]
    return bytes_.permute(0, 2, 1).contiguous().view(torch.int32).squeeze(-1)  # [k/8, c]


def reempaquetar(
    pesos: PesosQ2_0,
    desplazamiento: int = DESPLAZAMIENTO,
    filas_por_trozo: int = FILAS_POR_TROZO,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Q2_0 crudo -> (qweight Marlin int32 [k/16, 2n], escalas Marlin fp16 [k/64, n])."""
    ops, mu, _ = _vllm()
    n, k = pesos.n, pesos.k
    comprobar_forma(n, k, pesos.prefijo)
    crudo = pesos.crudo
    from . import q2_0

    qw = torch.empty((k // 16, n * 16 // 8), dtype=torch.int32, device=crudo.device)
    escalas = torch.empty((k // GRUPO, n), dtype=torch.float16, device=crudo.device)
    for f0 in range(0, n, filas_por_trozo):
        f1 = min(n, f0 + filas_por_trozo)
        d, q = q2_0.escalas_y_codigos(crudo[f0:f1])
        q += desplazamiento
        gptq = empaquetar_gptq(q)
        del q
        qw[:, 2 * f0 : 2 * f1] = ops.gptq_marlin_repack(gptq, size_k=k, size_n=f1 - f0, num_bits=4)
        del gptq
        escalas[:, f0:f1] = d.t()
    escalas = mu.marlin_permute_scales(escalas, size_k=k, size_n=n, group_size=GRUPO)
    return qw, escalas


def gemm(
    x: torch.Tensor,
    qw: torch.Tensor,
    escalas: torch.Tensor,
    vacio: torch.Tensor,
    n: int,
    k: int,
) -> torch.Tensor:
    """x [m, k] -> x @ W.T [m, n] con Marlin en fp16 (salida en el dtype de x)."""
    _, _, st = _vllm()
    a = x if x.dtype == torch.float16 else x.to(torch.float16)
    out = torch.ops.vllm.marlin_gemm(
        a,
        qw,
        None,
        escalas,
        None,
        vacio,
        None,
        st.uint4b8.id,
        size_m=a.shape[0],
        size_n=n,
        size_k=k,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    return out if out.dtype == x.dtype else out.to(x.dtype)


class Nucleo:
    nombre = "b"
    #: la rotación escribe x ya en fp16 (ahorra un cast por capa; ver nucleo.py)
    dtype_entrada = torch.float16

    def __init__(self, desplazamiento: int = DESPLAZAMIENTO):
        self.desplazamiento = desplazamiento

    def preparar(self, capa: torch.nn.Module, pesos: PesosQ2_0) -> None:
        qw, escalas = reempaquetar(pesos, self.desplazamiento)
        pesos.liberar(capa)
        capa.register_buffer("marlin_qweight", qw, persistent=False)
        capa.register_buffer("marlin_escalas", escalas, persistent=False)
        capa.register_buffer(
            "marlin_vacio", torch.empty(0, dtype=torch.int32, device=qw.device), persistent=False
        )
        capa.marlin_n = pesos.n
        capa.marlin_k = pesos.k

    def multiplicar(self, capa: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return gemm(
            x, capa.marlin_qweight, capa.marlin_escalas, capa.marlin_vacio, capa.marlin_n, capa.marlin_k
        )
