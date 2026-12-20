# SPDX-License-Identifier: Apache-2.0
"""Formato Q2_0 de ggml (tipo 42) en torch.

Bloques de 64 pesos, 18 bytes: escala ``d`` fp16 + 16 bytes con 64 códigos de 2 bits
(cuatro por byte, bits 0-1 primero). Valor = (código - 1) · d. Los valores son exactos
en fp16 (d · {-1, 0, 1, 2}), no en bf16.
"""

from __future__ import annotations

import torch

Q2_0 = 42
BLOQUE = 64
BYTES = 18


def columnas(nbytes: int) -> int:
    if nbytes % BYTES:
        raise ValueError(f"{nbytes} bytes por fila no es múltiplo de {BYTES}")
    return nbytes // BYTES * BLOQUE


def escalas_y_codigos(crudo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [n, nb*18] -> (d fp16 [n, nb], códigos uint8 [n, nb*64] en 0..3)."""
    n, nbytes = crudo.shape
    b = crudo.reshape(n, -1, BYTES)
    d = b[..., :2].contiguous().view(torch.float16).squeeze(-1)
    qs = b[..., 2:]
    # arange en el device: sin copia CPU->GPU (prohibida al capturar grafos CUDA)
    desp = torch.arange(0, 8, 2, dtype=torch.uint8, device=crudo.device)
    q = (qs.unsqueeze(-1) >> desp) & 3
    return d, q.reshape(n, columnas(nbytes))


def descuantizar(crudo: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """uint8 [n, nb*18] -> [n, nb*64] en ``dtype`` (exacto en fp16 y fp32)."""
    d, q = escalas_y_codigos(crudo)
    n, k = q.shape
    calc = torch.float32 if dtype == torch.float32 else torch.float16
    w = (q.view(n, -1, BLOQUE).to(calc) - 1) * d.to(calc).unsqueeze(-1)
    return w.reshape(n, k).to(dtype)
