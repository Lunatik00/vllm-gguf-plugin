# SPDX-License-Identifier: Apache-2.0
"""Núcleo de referencia: descuantiza por trozos de filas al vuelo y multiplica en fp32.

Los pesos (d fp16 · {-1,0,1,2}, 11 bits de mantisa) se parten en dos sumandos exactos
en bf16 para que los productos sean exactos aunque la GEMM fp32 use TF32.

Lento a propósito (lee y descuantiza todos los pesos en cada llamada). Sirve para
probar el resto del camino (carga, rotación, KL) extremo a extremo; NO es una variante.
"""

from __future__ import annotations

import torch

from . import q2_0
from .nucleo import PesosQ2_0

FILAS_POR_TROZO = 4096


class Nucleo:
    nombre = "ref"

    def preparar(self, capa: torch.nn.Module, pesos: PesosQ2_0) -> None:
        capa.bonsai_n = pesos.n

    def multiplicar(self, capa: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        crudo = capa.weight
        xf = x.float()
        trozos = []
        for f0 in range(0, capa.bonsai_n, FILAS_POR_TROZO):
            w = q2_0.descuantizar(crudo[f0 : f0 + FILAS_POR_TROZO], torch.float32)
            alto = w.to(torch.bfloat16).float()
            trozos.append(xf @ alto.T + xf @ (w - alto).T)
        return torch.cat(trozos, dim=-1).to(x.dtype)
