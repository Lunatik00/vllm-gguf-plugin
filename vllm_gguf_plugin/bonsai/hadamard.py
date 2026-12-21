# SPDX-License-Identifier: Apache-2.0
"""Rotación de Hadamard en línea de Bonsai (PrismML, ``prism.hadamard.*``).

Un peso plegado es ``W_f = W · D · H`` con ``D`` los signos ±1 y ``H`` la
Walsh-Hadamard de Sylvester normalizada por bloques. Como ``H·H = I`` y ``D·D = I``,
``W · x = W_f · (H · (D · x))``: antes de multiplicar por un peso plegado hay que
aplicar a la entrada los signos y luego la FWHT por bloques. La tabla de embeddings
guarda filas latentes ``z`` y la fila original es ``h = D · (H · z)``.

Todo es torch puro y funciona con cualquier forma ``[..., ancho]`` (lotes de tokens),
en fp16/bf16/fp32; el cálculo interno va en fp32 y el resultado vuelve al dtype de
entrada, como llama.cpp (que multiplica en f32 por la matriz de rotación).

Tres implementaciones de la FWHT, intercambiables:
- ``"triton"`` (la que usa el modelo en CUDA, ``hadamard_triton.py``): un solo kernel
  que fusiona signos + FWHT + cast (y salida fp16 directa para la variante B).
- ``"matmul"`` (por defecto): ``x.view(-1, b) @ H_b`` en fp32, exacta también con TF32
  porque la entrada se parte en sumandos bf16 (ver ``_partes_bf16``).
  Una sola GEMM por rotación; con b = 1024 son 2·1024 FLOP por elemento, ~5 % del
  costo de una pasada de Bonsai 27B, y se integra bien con torch.compile y grafos CUDA.
- ``"mariposa"``: log2(b) pasadas de sumas y restas, O(b·log b) pero ~3·log2(b)
  lanzamientos de kernel; sirve como segunda referencia.
``"matmul"`` y ``"mariposa"`` quedan como referencia en las pruebas y para CPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

FWHT_IMPLS = ("matmul", "mariposa", "triton")


def matriz_hadamard(n: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Hadamard de Sylvester normalizada n x n: H[r, c] = (-1)^popcount(r & c) / sqrt(n)."""
    if n <= 0 or n & (n - 1):
        raise ValueError(f"el tamaño de bloque debe ser potencia de 2, no {n}")
    idx = torch.arange(n, device=device)
    y = idx[:, None] & idx[None, :]
    paridad = torch.zeros_like(y)
    for bit in range(n.bit_length()):
        paridad ^= (y >> bit) & 1
    h = 1.0 - 2.0 * paridad.to(torch.float64)
    return (h / math.sqrt(n)).to(dtype)


def _fwht_mariposa(x: torch.Tensor, bloque: int) -> torch.Tensor:
    lead = x.shape[:-1]
    y = x.reshape(-1, bloque)
    h = 1
    while h < bloque:
        y = y.view(-1, bloque // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    y = y.reshape(*lead, -1)
    return y * (1.0 / math.sqrt(bloque))


def _partes_bf16(x: torch.Tensor) -> list[torch.Tensor]:
    """Parte ``x`` en sumandos exactos en bf16 (1 para bf16, 2 para fp16, 3 para fp32).

    Con sumandos de 8 bits de mantisa y H = ±1/sqrt(b) (exacta), los productos de la
    GEMM son exactos aunque la GEMM fp32 use TF32 (10 bits), y la suma va en fp32.
    Así no hay que tocar ``torch.backends.cuda.matmul.allow_tf32`` (que torch.compile
    no deja cambiar dentro del grafo).
    """
    if x.dtype == torch.bfloat16:
        return [x.float()]
    n = 2 if x.dtype == torch.float16 else 3
    resto = x.float()
    partes = []
    for i in range(n):
        p = resto if i == n - 1 else resto.to(torch.bfloat16).float()
        partes.append(p)
        resto = resto - p
    return partes


def _fwht_matmul(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    bloque = h.shape[0]
    y = None
    for p in _partes_bf16(x):
        # H es simétrica: x·H = (H·x^T)^T
        q = p.reshape(-1, bloque) @ h
        y = q if y is None else y + q
    return y.reshape(x.shape)


def fwht_bloques(
    x: torch.Tensor,
    bloque: int,
    *,
    impl: str = "matmul",
    h: torch.Tensor | None = None,
) -> torch.Tensor:
    """FWHT normalizada por bloques contiguos de ``bloque`` en la última dimensión.

    Acumula en fp32 y devuelve fp32. ``h`` es la matriz de ``matriz_hadamard`` ya
    preparada (si no se pasa, se construye: lento, solo para pruebas).
    """
    if x.shape[-1] % bloque:
        raise ValueError(f"ancho {x.shape[-1]} no es múltiplo del bloque {bloque}")
    if impl == "mariposa":
        return _fwht_mariposa(x.float(), bloque)
    if impl != "matmul":
        raise ValueError(f"impl debe ser una de {FWHT_IMPLS}, no {impl!r}")
    if h is None:
        h = matriz_hadamard(bloque, device=x.device)
    return _fwht_matmul(x, h)


def perm_gdn_mosaico_a_agrupado(x: torch.Tensor, hd: int, nk: int, rep: int) -> torch.Tensor:
    """Cabezas de valor GDN: orden de ggml [rep, nk, hd] -> agrupado [nk, rep, hd].

    Es la permutación de ``build_hadamard_input`` en llama.cpp para ``ssm_out`` con
    ``gdn_v_grouped``. En vLLM las activaciones ya vienen en orden agrupado (el de
    HF), así que el método lineal NO la usa; existe para las pruebas y por si llega
    un modelo plegado en orden mosaico.
    """
    lead = x.shape[:-1]
    return x.reshape(*lead, rep, nk, hd).transpose(-3, -2).reshape(x.shape)


class RotacionHadamard:
    """Transformación de entrada de un ancho dado: ``x' = H_b(s ⊙ previo(x))``.

    ``signos``: vector ±1 del ancho (o None en modo identidad).
    ``previo``: permutación opcional de la entrada antes de los signos.
    Llamar a ``to(device)`` antes de usarla dentro del modelo (crea H en ese device).
    """

    def __init__(
        self,
        bloque: int,
        signos: torch.Tensor | None,
        *,
        previo: Callable[[torch.Tensor], torch.Tensor] | None = None,
        impl: str = "matmul",
    ) -> None:
        if impl not in FWHT_IMPLS:
            raise ValueError(f"impl debe ser una de {FWHT_IMPLS}, no {impl!r}")
        self.bloque = bloque
        self.signos = None if signos is None else torch.as_tensor(signos).float()
        if self.signos is not None and self.signos.numel() % bloque:
            raise ValueError(f"ancho {self.signos.numel()} no es múltiplo de {bloque}")
        self.previo = previo
        self.impl = impl
        self.h: torch.Tensor | None = None

    @property
    def ancho(self) -> int | None:
        return None if self.signos is None else self.signos.numel()

    def to(self, device) -> RotacionHadamard:
        if self.signos is not None:
            self.signos = self.signos.to(device)
        if self.impl == "matmul" or (self.impl == "triton" and torch.device(device).type != "cuda"):
            self.h = matriz_hadamard(self.bloque, device=device)
        return self

    def _triton(self, x: torch.Tensor, inversa: bool, dtype) -> torch.Tensor:
        from .hadamard_triton import rotar

        return rotar(x, self.signos, self.bloque, inversa=inversa, dtype=dtype)

    def _fwht(self, x: torch.Tensor) -> torch.Tensor:
        impl = "matmul" if self.impl == "triton" else self.impl  # triton en CPU
        return fwht_bloques(x, self.bloque, impl=impl, h=self.h)

    def entrada(self, x: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Transforma la entrada de un lineal plegado. Misma forma que ``x``; dtype el de
        ``x`` o el pedido (fp16 para la variante B: la conversión va fusionada)."""
        if self.previo is not None:
            x = self.previo(x)
        if self.impl == "triton" and x.is_cuda:
            return self._triton(x, False, None if dtype == x.dtype else dtype)
        dtype = dtype or x.dtype
        if self.signos is not None:
            x = x * self.signos.to(x.dtype)  # cambio de signo: exacto en cualquier dtype
        return self._fwht(x).to(dtype)

    def inversa(self, z: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Devuelve filas latentes a la base original: ``h = s ⊙ H_b(z)``."""
        dtype = dtype or z.dtype
        if self.impl == "triton" and z.is_cuda:
            return self._triton(z, True, dtype)
        y = self._fwht(z)
        if self.signos is not None:
            y = y * self.signos
        return y.to(dtype)
