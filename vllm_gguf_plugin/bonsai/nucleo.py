# SPDX-License-Identifier: Apache-2.0
"""Punto de extensión de las variantes de albedo: la multiplicación por pesos Q2_0.

El método lineal de Bonsai (``linear.py``) se encarga de todo lo demás: lee los bytes
Q2_0 crudos del GGUF a la GPU, concatena los fragmentos de las capas fusionadas
(qkv, gate_up, in_proj_qkvz) en el orden de salida de vLLM, aplica la rotación de
Hadamard a la entrada y suma el bias. Una variante solo implementa ``NucleoQ2_0``:

    class Nucleo:                     # en vllm_gguf_plugin/bonsai/<modulo>.py
        nombre = "a"
        def preparar(self, capa, pesos: PesosQ2_0) -> None: ...
        def multiplicar(self, capa, x: torch.Tensor) -> torch.Tensor: ...

- ``preparar`` se llama una vez por capa al terminar la carga. Puede guardar en la
  capa lo que quiera (``capa.register_buffer``/atributos) y reempaquetar; desde ahí el
  núcleo es dueño del almacenamiento: puede soltar ``pesos.crudo`` con
  ``pesos.liberar(capa)`` si ya no lo necesita.
- ``multiplicar`` recibe ``x`` [m, k] contigua, YA ROTADA, en el dtype de las
  activaciones (bf16/fp16), y devuelve ``x @ W.T`` [m, n] en ese dtype, con
  W = descuantizar(pesos.crudo). Atributo opcional ``dtype_entrada``: si el núcleo
  lo define (B: fp16), la rotación escribe ``x`` ya en ese dtype y el método lineal
  convierte la salida al dtype de las activaciones. m va de 1 (decode) a max_num_batched_tokens.
  Si usa kernels propios (Triton/CUDA), debe registrarlos como op de torch con
  implementación fake para que torch.compile y los grafos CUDA de vLLM funcionen.

La variante se elige con la variable de entorno ``ALBEDO_VARIANTE`` (obligatoria al
cargar un GGUF de Bonsai): ver ``VARIANTES``.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Protocol

import torch

from . import q2_0

#: nombre -> módulo que define la clase ``Nucleo``
VARIANTES: dict[str, str] = {
    "ref": "vllm_gguf_plugin.bonsai.nucleo_ref",  # lento, solo para pruebas
    "a": "vllm_gguf_plugin.bonsai.linear_q2_0",  # kernel Triton Q2_0 (variante A)
    "b": "vllm_gguf_plugin.bonsai.linear_marlin",  # int4 g64 + Marlin (variante B)
}
ENTORNO = "ALBEDO_VARIANTE"


@dataclass
class PesosQ2_0:
    """Pesos Q2_0 crudos de una capa lineal, ya en el device de la capa."""

    #: uint8 [n, k/64*18]: fila i = salida i en el orden de vLLM (fragmentos concatenados)
    crudo: torch.Tensor
    #: salidas y entradas lógicas
    n: int
    k: int
    #: nombre de la capa en vLLM (para mensajes)
    prefijo: str = ""

    def escalas_y_codigos(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(d fp16 [n, k/64], códigos uint8 [n, k] en 0..3, valor = (código-1)·d)."""
        return q2_0.escalas_y_codigos(self.crudo)

    def descuantizar(self, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """W densa [n, k]. Solo para pruebas o por trozos: Bonsai 27B denso no cabe."""
        return q2_0.descuantizar(self.crudo, dtype)

    def liberar(self, capa: torch.nn.Module) -> None:
        """Suelta los bytes crudos de la capa (``capa.weight``) para ahorrar VRAM."""
        capa.weight.data = torch.empty(0, dtype=torch.uint8, device=self.crudo.device)
        self.crudo = capa.weight.data


class NucleoQ2_0(Protocol):
    nombre: str

    def preparar(self, capa: torch.nn.Module, pesos: PesosQ2_0) -> None: ...

    def multiplicar(self, capa: torch.nn.Module, x: torch.Tensor) -> torch.Tensor: ...


def variante_elegida() -> str:
    nombre = os.environ.get(ENTORNO)
    if not nombre:
        raise RuntimeError(
            f"GGUF de Bonsai (Q2_0 + prism.hadamard): define {ENTORNO} con una de "
            f"{sorted(VARIANTES)} para elegir la multiplicación Q2_0"
        )
    if nombre not in VARIANTES:
        raise ValueError(f"{ENTORNO}={nombre!r}: debe ser una de {sorted(VARIANTES)}")
    return nombre


def crear_nucleo(nombre: str | None = None) -> NucleoQ2_0:
    nombre = nombre or variante_elegida()
    modulo = importlib.import_module(VARIANTES[nombre])
    return modulo.Nucleo()
