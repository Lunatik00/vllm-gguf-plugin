# SPDX-License-Identifier: Apache-2.0
"""Lectura de los metadatos ``prism.hadamard.*`` de un GGUF de Bonsai."""

from __future__ import annotations

from dataclasses import dataclass

import gguf
import numpy as np


@dataclass(frozen=True)
class MetadatosHadamard:
    version: int
    bloque: int
    #: ancho de entrada -> vector de signos ±1 (vacío en modo identidad)
    signos: dict[int, np.ndarray]
    #: nombres GGUF de los pesos plegados (la entrada se rota antes de multiplicar)
    pesos: frozenset[str]
    #: nombres GGUF de las tablas latentes (la salida del lookup se des-rota)
    inversos: frozenset[str]
    #: ``ssm_out`` se plegó en orden agrupado de cabezas de valor (el de HF/vLLM)
    gdn_v_agrupado: bool

    def signos_de(self, ancho: int) -> np.ndarray | None:
        if not self.signos:
            return None
        if ancho not in self.signos:
            raise ValueError(f"prism.hadamard no tiene signos para el ancho {ancho}")
        return self.signos[ancho]


def leer_metadatos(ruta_gguf: str) -> MetadatosHadamard | None:
    """Devuelve los metadatos o None si el GGUF no tiene ``prism.hadamard``.

    Valida lo mismo que ``load_hparams_hadamard`` de llama.cpp en lo que aplica.
    """
    lector = gguf.GGUFReader(ruta_gguf)

    def campo(nombre, defecto=None):
        f = lector.fields.get(f"prism.hadamard.{nombre}")
        return defecto if f is None else f.contents()

    version = campo("version")
    if version is None:
        return None
    if version != 1:
        # La versión 2 (tied_output) liga lm_head al embedding latente: no soportada aún.
        raise NotImplementedError(f"prism.hadamard.version {version} no soportada")
    bloque = int(campo("block_size"))
    if bloque <= 0 or bloque & (bloque - 1):
        raise ValueError(f"prism.hadamard.block_size inválido: {bloque}")
    if (t := campo("transform")) != "normalized-sylvester-walsh-hadamard":
        raise ValueError(f"prism.hadamard.transform no soportada: {t}")
    if (e := campo("axis")) != "input-last-dimension":
        raise ValueError(f"prism.hadamard.axis no soportado: {e}")
    modo = campo("sign_mode")
    signos: dict[int, np.ndarray] = {}
    if modo == "explicit":
        anchos = [int(a) for a in campo("sign_widths")]
        valores = np.asarray(campo("sign_values"), dtype=np.int8)
        if not anchos:
            raise ValueError("sign_mode explicit sin sign_widths")
        off = 0
        for a in anchos:
            if a <= 0 or a % bloque or a in signos:
                raise ValueError(f"ancho de signos inválido o repetido: {a}")
            v = valores[off : off + a]
            if not np.all(np.abs(v) == 1):
                raise ValueError("los signos deben ser ±1")
            signos[a] = v
            off += a
        if off != len(valores):
            raise ValueError("prism.hadamard.sign_values no cuadra con sign_widths")
    elif modo != "identity":
        raise ValueError(f"prism.hadamard.sign_mode no soportado: {modo}")
    inversos = frozenset(campo("inverse_weight_names", []))
    if inversos - {"token_embd.weight"}:
        raise ValueError(f"tablas inversas no soportadas: {sorted(inversos)}")
    pesos = frozenset(campo("weight_names", []))
    if not pesos:
        raise ValueError("prism.hadamard.weight_names vacío")
    return MetadatosHadamard(
        version=version,
        bloque=bloque,
        signos=signos,
        pesos=pesos,
        inversos=inversos,
        gdn_v_agrupado=bool(campo("gdn_v_grouped", False)),
    )
