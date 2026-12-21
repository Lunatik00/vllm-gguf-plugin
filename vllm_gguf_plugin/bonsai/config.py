# SPDX-License-Identifier: Apache-2.0
"""Qué capas de vLLM llevan rotación de Hadamard y con qué ancho de signos."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import gguf
import torch
from vllm.logger import init_logger

from .hadamard import RotacionHadamard
from .metadatos import MetadatosHadamard
from .nucleo import NucleoQ2_0, crear_nucleo, variante_elegida

logger = init_logger(__name__)


@dataclass
class ConfigBonsai:
    meta: MetadatosHadamard
    #: módulo de vLLM (sin ".weight") -> ancho de entrada, para pesos plegados
    rotados: dict[str, int]
    #: módulo de vLLM -> ancho, para tablas latentes (embedding)
    inversos: dict[str, int]
    variante: str
    reclamados: set[str] = field(default_factory=set)
    _nucleo: NucleoQ2_0 | None = None
    _rotaciones: dict = field(default_factory=dict)

    @classmethod
    def desde_gguf(
        cls,
        ruta_gguf: str,
        meta: MetadatosHadamard,
        name_map: Mapping[str, str],
    ) -> ConfigBonsai:
        anchos = {t.name: int(t.shape[0]) for t in gguf.GGUFReader(ruta_gguf).tensors}

        def modulos(nombres) -> dict[str, int]:
            out = {}
            for g in sorted(nombres):
                if g not in name_map:
                    raise RuntimeError(
                        f"prism.hadamard: el peso {g} no tiene nombre en vLLM; "
                        "no se puede rotar su entrada"
                    )
                ancho = anchos[g]
                if ancho % meta.bloque:
                    raise ValueError(f"{g}: ancho {ancho} no es múltiplo de {meta.bloque}")
                meta.signos_de(ancho)  # falla si no hay signos para ese ancho
                out[name_map[g].removesuffix(".weight")] = ancho
            return out

        return cls(
            meta=meta,
            rotados=modulos(meta.pesos),
            inversos=modulos(meta.inversos),
            variante=variante_elegida(),
        )

    def aplicar_mapper(self, mapper) -> None:
        """Renombra de nombres HF a nombres de vLLM (``apply_vllm_mapper``)."""
        for tabla in ("rotados", "inversos"):
            viejo = getattr(self, tabla)
            nuevos = mapper.apply_list(list(viejo))
            if len(nuevos) != len(viejo):
                raise RuntimeError(f"el mapper de vLLM descartó módulos rotados de {tabla}")
            setattr(self, tabla, dict(zip(nuevos, viejo.values(), strict=True)))

    def _buscar(self, tabla: dict[str, int], prefijo: str, fusionados) -> int | None:
        proj = prefijo.split(".")[-1]
        partes = (
            [prefijo.replace(proj, p) for p in fusionados[proj]]
            if proj in fusionados
            else [prefijo]
        )
        hallados = [p in tabla for p in partes]
        if not any(hallados):
            return None
        if not all(hallados):
            raise ValueError(
                f"{prefijo}: solo algunos fragmentos fusionados están plegados "
                f"({dict(zip(partes, hallados))}); no se puede rotar una entrada compartida"
            )
        anchos = {tabla[p] for p in partes}
        if len(anchos) != 1:
            raise ValueError(f"{prefijo}: fragmentos con anchos distintos {anchos}")
        self.reclamados.update(partes)
        return anchos.pop()

    def ancho_rotado(self, prefijo: str, fusionados: Mapping[str, list[str]]) -> int | None:
        return self._buscar(self.rotados, prefijo, fusionados)

    def ancho_inverso(self, prefijo: str, fusionados: Mapping[str, list[str]]) -> int | None:
        return self._buscar(self.inversos, prefijo, fusionados)

    def verificar(self) -> None:
        """Todo peso plegado del GGUF debe estar en una capa que rota: si no, basura."""
        faltan = (set(self.rotados) | set(self.inversos)) - self.reclamados
        if faltan:
            raise RuntimeError(
                f"prism.hadamard: {len(faltan)} pesos plegados sin capa que aplique la "
                f"rotación, p. ej. {sorted(faltan)[:5]}"
            )
        logger.info(
            "Bonsai: %d pesos con rotación de entrada y %d tablas con inversa "
            "(bloque %d, gdn_v_agrupado=%s); variante Q2_0 '%s'",
            len(self.rotados),
            len(self.inversos),
            self.meta.bloque,
            self.meta.gdn_v_agrupado,
            self.variante,
        )

    @property
    def nucleo(self) -> NucleoQ2_0:
        if self._nucleo is None:
            self._nucleo = crear_nucleo(self.variante)
        return self._nucleo

    def rotacion(self, ancho: int, device, previo=None) -> RotacionHadamard:
        """Una rotación compartida por ancho y device (H y signos se guardan una vez)."""
        clave = (ancho, str(device), previo)
        if clave not in self._rotaciones:
            signos = self.meta.signos_de(ancho)
            self._rotaciones[clave] = RotacionHadamard(
                self.meta.bloque,
                None if signos is None else torch.from_numpy(signos.astype("float32")),
                previo=previo,
                impl="triton" if torch.device(device).type == "cuda" else "matmul",
            ).to(device)
        return self._rotaciones[clave]
