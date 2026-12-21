# SPDX-License-Identifier: Apache-2.0
"""Métodos lineal y de embedding de vLLM para Bonsai (Q2_0 + rotación de Hadamard).

Reusan la carga de pesos del plugin GGUF (bytes crudos, capas fusionadas, padding) y
cambian solo dos cosas:
- antes de multiplicar por un peso plegado, ``x' = H(s ⊙ x)`` (``hadamard.py``);
- la multiplicación por pesos Q2_0 la hace el núcleo de la variante (``nucleo.py``).
El embedding latente (``token_embd``) se descuantiza por filas y se des-rota.
"""

from __future__ import annotations

import torch
from gguf import GGMLQuantizationType as WeightType

from ..quantization.linear import GGUFLinearMethod
from ..quantization.utils import DEQUANT_TYPES, UNQUANTIZED_TYPES
from ..quantization.vocal_embeds import GGUFEmbeddingMethod
from . import q2_0
from .config import ConfigBonsai
from .nucleo import PesosQ2_0


class _MetodoBonsai:
    """Mezcla común; va antes de GGUFLinearMethod/GGUFEmbeddingMethod en la MRO."""

    def _iniciar_bonsai(
        self,
        bonsai: ConfigBonsai,
        prefijo: str,
        ancho_rotado: int | None,
        es_lineal: bool,
    ) -> None:
        self.bonsai = bonsai
        self.prefijo = prefijo
        self.ancho_rotado = ancho_rotado
        self.es_lineal = es_lineal
        self.es_q2_0 = False
        self.rotacion = None
        #: dtype de salida si no es el de la entrada (lm_head: logits en fp32)
        self.dtype_salida = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._materialize_gguf_parameters(layer)
        wt = layer.weight_type.weight_type
        tipos = set(layer.weight_type.shard_weight_type.values()) or {wt}
        if q2_0.Q2_0 in tipos and tipos != {q2_0.Q2_0}:
            raise ValueError(f"{self.prefijo}: mezcla Q2_0 con {tipos} en una capa fusionada")
        self.es_q2_0 = tipos == {q2_0.Q2_0}
        if not self.es_q2_0 and not tipos <= (UNQUANTIZED_TYPES | DEQUANT_TYPES):
            raise ValueError(f"{self.prefijo}: tipos GGUF no soportados {tipos}")
        self._create_padded_weight_param(layer)
        device = layer.weight.device

        if self.es_q2_0 and self.es_lineal:
            crudo = layer.weight.data
            pesos = PesosQ2_0(
                crudo=crudo,
                n=crudo.shape[0],
                k=q2_0.columnas(crudo.shape[1]),
                prefijo=self.prefijo,
            )
            esperado = layer.weight.tensor_shape
            if (pesos.n, pesos.k) != tuple(esperado):
                raise ValueError(f"{self.prefijo}: Q2_0 {pesos.n}x{pesos.k} != {esperado}")
            self.bonsai.nucleo.preparar(layer, pesos)

        if self.ancho_rotado is not None:
            previo = None
            if self.layout is not None and not self.bonsai.meta.gdn_v_agrupado:
                # Plegado en el orden mosaico de ggml: reordenar antes de rotar.
                previo = self.layout.input_to_gguf
            self.rotacion = self.bonsai.rotacion(self.ancho_rotado, device, previo)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = self.dtype_salida or x.dtype
        if self.rotacion is None:
            if not self.es_q2_0:
                return GGUFLinearMethod.apply(self, layer, x, bias)
            if self.layout is not None:
                x = self.layout.input_to_gguf(x)
        else:
            # Con gdn_v_agrupado, ssm_out se plegó en el orden agrupado de cabezas,
            # que es el de las activaciones de vLLM: NO se aplica input_to_gguf.
            # El núcleo puede pedir otra entrada (B: fp16); el cast va fusionado en la rotación.
            x = self.rotacion.entrada(
                x, getattr(self.bonsai.nucleo, "dtype_entrada", None) if self.es_q2_0 else None
            )
            if not self.es_q2_0:
                if self.layout is not None:
                    raise NotImplementedError(f"{self.prefijo}: rotación + layout + no Q2_0")
                return GGUFLinearMethod.apply(self, layer, x, bias)
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).contiguous()
        if x.shape[0] == 0:
            out = x.new_empty(0, layer.weight.tensor_shape[0])
        else:
            out = self.bonsai.nucleo.multiplicar(layer, x)
        if out.dtype != dtype:
            out = out.to(dtype)
        if bias is not None:
            out = out + bias
        return out.view(*lead, -1)


class BonsaiLinearMethod(_MetodoBonsai, GGUFLinearMethod):
    def __init__(self, quant_config, bonsai: ConfigBonsai, prefijo: str, layout=None):
        super().__init__(quant_config, layout=layout)
        self._iniciar_bonsai(
            bonsai,
            prefijo,
            bonsai.ancho_rotado(prefijo, quant_config.packed_modules_mapping),
            es_lineal=True,
        )


class BonsaiEmbeddingMethod(_MetodoBonsai, GGUFEmbeddingMethod):
    """``lm_head`` (lineal, con rotación de entrada) o ``embed_tokens`` (con inversa)."""

    def __init__(self, quant_config, bonsai: ConfigBonsai, prefijo: str, es_lm_head: bool):
        super().__init__(quant_config)
        fusionados = quant_config.packed_modules_mapping
        self._iniciar_bonsai(
            bonsai,
            prefijo,
            bonsai.ancho_rotado(prefijo, fusionados) if es_lm_head else None,
            es_lineal=es_lm_head,
        )
        self.ancho_inverso = None if es_lm_head else bonsai.ancho_inverso(prefijo, fusionados)
        self.rotacion_inversa = None
        if es_lm_head:
            # El núcleo acumula en fp32 (B devuelve fp16): pasar los logits a bf16 los
            # redondea a 1/8-1/4 en |logit| 16-64, con empates en el argmax codicioso.
            self.dtype_salida = torch.float32

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if self.ancho_inverso is not None:
            self.rotacion_inversa = self.bonsai.rotacion(self.ancho_inverso, layer.weight.device)

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if not self.es_q2_0:
            if self.rotacion_inversa is not None:
                raise NotImplementedError(f"{self.prefijo}: tabla latente no Q2_0")
            return super().embedding(layer, x)
        filas = torch.index_select(layer.weight, 0, x.flatten())
        z = q2_0.descuantizar(filas, torch.float16)  # exacto
        if self.rotacion_inversa is not None:
            h = self.rotacion_inversa.inversa(z, dtype=self.params_dtype)
        else:
            h = z.to(self.params_dtype)
        return h.view(*x.shape, -1)


__all__ = ["BonsaiEmbeddingMethod", "BonsaiLinearMethod", "WeightType"]
