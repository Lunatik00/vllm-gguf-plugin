# SPDX-License-Identifier: Apache-2.0
"""Núcleos Q2_0 de las variantes de albedo contra la descuantización de referencia.

    pytest tests/test_bonsai_q2_0.py -k variante_a

Compara ``Nucleo().multiplicar`` con ``x @ pesos.descuantizar(torch.float32).T`` usando
los tensores reales del GGUF de Bonsai en las formas de vLLM (capas fusionadas ya
concatenadas). Necesita el GGUF (``$ALBEDO_GGUF``) y CUDA; si faltan, se salta.
"""

import os
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.bonsai import q2_0
from vllm_gguf_plugin.bonsai.nucleo import PesosQ2_0, crear_nucleo

GGUF = os.environ.get("ALBEDO_GGUF", "/modelos/Ternary-Bonsai-2.5-27B-Q2_0.gguf")
pytestmark = [
    pytest.mark.skipif(not Path(GGUF).is_file(), reason="sin GGUF de Bonsai"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA"),
]

#: forma lógica (k -> n) de vLLM -> tensores del GGUF concatenados por filas
FORMAS = {
    "qkvz_5120x10240": ["blk.0.attn_qkv.weight"],
    "gate_up_5120x34816": ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
    "down_17408x5120": ["blk.0.ffn_down.weight"],
    "out_6144x5120": ["blk.0.ssm_out.weight"],
    "lm_head_5120x248320": ["output.weight"],
}
MS = (1, 3, 7, 64, 512)  # 1 y 3: GEMV; 7 en adelante: GEMM
TOL = 1e-2
#: filas de referencia por trozo (W en fp32 de lm_head entera ocuparía 5 GB)
TROZO = 16384


@pytest.fixture(scope="module")
def tensores():
    return {t.name: t for t in gguf.GGUFReader(GGUF).tensors}


@pytest.fixture(scope="module")
def crudos(tensores):
    """forma -> uint8 [n, k/64*18] en la GPU (se lee del GGUF una vez por módulo)."""
    cache = {}

    def leer(forma):
        if forma not in cache:
            partes = [np.array(tensores[t].data).reshape(tensores[t].data.shape[0], -1)
                      for t in FORMAS[forma]]
            for t in FORMAS[forma]:
                assert tensores[t].tensor_type == q2_0.Q2_0, t
            cache.clear()  # una forma a la vez en la GPU
            cache[forma] = torch.from_numpy(np.concatenate(partes)).cuda()
        return cache[forma]

    return leer


def _referencia(crudo: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """x @ descuantizar(crudo, fp32).T, por trozos de filas, en fp32."""
    pesos = PesosQ2_0(crudo=crudo, n=crudo.shape[0], k=q2_0.columnas(crudo.shape[1]))
    assert x.shape[1] == pesos.k
    xf = x.float()
    trozos = []
    for f0 in range(0, pesos.n, TROZO):
        w = PesosQ2_0(crudo=crudo[f0 : f0 + TROZO], n=0, k=pesos.k).descuantizar(torch.float32)
        trozos.append(xf @ w.T)
    return torch.cat(trozos, dim=1)


def _error(y: torch.Tensor, r: torch.Tensor) -> float:
    return ((y.float() - r).norm() / r.norm()).item()


def _capa(crudo: torch.Tensor) -> torch.nn.Module:
    capa = torch.nn.Module()
    capa.weight = torch.nn.Parameter(crudo.clone(), requires_grad=False)
    return capa


def _preparada(nombre: str, crudo: torch.Tensor):
    nucleo = crear_nucleo(nombre)
    capa = _capa(crudo)
    pesos = PesosQ2_0(crudo=capa.weight.data, n=crudo.shape[0], k=q2_0.columnas(crudo.shape[1]))
    nucleo.preparar(capa, pesos)
    return nucleo, capa


def _x(m: int, k: int, dtype=torch.bfloat16, semilla: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(semilla + m)
    return torch.randn(m, k, generator=g, device="cuda").to(dtype)


def _desplazar_codigos(crudo: torch.Tensor) -> torch.Tensor:
    """Control: los mismos bytes con cada código movido una columna (escalas intactas)."""
    d, q = q2_0.escalas_y_codigos(crudo)
    n, k = q.shape
    q = torch.roll(q, 1, dims=1).view(n, k // 64, 16, 4)
    qs = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
    db = d.contiguous().view(torch.uint8).view(n, k // 64, 2)
    return torch.cat([db, qs], dim=-1).reshape(n, -1)


# --------------------------------------------------------------------------- variante A


@pytest.mark.parametrize("forma", list(FORMAS))
def test_variante_a_igual_a_referencia(forma, crudos):
    crudo = crudos(forma)
    n, k = crudo.shape[0], q2_0.columnas(crudo.shape[1])
    nucleo, capa = _preparada("a", crudo)
    assert capa.weight.numel() == 0  # soltó los bytes crudos
    errores = {}
    for m in MS:
        x = _x(m, k)
        y = nucleo.multiplicar(capa, x)
        assert y.shape == (m, n) and y.dtype == torch.bfloat16
        errores[m] = _error(y, _referencia(crudo, x))
    print(f"{forma}: error relativo por m {errores}")
    assert max(errores.values()) < TOL, errores


@pytest.mark.parametrize("m", (1, 64))
def test_variante_a_fp16(m, crudos):
    crudo = crudos("out_6144x5120")
    nucleo, capa = _preparada("a", crudo)
    x = _x(m, 6144, torch.float16)
    y = nucleo.multiplicar(capa, x)
    assert y.dtype == torch.float16
    assert _error(y, _referencia(crudo, x)) < TOL


@pytest.mark.parametrize("m", (1, 64))
def test_variante_a_control_codigos_desplazados(m, crudos):
    """La prueba detecta un error: pesos con los códigos movidos una columna fallan."""
    crudo = crudos("out_6144x5120")
    nucleo, capa = _preparada("a", _desplazar_codigos(crudo))
    x = _x(m, 6144)
    err = _error(nucleo.multiplicar(capa, x), _referencia(crudo, x))
    print(f"control desplazado m={m}: error relativo {err:.3f}")
    assert err > 10 * TOL


def test_variante_a_m_cero(crudos):
    crudo = crudos("out_6144x5120")
    nucleo, capa = _preparada("a", crudo)
    assert nucleo.multiplicar(capa, _x(1, 6144)[:0]).shape == (0, 5120)


def test_variante_a_torch_compile(crudos):
    """La op registrada tiene implementación fake: torch.compile la traza sin romper."""
    crudo = crudos("out_6144x5120")
    nucleo, capa = _preparada("a", crudo)

    def f(x):
        return nucleo.multiplicar(capa, x * 1.0) + 0.0

    fc = torch.compile(f, fullgraph=True, dynamic=True)
    for m in (3, 33):
        x = _x(m, 6144)
        assert _error(fc(x), _referencia(crudo, x)) < TOL
