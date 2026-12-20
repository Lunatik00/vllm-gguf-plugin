# SPDX-License-Identifier: Apache-2.0
"""ISC-3/ISC-4 de albedo: los núcleos Q2_0 de las variantes multiplican como la referencia.

Variante B (``-k variante_b``): Q2_0 reempaquetado a int4 uint4b8 grupo 64 para Marlin.
- Pesos idénticos: se multiplica por la identidad (x = I en fp16, por trozos) y la salida
  de Marlin, que es W.T tal como Marlin la descuantiza, se compara bit a bit con
  ``descuantizar`` (fp16 exacto) de los bytes Q2_0 originales.
- GEMM: x bf16 con m = 1, 7, 64, 512 contra x @ W.T en fp32.
- Controles que deben detectar errores: desplazamiento 8 en vez de 7 y escalas en bf16.

Usa tensores reales del GGUF (``$ALBEDO_GGUF``) y CUDA; si faltan, se salta.
``ALBEDO_COMPLETO=1`` activa la comprobación de identidad sobre los 401 tensores Q2_0.
"""

import os
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.bonsai import q2_0
from vllm_gguf_plugin.bonsai.nucleo import VARIANTES, PesosQ2_0, crear_nucleo

GGUF = os.environ.get("ALBEDO_GGUF", "/modelos/Ternary-Bonsai-2.5-27B-Q2_0.gguf")
pytestmark = [
    pytest.mark.skipif(not Path(GGUF).is_file(), reason="sin GGUF de Bonsai"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA"),
]

# Formas reales (k -> n) de vLLM, como tensores del GGUF (fusionados = filas concatenadas).
FORMAS = {
    "5120->10240 (in_proj_qkv GDN)": ["blk.0.attn_qkv.weight"],
    "5120->34816 (gate_up)": ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
    "17408->5120 (down)": ["blk.0.ffn_down.weight"],
    "6144->5120 (out_proj GDN)": ["blk.0.ssm_out.weight"],
    "6144->5120 (o_proj)": ["blk.3.attn_output.weight"],
    "5120->14336 (qkv_proj)": ["blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"],
    "5120->248320 (lm_head)": ["output.weight"],
}
MS = (1, 7, 64, 512)
TOL_GEMM = 1e-2  # error relativo en norma; el redondeo de la salida a bf16 da ~3e-3


@pytest.fixture(scope="module")
def tensores():
    return {t.name: t for t in gguf.GGUFReader(GGUF).tensors}


@pytest.fixture(autouse=True)
def _sin_tf32():
    previo = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previo


def _crudo(tensores, nombres) -> torch.Tensor:
    partes = []
    for nombre in nombres:
        t = tensores[nombre]
        partes.append(torch.from_numpy(np.array(t.data.reshape(-1, t.data.shape[-1]))))
    return torch.cat(partes).cuda()


class _Capa(torch.nn.Module):
    def __init__(self, crudo):
        super().__init__()
        self.weight = torch.nn.Parameter(crudo, requires_grad=False)


def _preparar(crudo, nucleo=None):
    """Prepara una capa con una copia de ``crudo`` (el núcleo libera la suya)."""
    from vllm_gguf_plugin.bonsai.linear_marlin import Nucleo

    nucleo = nucleo or Nucleo()
    capa = _Capa(crudo.clone())
    pesos = PesosQ2_0(crudo=capa.weight.data, n=crudo.shape[0], k=q2_0.columnas(crudo.shape[1]))
    nucleo.preparar(capa, pesos)
    return nucleo, capa


def _diferencias_identidad(nucleo, capa, crudo, trozo=1024) -> int:
    """Nº de pesos (de n·k) donde la W que usa Marlin difiere de la referencia fp16."""
    k = q2_0.columnas(crudo.shape[1])
    malos = 0
    for c0 in range(0, k, trozo):
        c1 = min(k, c0 + trozo)
        x = torch.zeros(c1 - c0, k, dtype=torch.float16, device="cuda")
        x[:, c0:c1] = torch.eye(c1 - c0, dtype=torch.float16, device="cuda")
        wt = nucleo.multiplicar(capa, x)  # [c1-c0, n] = W[:, c0:c1].T
        # Las columnas c0..c1 de W son los bloques Q2_0 c0/64..c1/64 de cada fila.
        ref = q2_0.descuantizar(crudo[:, c0 // 64 * 18 : c1 // 64 * 18], torch.float16)
        malos += int((wt.t() != ref).sum())
    return malos


def _ref_gemm(x, crudo, filas=16384):
    xf = x.float()
    return torch.cat(
        [
            xf @ q2_0.descuantizar(crudo[f : f + filas], torch.float32).T
            for f in range(0, crudo.shape[0], filas)
        ],
        dim=-1,
    )


def _err_rel(y, ref):
    return float((y.float() - ref).norm() / ref.norm())


def test_variante_b_registrada():
    assert VARIANTES["b"] == "vllm_gguf_plugin.bonsai.linear_marlin"
    assert crear_nucleo("b").nombre == "b"


@pytest.mark.parametrize("forma", list(FORMAS))
def test_variante_b_pesos_identicos(tensores, forma):
    crudo = _crudo(tensores, FORMAS[forma])
    nucleo, capa = _preparar(crudo)
    # Los bytes Q2_0 se liberaron: Marlin trabaja solo con su copia int4.
    assert capa.weight.numel() == 0
    assert _diferencias_identidad(nucleo, capa, crudo) == 0


@pytest.mark.parametrize("forma", list(FORMAS))
def test_variante_b_gemm(tensores, forma):
    crudo = _crudo(tensores, FORMAS[forma])
    nucleo, capa = _preparar(crudo)
    k = q2_0.columnas(crudo.shape[1])
    g = torch.Generator(device="cuda").manual_seed(0)
    for m in MS:
        x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
        y = nucleo.multiplicar(capa, x)
        assert y.dtype == torch.bfloat16 and y.shape == (m, crudo.shape[0])
        err = _err_rel(y, _ref_gemm(x, crudo))
        print(f"{forma} m={m}: error relativo {err:.2e}")
        assert err < TOL_GEMM, (forma, m, err)


def test_variante_b_control_desplazamiento(tensores):
    """Control: q4 = q2 + 8 (error de un desplazamiento) lo detectan ambas pruebas."""
    from vllm_gguf_plugin.bonsai.linear_marlin import Nucleo

    crudo = _crudo(tensores, ["blk.0.ssm_out.weight"])
    nucleo, capa = _preparar(crudo, Nucleo(desplazamiento=8))
    malos = _diferencias_identidad(nucleo, capa, crudo)
    print(f"desplazamiento 8: {malos} pesos distintos de {crudo.shape[0] * 6144}")
    assert malos > 0
    x = torch.randn(7, 6144, device="cuda").to(torch.bfloat16)
    assert _err_rel(nucleo.multiplicar(capa, x), _ref_gemm(x, crudo)) > TOL_GEMM


def test_variante_b_control_escalas_bf16(tensores):
    """Control: con escalas y activaciones bf16 (Marlin bf16) los pesos NO son exactos.

    Por esto la variante B corre Marlin en fp16: las escalas d de Q2_0 son fp16.
    """
    from vllm_gguf_plugin.bonsai import linear_marlin as lm

    crudo = _crudo(tensores, ["blk.0.ssm_out.weight"])
    nucleo, capa = _preparar(crudo)
    n, k = crudo.shape[0], 6144
    escalas_bf16 = capa.marlin_escalas.to(torch.bfloat16)
    x = torch.eye(1024, k, dtype=torch.bfloat16, device="cuda")
    wt = lm.gemm(x, capa.marlin_qweight, escalas_bf16, capa.marlin_vacio, n, k)
    ref = q2_0.descuantizar(crudo[:, : 1024 // 64 * 18], torch.float32)
    malos = int((wt.t().float() != ref).sum())
    print(f"escalas bf16: {malos} pesos distintos de {n * 1024}")
    assert malos > 0


def test_variante_b_compila(tensores):
    """multiplicar funciona bajo torch.compile (op con implementación fake) con m dinámica."""
    crudo = _crudo(tensores, ["blk.0.ssm_out.weight"])
    nucleo, capa = _preparar(crudo)
    f = torch.compile(lambda x: nucleo.multiplicar(capa, x), fullgraph=True, dynamic=True)
    for m in (3, 17):
        x = torch.randn(m, 6144, device="cuda").to(torch.bfloat16)
        torch.testing.assert_close(f(x), nucleo.multiplicar(capa, x), rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("ALBEDO_COMPLETO") != "1", reason="ALBEDO_COMPLETO=1")
def test_variante_b_modelo_completo(tensores):
    total = 0
    for nombre, t in tensores.items():
        if t.tensor_type != q2_0.Q2_0 or nombre == "token_embd.weight":
            continue
        crudo = _crudo(tensores, [nombre])
        nucleo, capa = _preparar(crudo)
        malos = _diferencias_identidad(nucleo, capa, crudo, trozo=2048)
        assert malos == 0, nombre
        total += crudo.shape[0] * q2_0.columnas(crudo.shape[1])
        del nucleo, capa, crudo
        torch.cuda.empty_cache()
    print(f"modelo completo: {total} pesos idénticos")
