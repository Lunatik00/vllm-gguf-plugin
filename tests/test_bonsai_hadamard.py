# SPDX-License-Identifier: Apache-2.0
"""ISC-2 de albedo: la rotación en línea coincide con la referencia NumPy.

La referencia es ``albedo/scripts/referencia.py`` (float64). Se busca en
``$ALBEDO_REFERENCIA``, luego en ``/albedo/scripts`` (contenedor) y luego junto al fork.
Si existe el GGUF de Bonsai (``$ALBEDO_GGUF``), se usan sus signos reales.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm_gguf_plugin.bonsai.hadamard import (
    RotacionHadamard,
    fwht_bloques,
    matriz_hadamard,
    perm_gdn_mosaico_a_agrupado,
)


def _cargar_referencia():
    candidatos = [
        os.environ.get("ALBEDO_REFERENCIA"),
        "/albedo/scripts/referencia.py",
        str(Path(__file__).resolve().parents[2] / "scripts" / "referencia.py"),
    ]
    for c in candidatos:
        if c and Path(c).is_file():
            spec = importlib.util.spec_from_file_location("albedo_referencia", c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    pytest.fail(f"no encuentro albedo/scripts/referencia.py en {candidatos}")


ref = _cargar_referencia()
BLOQUE = 1024
ANCHOS = (5120, 6144, 17408)
# Error relativo en norma tras redondear la salida al dtype: fp16 (ISC-2) y bf16.
TOL = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 1e-6}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
GGUF = os.environ.get("ALBEDO_GGUF", "/modelos/Ternary-Bonsai-2.5-27B-Q2_0.gguf")


def _signos_reales():
    if not Path(GGUF).is_file():
        return None
    import gguf

    meta = ref.leer_hadamard(gguf.GGUFReader(GGUF))
    assert meta["bloque"] == BLOQUE
    return meta["signos"]


SIGNOS_REALES = _signos_reales()


def _signos(ancho: int, semilla: int = 0) -> np.ndarray:
    if SIGNOS_REALES is not None:
        return np.asarray(SIGNOS_REALES[ancho], dtype=np.int8)
    rng = np.random.default_rng(semilla + ancho)
    return np.where(rng.random(ancho) < 0.5, -1, 1).astype(np.int8)


def _err(a: torch.Tensor, b: np.ndarray) -> float:
    a = a.double().cpu().numpy()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _x(tokens, ancho, dtype, device, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    # Escala y colas pesadas parecidas a activaciones reales (algunos valores grandes).
    x = torch.randn(tokens, ancho, generator=g) * 0.5
    x[:, :: max(1, ancho // 7)] *= 40
    return x.to(dtype).to(device)


def test_matriz_igual_a_referencia():
    h = matriz_hadamard(BLOQUE).double().numpy()
    np.testing.assert_array_equal(h, ref.hadamard_sylvester(BLOQUE))
    np.testing.assert_allclose(h @ h, np.eye(BLOQUE), atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", ["matmul", "mariposa"])
@pytest.mark.parametrize("ancho", ANCHOS)
def test_fwht_igual_a_referencia(device, impl, ancho):
    x = _x(9, ancho, torch.float32, device)
    y = fwht_bloques(x, BLOQUE, impl=impl)
    assert y.dtype == torch.float32
    esperado = ref.fwht_bloques(x.double().cpu().numpy(), BLOQUE)
    assert _err(y, esperado) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", ["matmul", "mariposa", "triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ancho", ANCHOS)
@pytest.mark.parametrize("tokens", [1, 7, 256])
def test_entrada_igual_a_referencia(device, impl, dtype, ancho, tokens):
    s = _signos(ancho)
    rot = RotacionHadamard(BLOQUE, torch.from_numpy(s), impl=impl).to(device)
    x = _x(tokens, ancho, dtype, device, semilla=tokens)
    y = rot.entrada(x)
    assert y.dtype == dtype and y.shape == x.shape and y.device == x.device
    esperado = ref.rotar_entrada(x.double().cpu().numpy(), s, BLOQUE)
    assert _err(y, esperado) < TOL[dtype]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", ["matmul", "triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_inversa_igual_a_referencia(device, impl, dtype):
    s = _signos(5120)
    rot = RotacionHadamard(BLOQUE, torch.from_numpy(s), impl=impl).to(device)
    z = _x(33, 5120, torch.float16, device, semilla=5)  # filas Q2_0 descuantizadas: fp16 exacto
    h = rot.inversa(z, dtype=dtype)
    assert h.dtype == dtype
    esperado = ref.rotar_inversa(z.double().cpu().numpy(), s, BLOQUE)
    assert _err(h, esperado) < TOL[dtype]
    # La inversa deshace la entrada.
    vuelta = rot.entrada(h.float())
    assert _err(vuelta, z.double().cpu().numpy()) < TOL[dtype]


@pytest.mark.parametrize("device", DEVICES)
def test_lotes_de_cualquier_forma(device):
    s = _signos(6144)
    rot = RotacionHadamard(BLOQUE, torch.from_numpy(s)).to(device)
    x = _x(6, 6144, torch.bfloat16, device).view(2, 3, 6144)
    plano = rot.entrada(x.reshape(6, 6144)).view(2, 3, 6144)
    torch.testing.assert_close(rot.entrada(x), plano, rtol=0, atol=0)


def test_perm_gdn_igual_a_referencia():
    hd, nk, rep = 128, 16, 3  # Bonsai 2.5 27B: 48 cabezas de valor, 16 de clave
    x = np.random.default_rng(0).standard_normal((4, hd * nk * rep))
    y = perm_gdn_mosaico_a_agrupado(torch.from_numpy(x), hd, nk, rep).numpy()
    np.testing.assert_array_equal(y, ref.perm_gdn_mosaico_a_agrupado(x, hd, nk, rep))
    # Cabeza de valor j en orden agrupado = (k = j // rep, r = j % rep); en mosaico
    # está en la posición r * nk + k.
    xh = x.reshape(4, rep * nk, hd)
    yh = y.reshape(4, nk * rep, hd)
    for j in range(nk * rep):
        k, r = divmod(j, rep)
        np.testing.assert_array_equal(yh[:, j], xh[:, r * nk + k])


@pytest.mark.parametrize("device", DEVICES)
def test_lineal_plegado_conserva_la_salida(device):
    """W·x == W_f·rot(x) con W_f = W·D·H (así pliega PrismML)."""
    ancho, salida = 6144, 96
    s = _signos(ancho)
    rng = np.random.default_rng(1)
    w = rng.integers(-1, 2, size=(salida, ancho)).astype(np.float64)
    h = ref.hadamard_sylvester(BLOQUE)
    w_f = (w * s).reshape(salida, ancho // BLOQUE, BLOQUE) @ h
    w_f = w_f.reshape(salida, ancho)
    rot = RotacionHadamard(BLOQUE, torch.from_numpy(s)).to(device)
    x = _x(5, ancho, torch.float32, device)
    y = rot.entrada(x).double().cpu().numpy() @ w_f.T
    esperado = x.double().cpu().numpy() @ w.T
    assert np.linalg.norm(y - esperado) / np.linalg.norm(esperado) < 1e-5


# --------------------------------------------------------- kernel Triton (CUDA)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")


@cuda
@pytest.mark.parametrize("ancho", ANCHOS)
@pytest.mark.parametrize("tokens", [1, 16, 2048])
def test_triton_igual_a_matmul_y_referencia(ancho, tokens):
    """El kernel fusionado frente a la versión torch anterior (matmul) y a NumPy, con
    entrada bf16 (la del modelo) y salida bf16 o fp16 (la de la variante B)."""
    s = torch.from_numpy(_signos(ancho))
    tri = RotacionHadamard(BLOQUE, s, impl="triton").to("cuda")
    mat = RotacionHadamard(BLOQUE, s, impl="matmul").to("cuda")
    x = _x(tokens, ancho, torch.bfloat16, "cuda", semilla=tokens + 1)
    esperado = ref.rotar_entrada(x.double().cpu().numpy(), s.numpy(), BLOQUE)
    y_tri = tri.entrada(x)
    y_mat = mat.entrada(x)
    assert y_tri.dtype == torch.bfloat16
    assert _err(y_tri, esperado) < TOL[torch.bfloat16]
    # Las dos acumulan en fp32 y redondean una vez a bf16: difieren a lo sumo en 1 ulp
    # (más el error de fp32 en valores casi nulos por cancelación).
    dif = (y_tri.float() - y_mat.float()).abs()
    assert (dif <= y_mat.float().abs() * 2**-7 + 1e-5 * x.float().abs().max()).all()
    assert (y_tri != y_mat).float().mean() < 0.01
    # Salida fp16 directa (variante B): error de fp16, no el de pasar por bf16.
    y16 = tri.entrada(x, torch.float16)
    assert y16.dtype == torch.float16
    assert _err(y16, esperado) < TOL[torch.float16]
    torch.testing.assert_close(y16, mat.entrada(x).to(torch.float16), rtol=2**-7, atol=1e-6)


@cuda
def test_triton_inversa_fp16_a_bf16():
    """Embedding: z fp16 exacto -> h bf16 con un solo redondeo (como la versión torch)."""
    s = torch.from_numpy(_signos(5120))
    tri = RotacionHadamard(BLOQUE, s, impl="triton").to("cuda")
    mat = RotacionHadamard(BLOQUE, s, impl="matmul").to("cuda")
    z = _x(40, 5120, torch.float16, "cuda", semilla=9)
    h = tri.inversa(z, dtype=torch.bfloat16)
    assert h.dtype == torch.bfloat16
    esperado = ref.rotar_inversa(z.double().cpu().numpy(), s.numpy(), BLOQUE)
    assert _err(h, esperado) < TOL[torch.bfloat16]
    assert (h != mat.inversa(z, dtype=torch.bfloat16)).float().mean() < 0.01


@cuda
def test_triton_control_signos_invertidos():
    """Control: con los signos cambiados el kernel debe alejarse de la referencia."""
    s = _signos(6144)
    rot = RotacionHadamard(BLOQUE, torch.from_numpy(-s), impl="triton").to("cuda")
    x = _x(7, 6144, torch.float16, "cuda")
    assert _err(rot.entrada(x), ref.rotar_entrada(x.double().cpu().numpy(), s, BLOQUE)) > 1.0


@cuda
def test_triton_compila_y_grafo_cuda():
    """Op de torch con implementación fake: torch.compile(fullgraph) y grafo CUDA."""
    from vllm_gguf_plugin.bonsai.hadamard_triton import rotar

    s = torch.from_numpy(_signos(5120)).float().cuda()

    def f(x):
        return rotar(x, s, BLOQUE, dtype=torch.float16)

    x = _x(3, 5120, torch.bfloat16, "cuda")
    eager = f(x)
    comp = torch.compile(f, fullgraph=True, dynamic=True)
    torch.testing.assert_close(comp(x), eager, rtol=0, atol=0)
    x17 = _x(17, 5120, torch.bfloat16, "cuda", semilla=3)
    torch.testing.assert_close(comp(x17), f(x17), rtol=0, atol=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = f(x)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y, eager, rtol=0, atol=0)
