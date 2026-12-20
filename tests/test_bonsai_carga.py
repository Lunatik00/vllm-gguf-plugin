# SPDX-License-Identifier: Apache-2.0
"""Carga de Bonsai: Q2_0 en torch, metadatos, qué capas rotan y orden de ssm_out.

Necesita el GGUF real (``$ALBEDO_GGUF``, por defecto el montado en el contenedor de
albedo); si no está, se salta.
"""

import importlib.util
import os
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.bonsai import q2_0
from vllm_gguf_plugin.bonsai.hadamard import RotacionHadamard, perm_gdn_mosaico_a_agrupado
from vllm_gguf_plugin.bonsai.metadatos import leer_metadatos
from vllm_gguf_plugin.quantization.layout import GGUFHeadTilingLayout

GGUF = os.environ.get("ALBEDO_GGUF", "/modelos/Ternary-Bonsai-2.5-27B-Q2_0.gguf")
pytestmark = pytest.mark.skipif(not Path(GGUF).is_file(), reason="sin GGUF de Bonsai")


def _referencia():
    for c in (
        os.environ.get("ALBEDO_REFERENCIA"),
        "/albedo/scripts/referencia.py",
        str(Path(__file__).resolve().parents[2] / "scripts" / "referencia.py"),
    ):
        if c and Path(c).is_file():
            spec = importlib.util.spec_from_file_location("albedo_referencia", c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    pytest.fail("no encuentro albedo/scripts/referencia.py")


@pytest.fixture(scope="module")
def lector():
    return gguf.GGUFReader(GGUF)


@pytest.fixture(scope="module")
def tensores(lector):
    return {t.name: t for t in lector.tensors}


def _crudo(t, filas=None):
    d = t.data.reshape(-1, t.data.shape[-1])
    return np.asarray(d if filas is None else d[:filas])


def test_q2_0_torch_igual_a_referencia(tensores):
    ref = _referencia()
    for nombre in ("blk.0.ffn_down.weight", "blk.3.attn_q.weight", "token_embd.weight"):
        crudo = _crudo(tensores[nombre], 300)
        esperado = ref.descuantizar_q2_0(crudo)
        for dtype in (torch.float16, torch.float32):
            w = q2_0.descuantizar(torch.from_numpy(crudo), dtype)
            np.testing.assert_array_equal(w.float().numpy(), esperado)


def test_metadatos(tensores):
    meta = leer_metadatos(GGUF)
    assert meta.bloque == 1024 and meta.gdn_v_agrupado
    assert set(meta.signos) == {5120, 6144, 17408}
    assert len(meta.pesos) == 401 and "output.weight" in meta.pesos
    assert meta.inversos == {"token_embd.weight"}
    # Todo Q2_0 salvo token_embd está plegado, y nada que no sea Q2_0 lo está.
    q2 = {n for n, t in tensores.items() if t.tensor_type == q2_0.Q2_0}
    assert q2 - meta.pesos == {"token_embd.weight"}
    assert meta.pesos <= q2


def test_capas_que_rotan(monkeypatch):
    """Nombres de vLLM (Qwen3_5ForCausalLM) -> ancho, con capas fusionadas."""
    from vllm_gguf_plugin.bonsai.config import ConfigBonsai
    from vllm_gguf_plugin.weights_adapter.qwen3_5 import build_qwen35_text_mapper

    monkeypatch.setenv("ALBEDO_VARIANTE", "ref")
    meta = leer_metadatos(GGUF)
    mapper = build_qwen35_text_mapper(is_multimodal=False, is_moe=False)
    nombres = [t.name for t in gguf.GGUFReader(GGUF).tensors]
    name_map = {n: m for n in nombres if (m := mapper.apply_list([n])[0]) != n}
    b = ConfigBonsai.desde_gguf(GGUF, meta, name_map)
    fus = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    capas = {"lm_head": 5120}
    for i in range(64):
        p = f"model.layers.{i}"
        capas[f"{p}.mlp.gate_up_proj"] = 5120
        capas[f"{p}.mlp.down_proj"] = 17408
        if i % 4 == 3:
            capas[f"{p}.self_attn.qkv_proj"] = 5120
            capas[f"{p}.self_attn.o_proj"] = 6144
        else:
            capas[f"{p}.linear_attn.in_proj_qkvz"] = 5120
            capas[f"{p}.linear_attn.out_proj"] = 6144
            assert b.ancho_rotado(f"{p}.linear_attn.in_proj_ba", fus) is None
    for capa, ancho in capas.items():
        assert b.ancho_rotado(capa, fus) == ancho, capa
    assert b.ancho_rotado("model.embed_tokens", fus) is None
    assert b.ancho_inverso("model.embed_tokens", fus) == 5120
    b.verificar()


def test_ssm_out_orden_coherente_con_llama_cpp(tensores):
    """El camino de vLLM para ssm_out coincide con el de llama.cpp.

    llama.cpp: la GDN produce cabezas de valor en orden mosaico; build_hadamard_input
    las pasa a agrupado (perm), aplica signos y FWHT, y multiplica por W plegada.
    vLLM: la GDN produce orden agrupado (el plugin reordena las filas de in_proj al
    cargar) y el adaptador, para ssm_out cuantizado, haría ``input_to_gguf``
    (agrupado -> mosaico). Con gdn_v_grouped el método de Bonsai NO debe hacerlo:
    rota directamente la entrada agrupada.
    """
    meta = leer_metadatos(GGUF)
    hd, nk, nv = 128, 16, 48
    layout = GGUFHeadTilingLayout(heads_per_group=nv // nk, head_dim=hd)
    w = q2_0.descuantizar(torch.from_numpy(_crudo(tensores["blk.0.ssm_out.weight"], 256)), torch.float32)
    s = torch.from_numpy(meta.signos[6144].astype(np.float32))
    rot = RotacionHadamard(1024, s)
    x_vllm = torch.randn(5, nk * (nv // nk) * hd, generator=torch.Generator().manual_seed(0))

    # La GDN de llama.cpp entrega lo mismo en orden mosaico:
    x_llama = layout.input_to_gguf(x_vllm)
    y_llama = rot.entrada(perm_gdn_mosaico_a_agrupado(x_llama, hd, nk, nv // nk)) @ w.T
    y_vllm = rot.entrada(x_vllm) @ w.T
    torch.testing.assert_close(y_vllm, y_llama, rtol=0, atol=0)
    # Y aplicar además input_to_gguf (lo que haría el plugin sin Bonsai) es incorrecto.
    y_mal = rot.entrada(layout.input_to_gguf(x_vllm)) @ w.T
    assert (y_mal - y_llama).abs().max() > 1e-2
