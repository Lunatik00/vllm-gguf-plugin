# SPDX-License-Identifier: Apache-2.0
"""Carga de la cabeza MTP de Bonsai (``blk.64``, Q4_0, sin rotar) para vLLM.

Necesita el GGUF con MTP (``$ALBEDO_GGUF_MTP``, por defecto el montado en el
contenedor de albedo en ``/bonsai-mtp/``); si no está, se salta.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.bonsai.metadatos import leer_metadatos

GGUF_MTP = os.environ.get(
    "ALBEDO_GGUF_MTP", "/bonsai-mtp/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"
)
pytestmark = pytest.mark.skipif(not Path(GGUF_MTP).is_file(), reason="sin GGUF con MTP")

#: nombre GGUF -> nombre que recibe ``Qwen3_5MTP.load_weights`` (antes de "mtp." -> "model.")
ESPERADO = {
    "blk.64.nextn.eh_proj.weight": "mtp.fc.weight",
    "blk.64.nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "blk.64.nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "blk.64.nextn.shared_head_norm.weight": "mtp.norm.weight",
    "blk.64.attn_norm.weight": "mtp.layers.0.input_layernorm.weight",
    "blk.64.post_attention_norm.weight": "mtp.layers.0.post_attention_layernorm.weight",
    "blk.64.attn_q.weight": "mtp.layers.0.self_attn.q_proj.weight",
    "blk.64.attn_k.weight": "mtp.layers.0.self_attn.k_proj.weight",
    "blk.64.attn_v.weight": "mtp.layers.0.self_attn.v_proj.weight",
    "blk.64.attn_q_norm.weight": "mtp.layers.0.self_attn.q_norm.weight",
    "blk.64.attn_k_norm.weight": "mtp.layers.0.self_attn.k_norm.weight",
    "blk.64.attn_output.weight": "mtp.layers.0.self_attn.o_proj.weight",
    "blk.64.ffn_gate.weight": "mtp.layers.0.mlp.gate_proj.weight",
    "blk.64.ffn_up.weight": "mtp.layers.0.mlp.up_proj.weight",
    "blk.64.ffn_down.weight": "mtp.layers.0.mlp.down_proj.weight",
}


def _model_config(model_type):
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


def _files():
    from vllm_gguf_plugin.gguf_files import GGUFModelFiles

    return GGUFModelFiles(backbone=(GGUF_MTP,), mm_proj=None)


@pytest.fixture(scope="module")
def tensores():
    return {t.name: t for t in gguf.GGUFReader(GGUF_MTP).tensors}


@pytest.fixture(scope="module")
def mapa_mtp():
    from vllm_gguf_plugin.weights_adapter.qwen3_5 import Qwen35MtpGGUFAdapter

    return Qwen35MtpGGUFAdapter().build_name_map(_files(), _model_config("qwen3_5_mtp"))


def test_nombres_mtp(mapa_mtp, tensores):
    assert mapa_mtp == ESPERADO
    q4 = {n for n in ESPERADO if tensores[n].tensor_type == gguf.GGMLQuantizationType.Q4_0}
    assert q4 == {n for n in ESPERADO if not n.endswith("norm.weight")}


def test_mtp_sin_rotar_y_objetivo_igual(mapa_mtp, monkeypatch):
    """La cabeza MTP no está plegada; el objetivo (blk.0-63) rota lo mismo que sin MTP."""
    from vllm_gguf_plugin.loader import GGUFLoadPlan, GGUFModelLoader
    from vllm_gguf_plugin.weights_adapter.qwen3_5 import (
        Qwen35GGUFAdapter,
        Qwen35MtpGGUFAdapter,
    )

    monkeypatch.setenv("ALBEDO_VARIANTE", "ref")
    meta = leer_metadatos(GGUF_MTP)
    assert len(meta.pesos) == 401
    assert not any(n.startswith("blk.64.") for n in meta.pesos | meta.inversos)

    plan = GGUFLoadPlan(_files(), mapa_mtp, (), {})
    bonsai, borrador = GGUFModelLoader._prepare_bonsai(plan, Qwen35MtpGGUFAdapter())
    assert bonsai is None and borrador

    mapa_obj = Qwen35GGUFAdapter().build_name_map(_files(), _model_config("qwen3_5_text"))
    assert not any(n.startswith("blk.64.") for n in mapa_obj)
    assert len(mapa_obj) == len(gguf.GGUFReader(GGUF_MTP).tensors) - len(ESPERADO)
    bonsai, borrador = GGUFModelLoader._prepare_bonsai(
        GGUFLoadPlan(_files(), mapa_obj, (), {}), Qwen35GGUFAdapter()
    )
    assert not borrador and len(bonsai.rotados) == 401 and "lm_head" in bonsai.rotados

    # Control: si la cabeza estuviera plegada, el borrador se rechaza.
    plegado = dict(mapa_mtp, **{"output.weight": "lm_head.weight"})
    with pytest.raises(NotImplementedError, match="borrador MTP con pesos rotados"):
        GGUFModelLoader._prepare_bonsai(GGUFLoadPlan(_files(), plegado, (), {}), Qwen35MtpGGUFAdapter())


def test_normas_mtp(mapa_mtp, tensores):
    """Las normas se cargan como ``w - 1`` (Qwen3_5RMSNorm usa 1 + w)."""
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi
    from vllm_gguf_plugin.weights_adapter.qwen3_5 import Qwen35MtpGGUFAdapter

    pesos = Qwen35MtpGGUFAdapter().transform_weights(
        gguf_quant_weights_iterator_multi([GGUF_MTP], mapa_mtp), _model_config("qwen3_5_mtp")
    )
    vistos = 0
    inverso = {v: k for k, v in mapa_mtp.items()}
    for nombre, w in pesos:
        if inverso.get(nombre, "").endswith("norm.weight"):
            esperado = np.asarray(tensores[inverso[nombre]].data, dtype=np.float32) - 1
            np.testing.assert_array_equal(w.numpy(), esperado)
            vistos += 1
    assert vistos == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")
@pytest.mark.parametrize(
    "nombre",
    [
        "blk.64.nextn.eh_proj.weight",
        "blk.64.attn_q.weight",
        "blk.64.attn_output.weight",
        "blk.64.ffn_down.weight",
    ],
)
def test_pesos_mtp_igual_a_gguf_py(nombre, mapa_mtp, tensores):
    """Los bytes Q4_0 que recibe vLLM, descuantizados y multiplicados por el camino del
    plugin (GGUFLinearMethod), coinciden con la descuantización de gguf-py."""
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.quantization.linear import _fused_mul_mat_gguf
    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi

    t = tensores[nombre]
    cargados = dict(gguf_quant_weights_iterator_multi([GGUF_MTP], {nombre: mapa_mtp[nombre]}))
    hf = mapa_mtp[nombre]
    assert int(cargados[hf.replace("weight", "weight_type")]) == gguf.GGMLQuantizationType.Q4_0
    crudo = cargados[hf].cuda()
    ref = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy()).cuda()
    n, k = ref.shape
    assert (n, k) == (int(t.shape[1]), int(t.shape[0]))
    if nombre.endswith("eh_proj.weight"):
        assert (n, k) == (5120, 10240)  # fc: [emb normalizado, hidden normalizado] -> 5120

    w = ops.ggml_dequantize(crudo, t.tensor_type, n, k, torch.float16)
    torch.testing.assert_close(w.float(), ref, rtol=0, atol=0)

    g = torch.Generator(device="cuda").manual_seed(0)
    for m in (1, 3, 16):  # mmvq (m <= 2) y mmq
        x = torch.randn(m, k, device="cuda", generator=g, dtype=torch.float32).to(torch.bfloat16)
        y = _fused_mul_mat_gguf(x, crudo, int(t.tensor_type)).float()
        y_ref = x.float() @ ref.T
        err = ((y - y_ref).norm() / y_ref.norm()).item()
        # Los kernels GGUF cuantizan la entrada a Q8_1 (como llama.cpp): ~2 % de error.
        assert err < 3e-2, (nombre, m, err)
        # Control: con las mitades de la entrada intercambiadas el error es grande.
        if nombre.endswith("eh_proj.weight"):
            mal = torch.cat([x[:, k // 2 :], x[:, : k // 2]], dim=1).float() @ ref.T
            assert ((mal - y_ref).norm() / y_ref.norm()).item() > 0.5
