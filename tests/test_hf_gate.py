"""Realce de altas frequências no gating do GmNet (exige PyTorch; roda no Colab)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from cerrado_flora.models.factory import build_model
from cerrado_flora.models.gmnet import gmnet_s3, hf_gate_summary, high_pass, load_pretrained


def _pair(seed=0):
    """GmNet-S3 sem e com hf_gate, com os mesmos pesos (gamma_hf = 0), em modo de avaliação."""
    torch.manual_seed(seed)
    base = gmnet_s3(num_classes=5)
    hf = gmnet_s3(num_classes=5, hf_gate=True)
    missing, unexpected = hf.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.endswith(".gamma_hf") for k in missing)
    for m in (base, hf):  # gamma = 1e-6 deixaria os blocos quase nulos no teste
        for blk in m.modules():
            if getattr(blk, "gamma", None) is not None:
                blk.gamma.data.fill_(1.0)
    return base.eval(), hf.eval()


def test_high_pass_of_constant_is_zero_including_borders():
    x = torch.full((2, 3, 7, 7), 3.5)
    assert torch.allclose(high_pass(x), torch.zeros_like(x), atol=1e-6)


def test_zero_gamma_hf_reproduces_original_output():
    base, hf = _pair()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(base(x), hf(x), atol=1e-6)


def test_nonzero_gamma_hf_changes_output_and_receives_gradient():
    base, hf = _pair()
    x = torch.randn(2, 3, 64, 64)
    hf.train()
    hf(x).sum().backward()
    grads = [b.gamma_hf.grad for b in hf.modules() if getattr(b, "gamma_hf", None) is not None]
    assert len(grads) == 17 and all(g is not None and g.abs().sum() > 0 for g in grads)
    hf.eval()
    with torch.no_grad():
        for b in hf.modules():
            if getattr(b, "gamma_hf", None) is not None:
                b.gamma_hf.fill_(0.5)
        assert not torch.allclose(base(x), hf(x))


def test_parameter_overhead_is_12480():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(gmnet_s3(hf_gate=True)) - n(gmnet_s3()) == 12_480


def test_summary_per_stage():
    rows = hf_gate_summary(gmnet_s3(hf_gate=True))
    assert [r["stage"] for r in rows] == [1, 2, 3, 4]
    assert [r["n"] for r in rows] == [3 * 192, 3 * 384, 8 * 768, 3 * 1536]
    assert all(r["max"] == 0 for r in rows)
    assert hf_gate_summary(gmnet_s3()) == []


def _save_like_official(model, path):
    """Mesmo formato do gmnet_s3.npy: array de objeto com um dict de arrays NumPy."""
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    np.save(path, np.array(sd, dtype=object), allow_pickle=True)


def test_load_pretrained_allows_only_missing_gamma_hf(tmp_path):
    torch.manual_seed(0)
    ref = gmnet_s3()
    path = tmp_path / "ck.npy"
    _save_like_official(ref, path)
    m = load_pretrained(path, num_classes=30, hf_gate=True)
    assert torch.equal(m.stem[0].conv.weight, ref.stem[0].conv.weight)
    assert all(b.gamma_hf.abs().sum() == 0 for b in m.modules()
               if getattr(b, "gamma_hf", None) is not None)
    # sem hf_gate continua estrito
    assert load_pretrained(path, num_classes=30).head.out_features == 30
    # qualquer outra chave ausente continua sendo erro
    sd = {k: v.numpy() for k, v in ref.state_dict().items() if k != "stem.0.conv.weight"}
    np.save(tmp_path / "bad.npy", np.array(sd, dtype=object), allow_pickle=True)
    with pytest.raises(RuntimeError):
        load_pretrained(tmp_path / "bad.npy", hf_gate=True)


def test_factory_hf_gate_only_for_gmnet():
    assert hf_gate_summary(build_model({"arch": "gmnet_s3", "hf_gate": True}, 5, None))
    with pytest.raises(ValueError):
        build_model({"arch": "starnet_s4", "hf_gate": True}, 5, None)
