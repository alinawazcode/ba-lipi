import sys
import types

import pytest

from balipi.models import load_model


class FakeModel:
    def eval(self):
        return self


def install_fakes(monkeypatch, causal_fails, with_multimodal=True):
    calls = []

    class Causal:
        @staticmethod
        def from_pretrained(hf_id, **kwargs):
            calls.append("causal")
            if causal_fails:
                raise ValueError("Unrecognized configuration class")
            return FakeModel()

    class Multimodal:
        @staticmethod
        def from_pretrained(hf_id, **kwargs):
            calls.append("multimodal")
            return FakeModel()

    fake = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda x: "tok"),
        AutoModelForCausalLM=Causal)
    if with_multimodal:
        fake.AutoModelForMultimodalLM = Multimodal
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        float16="f16", bfloat16="bf16", float32="f32"))
    return calls


ENTRY = {"name": "m", "hf_id": "x/y"}


def test_causal_class_is_used_when_it_works(monkeypatch):
    calls = install_fakes(monkeypatch, causal_fails=False)
    load_model(ENTRY)
    assert calls == ["causal"]


def test_falls_back_to_multimodal_class(monkeypatch):
    calls = install_fakes(monkeypatch, causal_fails=True)
    _model, tok = load_model(ENTRY)
    assert calls == ["causal", "multimodal"] and tok == "tok"


def test_config_can_force_a_class(monkeypatch):
    calls = install_fakes(monkeypatch, causal_fails=False)
    load_model({**ENTRY, "model_class": "AutoModelForMultimodalLM"})
    assert calls == ["multimodal"]


def test_clear_error_when_nothing_loads(monkeypatch):
    install_fakes(monkeypatch, causal_fails=True, with_multimodal=False)
    with pytest.raises(SystemExit) as err:
        load_model(ENTRY)
    assert "pip install -U transformers" in str(err.value)
