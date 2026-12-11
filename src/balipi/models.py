"""Read the experiment config and load models."""
from pathlib import Path


def load_config(path):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def get_entry(cfg, name):
    for entry in cfg["models"]:
        if entry["name"] == name:
            if str(entry["hf_id"]).upper() == "TODO":
                raise SystemExit(f"hf_id for '{name}' is still TODO in the config. "
                                 "Copy the exact id from its Hugging Face page.")
            return entry
    names = ", ".join(e["name"] for e in cfg["models"])
    raise SystemExit(f"Unknown model '{name}'. Choices: {names}")


def safe_name(name):
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def load_model(entry):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, entry.get("dtype", "float16"))
    tok = AutoTokenizer.from_pretrained(entry["hf_id"])
    model = AutoModelForCausalLM.from_pretrained(
        entry["hf_id"], dtype=dtype, device_map="auto").eval()
    return model, tok
