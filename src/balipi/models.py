"""Read the experiment config and load models."""
from pathlib import Path

# Tried in this order unless the config sets `model_class` for a model.
# Some newer models (for example Qwen3.5 and Gemma 4) are published as
# multimodal models and load with the second class.
MODEL_CLASSES = ("AutoModelForCausalLM", "AutoModelForMultimodalLM")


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
    import transformers

    dtype = getattr(torch, entry.get("dtype", "float16"))
    tok = transformers.AutoTokenizer.from_pretrained(entry["hf_id"])
    classes = [entry["model_class"]] if "model_class" in entry else MODEL_CLASSES
    problems = []
    for class_name in classes:
        cls = getattr(transformers, class_name, None)
        if cls is None:
            problems.append(f"{class_name}: not in this transformers version "
                            "(try: pip install -U transformers)")
            continue
        try:
            model = cls.from_pretrained(
                entry["hf_id"], dtype=dtype, device_map="auto").eval()
        except (ValueError, KeyError) as err:
            problems.append(f"{class_name}: {err}")
            continue
        print(f"Loaded {entry['hf_id']} with {class_name}")
        return model, tok
    raise SystemExit("Could not load the model.\n" + "\n".join(problems))
