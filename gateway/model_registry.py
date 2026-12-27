from pathlib import Path
import yaml


CONFIG_PATH = Path(__file__).parent.parent / "config" / "models.yaml"


def load_models():
    with open(CONFIG_PATH, "r") as file:
        config = yaml.safe_load(file)

    return config["models"]


def resolve_model(alias: str):
    models = load_models()

    if alias not in models:
        raise ValueError(f"Unknown model alias: {alias}")

    return models[alias]