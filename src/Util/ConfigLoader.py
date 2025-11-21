import yaml
from pathlib import Path

def load_config(config_file: str = None) -> dict:

    # Correct project root (parent of 'src' folder)
    PROJECT_ROOT = Path(__file__).resolve().parents[2]  # adjust if your folder structure changes

    # Default config path
    if config_file is None:
        config_file = PROJECT_ROOT / "config.yml"
    else:
        config_file = Path(config_file).resolve()
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found at: {config_file}")
    
    # Load YAML
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    
    # Resolve paths
    for key, value in config.items():
        if isinstance(value, str) and ("path" in key.lower() or value.startswith("../") or value.startswith("./")):
            config[key] = (PROJECT_ROOT / value).resolve()
    
    return config
