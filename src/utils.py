import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config():
    """Membaca config.yaml dan menyesuaikannya dengan argumen command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="uji kode dengan 1.500 citra dan 2 epoch",
    )
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="skenario tanpa penanganan data tidak seimbang",
    )
    args = parser.parse_args()

    with open(ROOT / "config" / "config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config["quick_test"] = args.quick_test

    # Tiap skenario punya folder hasil sendiri supaya tidak saling menimpa
    if args.no_pos_weight:
        config["training"]["use_pos_weight"] = False
        config["output_dir"] += "_tanpa_pos_weight"
    if args.quick_test:
        config["training"]["epochs"] = 2
        config["evaluation"]["n_bootstrap"] = 100
        config["output_dir"] += "_quick_test"

    return config


def get_output_dir(config, name):
    """Mengembalikan folder models, logs, atau plots."""
    output_dir = ROOT / config["output_dir"] / name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
