"""Check the extra runtime needed for ADM-style TensorFlow FID."""

from __future__ import annotations

import importlib


REQUIRED = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("tensorflow.compat.v1", "tensorflow-cpu"),
]


def main() -> None:
    missing: list[str] = []
    for module_name, package_name in REQUIRED:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            missing.append(f"{package_name}: {exc}")
        else:
            root = module_name.split(".", 1)[0]
            root_module = importlib.import_module(root)
            print(f"[adm-fid-env] {root}: {getattr(root_module, '__version__', 'unknown')}")

    if missing:
        print("\n[adm-fid-env] missing/incompatible packages:")
        for item in missing:
            print(f"  - {item}")
        print("\nInstall from local Linux wheels on BNU, for example:")
        print(
            "  pip install --no-index --find-links "
            "/path/to/home/wheels -r requirements-adm-fid.txt"
        )
        raise SystemExit(1)

    import tensorflow.compat.v1 as tf

    tf.disable_eager_execution()
    print("[adm-fid-env] TensorFlow v1 compatibility mode OK")


if __name__ == "__main__":
    main()
