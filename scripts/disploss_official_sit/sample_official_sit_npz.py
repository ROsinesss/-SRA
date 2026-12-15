"""Official-style sampler wrapper.

This delegates to the ADM-compatible sampler in the previous experiment folder,
but the wrapper lives here so future official-style workflows have one stable
entry point. Pass `--official_time` for checkpoints trained by this folder or by
the official SiT code.
"""

from scripts.disploss_paper_repro.sample_adm_npz import main


if __name__ == "__main__":
    main()
