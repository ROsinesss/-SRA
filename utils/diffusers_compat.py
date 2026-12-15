"""Backward-compatible wrappers for the project-wide diffusers patches."""


def ensure_torch_xpu_stub(torch_module):
    """Keep old call sites working while sitecustomize owns the real patch."""
    try:
        from sitecustomize import patch_torch_for_diffusers
    except Exception:
        return
    patch_torch_for_diffusers(torch_module)


def ensure_torch_distributed_stubs(torch_module):
    ensure_torch_xpu_stub(torch_module)
