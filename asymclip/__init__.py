"""AsymCLIP v2: Space-Aware Asymmetric Adaptation on Frozen Vanilla CLIP.

Note: `asymclip.data` and `asymclip.metrics` are pure NumPy/SciPy/PIL so they can be
imported cleanly in MindSpore-only Ascend environments without PyTorch installed.
"""
from __future__ import annotations

try:
    from .backbone import VanillaCLIPText, VanillaCLIPVisionDual
    from .model import (
        AsymCLIP,
        DEPLOY_PARAM_KEYS,
        TRAIN_GATE_KEYS,
        VERDICT_CONFIGS,
        build_asymclip,
        load_checkpoint,
        local_high,
        save_checkpoint,
    )
    from .selfref import (
        SELFREF_DUAL_B,
        SELFREF_Q50,
        apply_bidirectional_selfref,
        compute_peer_sim,
        make_excl_mask,
        smooth_to_518,
    )
except ImportError:
    pass
