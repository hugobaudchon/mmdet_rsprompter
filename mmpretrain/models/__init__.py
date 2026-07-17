# Copyright (c) OpenMMLab. All rights reserved.
from .backbones import *  # noqa: F401,F403
from .builder import (BACKBONES, CLASSIFIERS, HEADS, LOSSES, NECKS,
                      build_backbone, build_classifier, build_head, build_loss,
                      build_neck)
from .classifiers import *  # noqa: F401,F403
from .heads import *  # noqa: F401,F403
from .losses import *  # noqa: F401,F403
try:
    from .multimodal import *  # noqa: F401,F403
except Exception:  # noqa: BLE001
    # Multimodal models (BLIP/BERT wrappers) break against transformers>=5 and RSPrompter
    # never uses them — only ViTSAM/LayerNorm2d from this package. Skip instead of crashing.
    import warnings
    warnings.warn('mmpretrain.models.multimodal unavailable (transformers>=5 incompat) — '
                  'skipped; RSPrompter does not use it.')
from .necks import *  # noqa: F401,F403
from .peft import *  # noqa: F401,F403
from .retrievers import *  # noqa: F401,F403
from .selfsup import *  # noqa: F401,F403
from .tta import *  # noqa: F401,F403
from .utils import *  # noqa: F401,F403

__all__ = [
    'BACKBONES', 'HEADS', 'NECKS', 'LOSSES', 'CLASSIFIERS', 'build_backbone',
    'build_head', 'build_neck', 'build_loss', 'build_classifier'
]
