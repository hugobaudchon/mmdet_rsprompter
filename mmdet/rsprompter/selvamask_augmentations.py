import random
import cv2
import numpy as np
from typing import Tuple, Optional

from mmdet.structures.mask import PolygonMasks, BitmapMasks
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS

# 1. Import MMDet specific transforms (REMOVE RandomRotate from here)
from mmdet.datasets.transforms import (
    Resize, RandomFlip, RandomCrop, PhotoMetricDistortion
)

# ------------------------------------------------------------
# Core helpers
# ------------------------------------------------------------
def _resize(results, scale):
    """Delegates resize to MMDet's Resize for bbox/mask correctness."""
    h, w = results['img'].shape[:2]
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    return Resize(scale=(new_w, new_h), keep_ratio=False).transform(results)


@TRANSFORMS.register_module()
class Poly2Bitmap(BaseTransform):
    """Converts PolygonMasks to BitmapMasks (Required for Albu)."""
    def transform(self, results):
        if 'gt_masks' in results:
            masks = results['gt_masks']
            # Check if it is a PolygonMasks object
            if isinstance(masks, PolygonMasks):
                h, w = results['img'].shape[:2]
                # Convert to BitmapMasks using the built-in method
                results['gt_masks'] = masks.to_bitmap_masks(h, w)
        return results


# ------------------------------------------------------------
# 1. Conditional resize  (Detectron2 ConditionalResize)
# ------------------------------------------------------------
@TRANSFORMS.register_module()
class ConditionalResize(BaseTransform):
    def __init__(self, min_size: int):
        self.min_size = int(min_size)

    def transform(self, results):
        h, w = results['img'].shape[:2]
        short = min(h, w)
        if short >= self.min_size:
            return results
        scale = self.min_size / short
        return _resize(results, scale)


# ------------------------------------------------------------
# 2. Deterministic resize within range
# ------------------------------------------------------------
@TRANSFORMS.register_module()
class DeterministicResizeWithinRange(BaseTransform):
    def __init__(self, min_size: int, max_size: int):
        self.min_size = int(min_size)
        self.max_size = int(max_size)

    def transform(self, results):
        h, w = results['img'].shape[:2]
        short, long = min(h, w), max(h, w)

        scale = 1.0
        if short < self.min_size:
            scale_up = self.min_size / short
            scale = scale_up if long * scale_up <= self.max_size else self.max_size / long
        elif long > self.max_size:
            scale = self.max_size / long

        if abs(scale - 1.0) < 1e-9:
            # Even when not resizing, ensure scale_factor is set for proper rescaling
            if 'scale_factor' not in results:
                results['scale_factor'] = (1.0, 1.0)
            return results
        return _resize(results, scale)


# ------------------------------------------------------------
# 3. Square random crop (Detectron2 SquareRandomCrop)
# ------------------------------------------------------------
@TRANSFORMS.register_module()
class RandomSquareCrop(BaseTransform):
    def __init__(self, min_side: int, max_side: int, allow_negative_crop: bool = True):
        self.min_side = min_side
        self.max_side = max_side
        self.allow_negative_crop = allow_negative_crop

    def transform(self, results):
        h, w = results['img'].shape[:2]
        max_possible = min(h, w)
        if max_possible <= 0:
            return results

        side = random.randint(min(self.min_side, max_possible),
                              min(self.max_side, max_possible))
        crop = RandomCrop(
            crop_size=(side, side),
            crop_type='absolute',
            recompute_bbox=True,
            allow_negative_crop=self.allow_negative_crop
        )
        return crop.transform(results)


# ------------------------------------------------------------
# 5. Independent brightness/contrast/saturation/hue
# ------------------------------------------------------------
@TRANSFORMS.register_module()
class RandomColorJitterWithProbs(BaseTransform):
    """Faithful D2-style: independent probs for each color op."""
    def __init__(
        self,
        brightness=0.2, brightness_prob=0.5,
        contrast=0.2, contrast_prob=0.5,
        saturation=0.2, saturation_prob=0.5,
        hue=10, hue_prob=0.3,
    ):
        self.brightness, self.brightness_prob = brightness, brightness_prob
        self.contrast, self.contrast_prob = contrast, contrast_prob
        self.saturation, self.saturation_prob = saturation, saturation_prob
        self.hue, self.hue_prob = hue, hue_prob

    def transform(self, results):
        img = results['img']
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        # Brightness
        if self.brightness and random.random() < self.brightness_prob:
            delta = random.uniform(-self.brightness, self.brightness)
            img = np.clip(img.astype(np.float32) * (1 + delta), 0, 255).astype(np.uint8)

        # Contrast
        if self.contrast and random.random() < self.contrast_prob:
            alpha = random.uniform(1 - self.contrast, 1 + self.contrast)
            img = np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

        # Saturation & hue (HSV)
        if ((self.saturation and random.random() < self.saturation_prob)
                or (self.hue and random.random() < self.hue_prob)):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
            if self.saturation and random.random() < self.saturation_prob:
                sat_alpha = random.uniform(1 - self.saturation, 1 + self.saturation)
                hsv[..., 1] = np.clip(hsv[..., 1] * sat_alpha, 0, 255)
            if self.hue and random.random() < self.hue_prob:
                hue_delta = random.randint(-self.hue, self.hue)
                hsv[..., 0] = (hsv[..., 0] + hue_delta) % 180
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

        results['img'] = img
        return results


@TRANSFORMS.register_module()
class SetBatchInputShape(BaseTransform):
    """Ensure batch_input_shape and scale_factor are set in metadata.
    
    This is needed for evaluation to ensure masks are resized correctly.
    """
    def transform(self, results):
        h, w = results['img'].shape[:2]
        
        # Set batch_input_shape to current image size
        if 'batch_input_shape' not in results:
            results['batch_input_shape'] = (h, w)
            # print(f"[SetBatchInputShape] Set batch_input_shape = {(h, w)}")
        
        # Ensure scale_factor is set (compute from ori_shape if needed)
        if 'scale_factor' not in results and 'ori_shape' in results:
            ori_h, ori_w = results['ori_shape']
            scale_h = h / ori_h
            scale_w = w / ori_w
            results['scale_factor'] = (scale_w, scale_h)
            # print(f"[SetBatchInputShape] Set scale_factor = {(scale_w, scale_h)}")
        elif 'scale_factor' not in results:
            results['scale_factor'] = (1.0, 1.0)
        
        return results
