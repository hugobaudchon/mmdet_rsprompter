# Copyright (c) OpenMMLab. All rights reserved.
"""Debug hook for visualizing model predictions during training.

This hook runs model prediction every N steps and saves visualizations
to help debug issues like 0 mAP/mAR during evaluation.
"""
import os
import os.path as osp
from typing import Optional, Dict, Any

import torch
import numpy as np
import cv2
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.dist import is_main_process

from mmdet.registry import HOOKS
from mmdet.structures import DetDataSample


@HOOKS.register_module()
class DebugPredictionHook(Hook):
    """Hook to visualize model predictions during training.
    
    This hook periodically runs the model in eval mode and saves
    visualizations of predictions vs ground truth to help debug
    evaluation issues.
    
    Args:
        interval (int): Interval (in iterations) to run visualization.
            Defaults to 5.
        out_dir (str): Directory to save visualizations. 
            Defaults to 'RSPrompter/debug_vis'.
        score_thr (float): Score threshold for visualization.
            Defaults to 0.05.
        max_vis_per_iter (int): Maximum images to visualize per iteration.
            Defaults to 2.
        max_images (int): Maximum total images to keep in the output directory.
            Older images will be removed. Defaults to 10.
    """
    
    def __init__(
        self,
        interval: int = 5,
        out_dir: str = '/home/mila/h/hugo.baudchon/CanopyRS/RSPrompter/debug_vis',
        score_thr: float = 0.05,
        max_vis_per_iter: int = 2,
        max_images: int = 10,
    ):
        self.interval = interval
        self.out_dir = out_dir
        self.score_thr = score_thr
        self.max_vis_per_iter = max_vis_per_iter
        self.max_images = max_images
        self._iter_count = 0
        
        # Create output directory
        os.makedirs(out_dir, exist_ok=True)
        
    def after_train_iter(
        self,
        runner: Runner,
        batch_idx: int,
        data_batch: dict,
        outputs: Dict[str, Any],
    ) -> None:
        """Run after each training iteration."""
        self._iter_count += 1
        
        if self._iter_count % self.interval != 0:
            return
            
        if not is_main_process():
            return
            
        # Run prediction and visualization
        self._visualize_predictions(runner, data_batch)
        
    def _visualize_predictions(self, runner: Runner, data_batch: dict) -> None:
        """Run model prediction and visualize results."""
        model = runner.model
        
        # Set model to eval mode temporarily
        was_training = model.training
        model.eval()
        
        try:
            with torch.no_grad():
                # Get inputs and data samples
                inputs = data_batch.get('inputs', None)
                data_samples = data_batch.get('data_samples', None)
                
                if inputs is None or data_samples is None:
                    print(f"[DEBUG] iter={self._iter_count}: data_batch keys = {data_batch.keys()}")
                    return
                
                print(f"\n{'='*60}")
                print(f"[DEBUG PREDICTION] Iteration {self._iter_count}")
                print(f"{'='*60}")
                
                # Print input info
                if isinstance(inputs, torch.Tensor):
                    print(f"[DEBUG] Input tensor shape: {inputs.shape}")
                    print(f"[DEBUG] Input value range: [{inputs.min():.3f}, {inputs.max():.3f}]")
                elif isinstance(inputs, (list, tuple)):
                    print(f"[DEBUG] Number of input images: {len(inputs)}")
                    if len(inputs) > 0 and isinstance(inputs[0], torch.Tensor):
                        print(f"[DEBUG] First input shape: {inputs[0].shape}")
                
                # Print GT info
                for i, ds in enumerate(data_samples[:self.max_vis_per_iter]):
                    if hasattr(ds, 'gt_instances'):
                        gt = ds.gt_instances
                        print(f"[DEBUG] Sample {i} GT instances:")
                        print(f"        - num_instances: {len(gt)}")
                        # Print metadata that affects mask size
                        print(f"[DEBUG] Sample {i} metadata:")
                        print(f"        - ori_shape: {ds.metainfo.get('ori_shape', 'NOT SET')}")
                        print(f"        - img_shape: {ds.metainfo.get('img_shape', 'NOT SET')}")
                        print(f"        - batch_input_shape: {ds.metainfo.get('batch_input_shape', 'NOT SET')}")
                        print(f"        - scale_factor: {ds.metainfo.get('scale_factor', 'NOT SET')}")
                        if hasattr(gt, 'bboxes') and gt.bboxes is not None:
                            # Handle HorizontalBoxes or tensor
                            if hasattr(gt.bboxes, 'tensor'):
                                bboxes_tensor = gt.bboxes.tensor
                            else:
                                bboxes_tensor = gt.bboxes
                            print(f"        - bboxes shape: {bboxes_tensor.shape}")
                            if len(bboxes_tensor) > 0:
                                print(f"        - bbox example: {bboxes_tensor[0].tolist()}")
                        if hasattr(gt, 'masks') and gt.masks is not None:
                            print(f"        - masks type: {type(gt.masks)}")
                            if hasattr(gt.masks, 'masks'):
                                print(f"        - masks array shape: {gt.masks.masks.shape if hasattr(gt.masks.masks, 'shape') else 'N/A'}")
                        if hasattr(gt, 'labels') and gt.labels is not None:
                            print(f"        - labels: {gt.labels.tolist()[:10]}{'...' if len(gt.labels) > 10 else ''}")
                
                # Run prediction
                # Handle DataParallel/DistributedDataParallel
                if hasattr(model, 'module'):
                    predict_model = model.module
                else:
                    predict_model = model
                
                # Stack inputs if needed
                if isinstance(inputs, (list, tuple)):
                    inputs = torch.stack(inputs)
                
                # Move inputs to the same device as the model
                device = next(predict_model.parameters()).device
                inputs = inputs.to(device)
                
                # Make a copy of data_samples for prediction
                import copy
                pred_data_samples = copy.deepcopy(data_samples)
                
                # Ensure required metadata is present for prediction
                for ds in pred_data_samples:
                    # Get current image shape
                    if 'img_shape' in ds.metainfo:
                        h, w = ds.metainfo['img_shape']
                    else:
                        h, w = (1024, 1024)
                    
                    # Set batch_input_shape to current image size
                    ds.set_metainfo({'batch_input_shape': (h, w)})
                    
                    # Compute scale_factor from ori_shape if not set
                    if 'scale_factor' not in ds.metainfo:
                        if 'ori_shape' in ds.metainfo:
                            ori_h, ori_w = ds.metainfo['ori_shape']
                            scale_h = h / ori_h
                            scale_w = w / ori_w
                        else:
                            scale_h = scale_w = 1.0
                        ds.set_metainfo({'scale_factor': (scale_w, scale_h)})
                
                # Run forward prediction
                results = predict_model.predict(inputs, pred_data_samples, rescale=True)
                
                print(f"\n[DEBUG] Prediction results:")
                for i, result in enumerate(results[:self.max_vis_per_iter]):
                    if hasattr(result, 'pred_instances'):
                        pred = result.pred_instances
                        print(f"[DEBUG] Sample {i} predictions:")
                        print(f"        - num_predictions: {len(pred)}")
                        
                        if hasattr(pred, 'scores') and pred.scores is not None and len(pred.scores) > 0:
                            scores = pred.scores.cpu().numpy()
                            print(f"        - score range: [{scores.min():.4f}, {scores.max():.4f}]")
                            print(f"        - score distribution: mean={scores.mean():.4f}, std={scores.std():.4f}")
                            print(f"        - top 5 scores: {sorted(scores, reverse=True)[:5]}")
                            print(f"        - num scores > {self.score_thr}: {(scores > self.score_thr).sum()}")
                        else:
                            print(f"        - NO SCORES!")
                        
                        if hasattr(pred, 'bboxes') and pred.bboxes is not None and len(pred.bboxes) > 0:
                            # Handle HorizontalBoxes or tensor
                            if hasattr(pred.bboxes, 'tensor'):
                                bboxes = pred.bboxes.tensor.cpu().numpy()
                            else:
                                bboxes = pred.bboxes.cpu().numpy()
                            print(f"        - bboxes shape: {bboxes.shape}")
                            print(f"        - bbox range: x=[{bboxes[:, 0].min():.1f}, {bboxes[:, 2].max():.1f}], y=[{bboxes[:, 1].min():.1f}, {bboxes[:, 3].max():.1f}]")
                            # Check for invalid bboxes
                            widths = bboxes[:, 2] - bboxes[:, 0]
                            heights = bboxes[:, 3] - bboxes[:, 1]
                            print(f"        - bbox sizes: w=[{widths.min():.1f}, {widths.max():.1f}], h=[{heights.min():.1f}, {heights.max():.1f}]")
                            if (widths <= 0).any() or (heights <= 0).any():
                                print(f"        - WARNING: {(widths <= 0).sum() + (heights <= 0).sum()} invalid bboxes!")
                        else:
                            print(f"        - NO BBOXES!")
                        
                        if hasattr(pred, 'masks') and pred.masks is not None and len(pred.masks) > 0:
                            masks = pred.masks
                            if isinstance(masks, torch.Tensor):
                                masks_np = masks.cpu().numpy()
                            else:
                                masks_np = masks
                            print(f"        - masks shape: {masks_np.shape}")
                            print(f"        - mask value range: [{masks_np.min()}, {masks_np.max()}]")
                            print(f"        - masks with any True: {(masks_np.sum(axis=(1,2)) > 0).sum()}/{len(masks_np)}")
                        else:
                            print(f"        - NO MASKS!")
                        
                        if hasattr(pred, 'labels') and pred.labels is not None and len(pred.labels) > 0:
                            labels = pred.labels.cpu().numpy()
                            print(f"        - labels: {np.unique(labels, return_counts=True)}")
                    else:
                        print(f"[DEBUG] Sample {i}: NO pred_instances attribute!")
                
                # Visualize and save
                self._save_visualization(inputs, data_samples, results)
                
        except Exception as e:
            print(f"[DEBUG] Error during prediction visualization: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Restore training mode
            if was_training:
                model.train()
    
    def _save_visualization(
        self, 
        inputs: torch.Tensor, 
        data_samples: list,
        results: list,
    ) -> None:
        """Save visualization images."""
        try:
            # Denormalize inputs for visualization
            # Using ImageNet normalization values from config
            mean = np.array([0.485 * 255, 0.456 * 255, 0.406 * 255])
            std = np.array([0.229 * 255, 0.224 * 255, 0.225 * 255])
            
            for i in range(min(len(results), self.max_vis_per_iter)):
                # Get image
                if isinstance(inputs, torch.Tensor):
                    img = inputs[i].cpu().numpy()
                else:
                    img = inputs[i].cpu().numpy() if isinstance(inputs[i], torch.Tensor) else inputs[i]
                
                # CHW -> HWC
                if img.shape[0] == 3:
                    img = img.transpose(1, 2, 0)
                
                # Denormalize
                img = img * std + mean
                img = np.clip(img, 0, 255).astype(np.uint8)
                
                # Convert RGB to BGR for OpenCV
                img_vis = img[:, :, ::-1].copy()
                
                # Get GT
                gt_img = img_vis.copy()
                if hasattr(data_samples[i], 'gt_instances'):
                    gt = data_samples[i].gt_instances
                    if hasattr(gt, 'bboxes') and gt.bboxes is not None:
                        # Handle HorizontalBoxes or tensor
                        if hasattr(gt.bboxes, 'tensor'):
                            bboxes = gt.bboxes.tensor.cpu().numpy()
                        elif isinstance(gt.bboxes, torch.Tensor):
                            bboxes = gt.bboxes.cpu().numpy()
                        else:
                            bboxes = gt.bboxes
                        for bbox in bboxes:
                            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
                            cv2.rectangle(gt_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    if hasattr(gt, 'masks') and gt.masks is not None:
                        try:
                            if hasattr(gt.masks, 'masks'):
                                masks = gt.masks.masks
                            elif hasattr(gt.masks, 'to_ndarray'):
                                masks = gt.masks.to_ndarray()
                            else:
                                masks = np.array(gt.masks)
                            
                            # Create overlay
                            overlay = gt_img.copy()
                            for mask in masks:
                                if isinstance(mask, torch.Tensor):
                                    mask = mask.cpu().numpy()
                                mask = mask.astype(bool)
                                if mask.shape != gt_img.shape[:2]:
                                    # Resize mask to match image
                                    mask = cv2.resize(mask.astype(np.uint8), (gt_img.shape[1], gt_img.shape[0])) > 0
                                overlay[mask] = [0, 255, 0]
                            gt_img = cv2.addWeighted(gt_img, 0.7, overlay, 0.3, 0)
                        except Exception as e:
                            print(f"[DEBUG] Error drawing GT masks: {e}")
                
                # Get predictions
                pred_img = img_vis.copy()
                result = results[i]
                if hasattr(result, 'pred_instances'):
                    pred = result.pred_instances
                    
                    # Filter by score
                    if hasattr(pred, 'scores') and len(pred.scores) > 0:
                        scores = pred.scores.cpu().numpy()
                        keep = scores > self.score_thr
                        
                        if hasattr(pred, 'bboxes') and pred.bboxes is not None:
                            # Handle HorizontalBoxes or tensor
                            if hasattr(pred.bboxes, 'tensor'):
                                bboxes = pred.bboxes.tensor.cpu().numpy()
                            else:
                                bboxes = pred.bboxes.cpu().numpy()
                            for j, (bbox, score) in enumerate(zip(bboxes, scores)):
                                if score > self.score_thr:
                                    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
                                    cv2.rectangle(pred_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                    cv2.putText(pred_img, f'{score:.2f}', (x1, y1-5), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        
                        if hasattr(pred, 'masks') and pred.masks is not None and len(pred.masks) > 0:
                            try:
                                masks = pred.masks
                                if isinstance(masks, torch.Tensor):
                                    masks = masks.cpu().numpy()
                                
                                overlay = pred_img.copy()
                                for j, mask in enumerate(masks):
                                    if scores[j] > self.score_thr:
                                        if isinstance(mask, torch.Tensor):
                                            mask = mask.cpu().numpy()
                                        mask = mask.astype(bool)
                                        if mask.shape != pred_img.shape[:2]:
                                            mask = cv2.resize(mask.astype(np.uint8), (pred_img.shape[1], pred_img.shape[0])) > 0
                                        # Use different colors for different instances
                                        color = [(255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)][j % 5]
                                        overlay[mask] = color
                                pred_img = cv2.addWeighted(pred_img, 0.7, overlay, 0.3, 0)
                            except Exception as e:
                                print(f"[DEBUG] Error drawing pred masks: {e}")
                
                # Create side-by-side comparison
                # Add titles
                cv2.putText(gt_img, 'GT', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(pred_img, f'Pred (thr={self.score_thr})', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Combine images
                combined = np.hstack([gt_img, pred_img])
                
                # Save
                out_path = osp.join(self.out_dir, f'iter_{self._iter_count:06d}_sample_{i}.jpg')
                cv2.imwrite(out_path, combined)
                print(f"[DEBUG] Saved visualization to {out_path}")

            # Clean up old images if we exceed max_images
            self._cleanup_old_images()

        except Exception as e:
            print(f"[DEBUG] Error saving visualization: {e}")
            import traceback
            traceback.print_exc()
    
    def _cleanup_old_images(self) -> None:
        """Remove old visualization images if we exceed max_images."""
        try:
            # Get all image files in the directory
            import glob
            image_files = glob.glob(osp.join(self.out_dir, 'iter_*.jpg'))
            
            # Sort by modification time (oldest first)
            image_files.sort(key=lambda x: os.path.getmtime(x))
            
            # Remove oldest files if we exceed max_images
            while len(image_files) > self.max_images:
                oldest_file = image_files.pop(0)
                try:
                    os.remove(oldest_file)
                    print(f"[DEBUG] Removed old visualization: {oldest_file}")
                except Exception as e:
                    print(f"[DEBUG] Error removing {oldest_file}: {e}")
        except Exception as e:
            print(f"[DEBUG] Error during cleanup: {e}")
