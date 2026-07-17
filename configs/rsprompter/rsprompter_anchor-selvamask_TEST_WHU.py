_base_ = ['_base_/rsprompter_anchor_selvamask.py']

from mmengine.config import read_base

work_dir = '/home/mila/h/hugo.baudchon/scratch/training/segmenter_rsprompter/rsprompter_anchor-selvamask'

# Override custom_imports to include the debug hook
custom_imports = dict(imports=['mmdet.rsprompter', 'mmdet.rsprompter.selvamask_augmentations', 'mmdet.engine.hooks'], allow_failed_imports=False)

# Use batch_augments to pad to 1024x1024 (matches base config)
crop_size = (1024, 1024)
data_preprocessor = dict(
    type='DetDataPreprocessor',
    mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
    std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
    bgr_to_rgb=True,
    pad_mask=True,
    pad_size_divisor=32,
    batch_augments=[
        dict(
            type='BatchFixedSizePad',
            size=crop_size,
            img_pad_value=0,
            pad_mask=True,
            mask_pad_value=0,
            pad_seg=False)
    ]
)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=5),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3, save_best='coco/segm_mAP', rule='greater', save_last=False),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    # visualization=dict(type='DetVisualizationHook', draw=True, interval=5, score_thr=0.05, test_out_dir='vis_data')
)

# Add custom hook for debugging predictions
custom_hooks = [
    # dict(
    #     type='DebugPredictionHook',
    #     interval=5,  # Every 5 iterations
    #     out_dir='/home/mila/h/hugo.baudchon/CanopyRS/RSPrompter/debug_vis',
    #     score_thr=0.05,
    #     max_vis_per_iter=2,
    # )
]

vis_backends = [dict(type='LocalVisBackend'),
                dict(type='WandbVisBackend', init_kwargs=dict(project='rsprompter-whu', group='rsprompter-anchor', name='rsprompter-anchor-whu'))
                ]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')

num_classes = 1
prompt_shape = (70, 5)  # (per img pointset, per pointset point)

#### should be changed when using different pretrain model

hf_sam_pretrain_name = "/home/mila/h/hugo.baudchon/scratch/models/rsprompter/sam_cache/sam_vit_base"
# huggingface model name, e.g. facebook/sam-vit-base
# or local repo path, e.g. work_dirs/sam_cache/sam_vit_base
hf_sam_pretrain_ckpt_path = "/home/mila/h/hugo.baudchon/scratch/models/rsprompter/sam_cache/sam_vit_base/pytorch_model.bin"
# # sam large model
# hf_sam_pretrain_name = "facebook/sam-vit-large"
# hf_sam_pretrain_ckpt_path = "~/.cache//huggingface/hub/models--facebook--sam-vit-large/snapshots/70009d56dac23ebb3265377257158b1d6ed4c802/pytorch_model.bin"
# # sam huge model
# hf_sam_pretrain_name = "facebook/sam-vit-huge"
# hf_sam_pretrain_ckpt_path = "~/.cache/huggingface/hub/models--facebook--sam-vit-huge/snapshots/89080d6dcd9a900ebd712b13ff83ecf6f072e798/pytorch_model.bin"

model = dict(
    decoder_freeze=False,
    # decoder_freeze=True,                                    # TODO reverse this to False!!!!!!
    shared_image_embedding=dict(
        hf_pretrain_name=hf_sam_pretrain_name,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=hf_sam_pretrain_ckpt_path,
            ),
    ),
    backbone=dict(
        hf_pretrain_name=hf_sam_pretrain_name,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=hf_sam_pretrain_ckpt_path, 
        )
    ),
    neck=dict(
        feature_aggregator=dict(
            in_channels=hf_sam_pretrain_name,
            hidden_channels=32,
            select_layers=range(1, 13, 2),  #### should be changed when using different pretrain model, base: range(1, 13, 2), large: range(1, 25, 2), huge: range(1, 33, 2)
        ),
    ),
    roi_head=dict(
        bbox_head=dict(
            num_classes=num_classes,
        ),
        mask_head=dict(
            mask_decoder=dict(
                hf_pretrain_name=hf_sam_pretrain_name,
                init_cfg=dict(
                    type='Pretrained',
                    checkpoint=hf_sam_pretrain_ckpt_path, 
                )
            ),
            per_pointset_point=prompt_shape[1],
            with_sincos=True,
        ),
    ),
)


# transforms

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, to_float32=True),
    
    # 1. Revert LoadAnnotations (remove mask2bitmap)
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),

    # 2. Add this helper to convert Polygons -> Bitmaps
    # dict(type='Poly2Bitmap'), 

    # 3. Now Albu will receive Bitmaps and work correctly
    # dict(
    #     type='Albu',
    #     transforms=[
    #         dict(type='Rotate', limit=30, p=0.5, border_mode=0, value=0),
    #         dict(type='RandomBrightnessContrast', brightness_limit=0.2, contrast_limit=0, p=0.5),
    #         dict(type='RandomBrightnessContrast', brightness_limit=0, contrast_limit=0.2, p=0.5),
    #         dict(type='HueSaturationValue', hue_shift_limit=0, sat_shift_limit=30, val_shift_limit=0, p=0.5),
    #         dict(type='HueSaturationValue', hue_shift_limit=10, sat_shift_limit=0, val_shift_limit=0, p=0.3),
    #     ],
    #     bbox_params=dict(
    #         type='BboxParams',
    #         format='pascal_voc',
    #         label_fields=['gt_bboxes_labels'],
    #         min_visibility=0.0,
    #         filter_lost_elements=True
    #     ),
    #     keymap={'img': 'image', 'gt_masks': 'masks', 'gt_bboxes': 'bboxes'},
    #     skip_img_without_anno=False
    # ),

    # ... The rest of your pipeline (ConditionalResize, etc.) ...
    # dict(type='ConditionalResize', min_size=2000),
    # dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    # dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='RandomSquareCrop', min_side=333, max_side=666, allow_negative_crop=True),
    # dict(type='DeterministicResizeWithinRange', min_size=1024, max_size=1024),                      # TODO set max size at 1024 instead of 1777 as SAM only accepts 1024x1024 it seems!!!
    
    
    # Resize to fit within [1024, 1024] keeping aspect ratio (matches base config approach)
    # This ensures all objects are preserved (unlike RandomCrop which removes them)


    # dict(type='RandomSquareCrop', min_side=666, max_side=666, allow_negative_crop=True),            # TODO this is just 666x666 crop to debug the collapse!!

    dict(type='DeterministicResizeWithinRange', min_size=1024, max_size=1024),
    
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-5, 1e-5), by_mask=True),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, to_float32=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='DeterministicResizeWithinRange', min_size=1024, max_size=1024),
    dict(type='PackDetInputs'),
]

# =========================
# Dataset part (UPDATED)
# =========================
import os
# dataset_type = 'CocoDataset'

# #### should be changed align with your code root and data root
# # Use environment variable if set (for SLURM local node storage), otherwise use scratch
# _default_data_root = '/home/mila/h/hugo.baudchon/scratch/data/extracted_segm_pp/selvamask'
# data_root = os.environ.get('RSPROMPTER_DATA_ROOT', _default_data_root)

batch_size_per_gpu = int(os.environ.get('RSPROMPTER_BATCH_SIZE', 2))
num_workers = int(os.environ.get('RSPROMPTER_NUM_WORKERS', 6))
persistent_workers = True

# sites = [
#     '20240131_zf2block4_ms_m3m_rgb',
#     '20240613_tbsnewsite2_m3e_rgb',                   # TODO re-add when debugged ready
#     '20241122_bcifairchildn_m3m_rgb',
# ]

# CLASSES = ('tree',)

# def make_site_ds(site: str, split: str, pipeline):
#     # Assumes:
#     #   - images under: <site>/tiles/<split>/
#     #   - COCO json in: <site>/<...>_{split}.json (adjust the filename below if needed)
#     ann_file = f'{data_root}/{site}/{site}_coco_gr0p045_{split}.json'

#     return dict(
#         type=dataset_type,
#         data_root=f'{data_root}/{site}',
#         ann_file=ann_file,
#         data_prefix=dict(img=f'tiles/{split}'),
#         metainfo=dict(classes=CLASSES),
#         pipeline=pipeline,
#         test_mode=(split != 'train'), 
#     )

train_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        pipeline=test_pipeline,
    )
)
# =========================
# End dataset part (UPDATED)
# =========================


dataset_type = 'WHUInsSegDataset'

#### should be changed align with your code root and data root
code_root = '/home/mila/h/hugo.baudchon/scratch/data/rsprompter_whu/raw'
data_root = '/home/mila/h/hugo.baudchon/scratch/data/rsprompter_whu/raw'

batch_size_per_gpu = 2
num_workers = 8
persistent_workers = True
train_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=code_root + '/annotations/WHU_building_train.json',
        data_prefix=dict(img='imgs/train/image'),
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=code_root + '/annotations/WHU_building_test.json',
        data_prefix=dict(img='imgs/test/image'),
        pipeline=test_pipeline,
    )
)


find_unused_parameters = True

test_dataloader = val_dataloader
resume = False
load_from = None

base_lr = 0.0001
max_epochs = 200
# train_cfg = dict(max_epochs=max_epochs, val_interval=1)
train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters=100000, val_interval=500)

param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=50),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.001,
        begin=1,
        end=max_epochs,
        T_max=max_epochs,
        by_epoch=True
    )
]

#### AMP training config
runner_type = 'Runner'
optim_wrapper = dict(
    type='AmpOptimWrapper',
    dtype='float16',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=0.05)
)

#### DeepSpeed training config
# runner_type = 'FlexibleRunner'
# strategy = dict(
#     type='DeepSpeedStrategy',
#     fp16=dict(
#         enabled=True,
#         auto_cast=False,
#         fp16_master_weights_and_grads=False,
#         loss_scale=0,
#         loss_scale_window=500,
#         hysteresis=2,
#         min_loss_scale=1,
#         initial_scale_power=15,
#     ),
#     inputs_to_half=['inputs'],
#     zero_optimization=dict(
#         stage=2,
#         allgather_partitions=True,
#         allgather_bucket_size=2e8,
#         reduce_scatter=True,
#         reduce_bucket_size='auto',
#         overlap_comm=True,
#         contiguous_gradients=True,
#     ),
# )
# optim_wrapper = dict(
#     type='DeepSpeedOptimWrapper',
#     optimizer=dict(
#         type='AdamW',
#         lr=base_lr,
#         weight_decay=0.05
#     )
# )
