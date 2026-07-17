_base_ = ['_base_/rsprompter_query.py']

work_dir = '/home/mila/h/hugo.baudchon/scratch/training/segmenter_rsprompter/rsprompter_query-selvamask'

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=5),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=4, save_best='coco/bbox_mAP', rule='greater', save_last=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    # visualization=dict(type='DetVisualizationHook', draw=True, interval=1, test_out_dir='vis_data')
)

vis_backends = [dict(type='LocalVisBackend'),
                dict(type='WandbVisBackend', init_kwargs=dict(project='rsprompter-whu', group='rsprompter-query', name='rsprompter-query-whu'))
                ]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')

num_classes = 1
prompt_shape = (100, 5)  # (per img pointset, per pointset point)

#### should be changed when using different pretrain model

hf_sam_pretrain_name = "facebook/sam-vit-base"                                   # TODO: use base, large or huge??
# huggingface model name, e.g. facebook/sam-vit-base
# or local repo path, e.g. work_dirs/sam_cache/sam_vit_base
hf_sam_pretrain_ckpt_path = "/home/mila/h/hugo.baudchon/scratch/models/sam-vit-base/pytorch_model.bin"
# # sam large model
# hf_sam_pretrain_name = "facebook/sam-vit-large"
# hf_sam_pretrain_ckpt_path = "~/.cache//huggingface/hub/models--facebook--sam-vit-large/snapshots/70009d56dac23ebb3265377257158b1d6ed4c802/pytorch_model.bin"
# # sam huge model
# hf_sam_pretrain_name = "facebook/sam-vit-huge"
# hf_sam_pretrain_ckpt_path = "~/.cache/huggingface/hub/models--facebook--sam-vit-huge/snapshots/89080d6dcd9a900ebd712b13ff83ecf6f072e798/pytorch_model.bin"

model = dict(
    decoder_freeze=False,
    shared_image_embedding=dict(
        hf_pretrain_name=hf_sam_pretrain_name,
        init_cfg=dict(type='Pretrained', checkpoint=hf_sam_pretrain_ckpt_path),
    ),
    backbone=dict(
        hf_pretrain_name=hf_sam_pretrain_name,
        init_cfg=dict(type='Pretrained', checkpoint=hf_sam_pretrain_ckpt_path)),
    neck=dict(
        feature_aggregator=dict(
            in_channels=hf_sam_pretrain_name,
            hidden_channels=32,
            select_layers=range(1, 13, 2),  #### should be changed when using different pretrain model, base: range(1, 13, 2), large: range(1, 25, 2), huge: range(1, 33, 2)
        ),
    ),
    panoptic_head=dict(
        decoder_plus=True,
        mask_decoder=dict(
            hf_pretrain_name=hf_sam_pretrain_name,
            init_cfg=dict(type='Pretrained', checkpoint=hf_sam_pretrain_ckpt_path)
        ),
        per_pointset_point=prompt_shape[1],
        with_sincos=True,
        num_things_classes=num_classes,
        num_queries=prompt_shape[0],
        loss_cls=dict(
            class_weight=[1.0] * num_classes + [0.1])
    ),
    panoptic_fusion_head=dict(
        num_things_classes=num_classes
    ),
    test_cfg=dict(
        max_per_image=prompt_shape[0],
    )
)

# transforms

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, to_float32=False),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),

    # Conditional resize if min side < 2000
    dict(type='ConditionalResize', min_size=2000),

    # Flips
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),

    # Rotation ±30° with prob 0.5
    dict(type='RandomRotationMMDet', max_degree=30.0, prob=0.5),

    # Color jitter (independent)
    dict(
        type='RandomColorJitterWithProbs',
        brightness=0.2, brightness_prob=0.5,
        contrast=0.2, contrast_prob=0.5,
        saturation=0.2, saturation_prob=0.5,
        hue=10, hue_prob=0.3
    ),

    # Random square crop
    dict(type='RandomSquareCrop', min_side=666, max_side=2666, allow_negative_crop=True),

    # Resize shortest edge ∈ [1024, 1777], respecting max size
    dict(type='DeterministicResizeWithinRange', min_size=1024, max_size=1777),

    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-5, 1e-5), by_mask=True),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, to_float32=False),

    # If you are evaluating with GT, keep this (and it MUST be before resize)
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),

    # deterministic resize: shortest>=1024, longest<=1777
    dict(type='DeterministicResizeWithinRange', min_size=1024, max_size=1777),

    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')
    ),
]

# =========================
# Dataset part (UPDATED)
# =========================
dataset_type = 'CocoDataset'

#### should be changed align with your code root and data root
code_root = '/home/mila/h/hugo.baudchon/scratch/data/extracted_segm_pp/selvamask'
data_root = '/home/mila/h/hugo.baudchon/scratch/data/extracted_segm_pp/selvamask'

batch_size_per_gpu = 1
num_workers = 8
persistent_workers = True

sites = [
    '20240131_zf2block4_ms_m3m_rgb',
    '20240613_tbsnewsite2_m3e_rgb',
    '20241122_bcifairchildn_m3m_rgb',
]

def make_site_ds(site: str, split: str, pipeline):
    # Assumes:
    #   - images under: <site>/tiles/<split>/
    #   - COCO json in: <site>/<...>_{split}.json (adjust the filename below if needed)
    ann_file = f'{data_root}/{site}/{site}_coco_gr0p045_{split}.json'

    return dict(
        type=dataset_type,
        data_root=f'{data_root}/{site}',
        ann_file=ann_file,
        data_prefix=dict(img=f'tiles/{split}'),
        pipeline=pipeline,
        test_mode=(split != 'train'), 
    )

train_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        _delete_=True,          # added this line to override base config so that the ConcatDataset works
        type='ConcatDataset',
        datasets=[make_site_ds(s, 'train', train_pipeline) for s in sites],
    )
)

val_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        _delete_=True,          # added this line to override base config so that the ConcatDataset works
        type='ConcatDataset',
        datasets=[make_site_ds(s, 'valid', test_pipeline) for s in sites],
    )
)

test_dataloader = dict(
    batch_size=batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    dataset=dict(
        _delete_=True,          # added this line to override base config so that the ConcatDataset works
        type='ConcatDataset',
        datasets=[make_site_ds(s, 'test', test_pipeline) for s in sites],
    )
)
# =========================
# End dataset part (UPDATED)
# =========================

test_dataloader = val_dataloader
resume = False
load_from = None

base_lr = 0.0001
max_epochs = 300

train_cfg = dict(max_epochs=max_epochs)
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

#### DeepSpeed Configs
runner_type = 'FlexibleRunner'
strategy = dict(
    type='DeepSpeedStrategy',
    fp16=dict(
        enabled=True,
        auto_cast=False,
        fp16_master_weights_and_grads=False,
        loss_scale=0,
        loss_scale_window=500,
        hysteresis=2,
        min_loss_scale=1,
        initial_scale_power=15,
    ),
    gradient_clipping=0.1,
    inputs_to_half=['inputs'],
    zero_optimization=dict(
        stage=2,
        allgather_partitions=True,
        allgather_bucket_size=2e8,
        reduce_scatter=True,
        reduce_bucket_size='auto',
        overlap_comm=True,
        contiguous_gradients=True,
    ),
)
optim_wrapper = dict(
    __delete__=True,
    type='DeepSpeedOptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=0.05
    )
)

# #### AMP training config
# runner_type = 'Runner'
# optim_wrapper = dict(
#     type='AmpOptimWrapper',
#     dtype='float16',
#     optimizer=dict(
#         type='AdamW',
#         lr=base_lr,
#         weight_decay=0.05)
# )
