N_POINTS = 1
backend_args = None
custom_hooks = [
    dict(type='MonkeyPatchHook'),
    dict(
        check_finite=True,
        min_delta=0.001,
        monitor='coco/segm_mAP',
        patience=8,
        rule='greater',
        strict=True,
        type='EarlyStoppingHook'),
]
custom_imports = dict(
    allow_failed_imports=False,
    imports=[
        'mmpretrain.models',
        'endosam.datasets.transforms.custom_pipeline',
        'endosam.datasets.transforms.point_formatting',
        'endosam.visualization.point_visualization',
        'endosam.models.detectors.SAM',
        'endosam.models.backbones.vit_sam',
        'endosam.models.backbones.MED_SA',
        'endosam.models.dense_heads.sam_mask_decoder',
        'endosam.models.dense_heads.sam_mask_class_decoder',
        'endosam.datasets.evaluation.LabelMetric',
        'endosam.models.utils.sam_layers',
        'endosam.models.task_modules.assigners.SAMassigner',
        'endosam.models.task_modules.prior_generators.prompt_encoder',
        'endosam.models.task_modules.prior_generators.label_encoder',
        'endosam.hooks.MonkeyPatchHook',
        'endosam.hooks.FreezeHook',
        'endosam.hooks.ValLossHook',
    ])
data_preprocessor = dict(
    bgr_to_rgb=True,
    mean=[
        123.675,
        116.28,
        103.53,
    ],
    pad_size_divisor=1024,
    std=[
        58.395,
        57.12,
        57.375,
    ],
    type='DetDataPreprocessor')
data_root = 'UltraSAM_DATA/UltraSAM'
dataset_type = 'CocoDataset'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=True,
        interval=1,
        max_keep_ckpts=3,
        rule='greater',
        save_best='coco/segm_mAP',
        save_last=True,
        save_optimizer=False,
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(draw=False, type='DetVisualizationHook'))
default_scope = 'mmdet'
dummy_metainfo = dict(classes=('object', ))
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='gloo'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
experiment_name = 'ultrasam_train_20261114_002234_145465_e92fe159'
file_client_args = dict(backend='disk')
launcher = 'none'
load_from = '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/models/ultrasam/UltraSam.pth'
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
model = dict(
    backbone=dict(
        arch='base',
        img_size=1024,
        out_channels=256,
        patch_size=16,
        type='mmpretrain.ViTSAM',
        use_abs_pos=True,
        use_rel_pos=True,
        window_size=14),
    bbox_head=dict(type='SAMHead'),
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_size_divisor=1024,
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='mmdet.DetDataPreprocessor'),
    decoder=dict(
        layer_cfg=dict(
            embedding_dim=256,
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=2048, ffn_drop=0.1),
            num_heads=8),
        num_layers=2),
    prompt_encoder=dict(
        label_encoder=dict(embed_dims=256, type='LabelEmbedEncoder'),
        type='SAMPaddingGenerator'),
    train_cfg=dict(assigner=dict(type='SAMassigner')),
    type='SAM',
    use_mask_refinement=True)
optim_wrapper = dict(
    accumulative_counts=4,
    clip_grad=dict(max_norm=0.1, norm_type=2),
    optimizer=dict(lr=1e-05, type='AdamW', weight_decay=0.0001),
    type='OptimWrapper')
orig_test_evaluator = dict(
    ann_file=
    'UltraSAM_DATA/UltraSAM/MMOTU_2d/annotations/test.agnostic.MMOTU_2d__coco.json',
    backend_args=None,
    classwise=True,
    format_only=False,
    metric=[
        'bbox',
        'segm',
    ],
    type='CocoMetric')
orig_val_evaluator = dict(
    ann_file='UltraSAM_DATA/UltraSAM/test.agnostic.noSmall.coco.json',
    backend_args=None,
    classwise=True,
    format_only=False,
    metric=[
        'bbox',
        'segm',
    ],
    type='CocoMetric')
param_scheduler = []
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/annotations/test.json',
        backend_args=None,
        data_prefix=dict(img='images/test/'),
        data_root=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/',
        metainfo=dict(classes=('lesion', )),
        pipeline=[
            dict(
                file_client_args=dict(backend='disk'),
                type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                1024,
                1024,
            ), type='FixScaleResize'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(
                get_center_point=True,
                normalize=False,
                number_of_points=[
                    1,
                ],
                test=True,
                type='GetPointFromBox'),
            dict(
                max_jitter=0.0, normalize=False, test=True,
                type='GetPointBox'),
            dict(prompt_probabilities=[
                0.0,
                1.0,
            ], type='GetPromptType'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackPointDetInputs'),
        ],
        test_mode=True,
        type='CocoDataset'),
    drop_last=False,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    ann_file=
    '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/annotations/test.json',
    backend_args=None,
    classwise=True,
    format_only=False,
    metric=[
        'bbox',
        'segm',
    ],
    type='CocoMetric')
test_pipeline = [
    dict(file_client_args=dict(backend='disk'), type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        1024,
        1024,
    ), type='FixScaleResize'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        get_center_point=True,
        normalize=False,
        number_of_points=[
            1,
        ],
        test=True,
        type='GetPointFromBox'),
    dict(max_jitter=0.0, normalize=False, test=True, type='GetPointBox'),
    dict(prompt_probabilities=[
        0.0,
        1.0,
    ], type='GetPromptType'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='PackPointDetInputs'),
]
train_cfg = dict(
    max_epochs=35, type='EpochBasedTrainLoop', val_begin=1, val_interval=1)
train_dataloader = dict(
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    batch_size=1,
    dataset=dict(
        ann_file=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/annotations/train.json',
        backend_args=None,
        data_prefix=dict(img='images/train/'),
        data_root=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/',
        filter_cfg=dict(filter_empty_gt=True),
        metainfo=dict(classes=('lesion', )),
        pipeline=[
            dict(
                file_client_args=dict(backend='disk'),
                type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(prob=0.5, type='RandomFlip'),
            dict(keep_ratio=True, scale=(
                1024,
                1024,
            ), type='FixScaleResize'),
            dict(
                normalize=False,
                number_of_points=[
                    1,
                ],
                test=False,
                type='GetPointFromMask'),
            dict(normalize=False, test=False, type='GetPointBox'),
            dict(prompt_probabilities=[
                0.0,
                1.0,
            ], type='GetPromptType'),
            dict(type='PackPointDetInputs'),
        ],
        type='CocoDataset'),
    num_workers=0,
    persistent_workers=False,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(file_client_args=dict(backend='disk'), type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(prob=0.5, type='RandomFlip'),
    dict(keep_ratio=True, scale=(
        1024,
        1024,
    ), type='FixScaleResize'),
    dict(
        normalize=False,
        number_of_points=[
            1,
        ],
        test=False,
        type='GetPointFromMask'),
    dict(normalize=False, test=False, type='GetPointBox'),
    dict(prompt_probabilities=[
        0.5,
        0.5,
    ], type='GetPromptType'),
    dict(type='PackPointDetInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/annotations/val.json',
        backend_args=None,
        data_prefix=dict(img='images/val/'),
        data_root=
        '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/',
        metainfo=dict(classes=('lesion', )),
        pipeline=[
            dict(
                file_client_args=dict(backend='disk'),
                type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                1024,
                1024,
            ), type='FixScaleResize'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(
                get_center_point=True,
                normalize=False,
                number_of_points=[
                    1,
                ],
                test=True,
                type='GetPointFromBox'),
            dict(
                max_jitter=0.0, normalize=False, test=True,
                type='GetPointBox'),
            dict(prompt_probabilities=[
                0.0,
                1.0,
            ], type='GetPromptType'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackPointDetInputs'),
        ],
        test_mode=True,
        type='CocoDataset'),
    drop_last=False,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    ann_file=
    '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/coco/annotations/val.json',
    backend_args=None,
    classwise=True,
    format_only=False,
    metric=[
        'bbox',
        'segm',
    ],
    type='CocoMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
]
visualizer = dict(
    name='ultrasam_train_20261114_002234_145465_e92fe159',
    type='PointVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend'),
    ])
work_dir = '/Users/mengtautsai/Documents/GitHub/CSCI5526-Final_Project/foundation_fine_tuned/results/segmentation/ultrasam/runs/20261114_002234_145465'
