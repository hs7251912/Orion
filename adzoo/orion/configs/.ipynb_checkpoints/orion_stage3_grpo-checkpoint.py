# GRPO (Group Relative Policy Optimization) Configuration for Orion Stage 3
# This config enables reinforcement learning-based trajectory optimization

_base_ = ["../_base_/datasets/nus-3d.py", "../_base_/default_runtime.py"]

backbone_norm_cfg = dict(type='LN', requires_grad=True)

# Point cloud range and basic configs
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
voxel_size = [0.2, 0.2, 8]

img_norm_cfg = dict(
   mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# Map configuration
map_classes = ['Broken','Solid','SolidSolid','Center','TrafficLight','StopSign']
map_fixed_ptsnum_per_gt_line = 11
map_eval_use_same_gt_sample_num_flag = True
map_num_classes = len(map_classes)
past_frames = 2
future_frames = 6
_dim_ = 256
_pos_dim_ = _dim_//2
_ffn_dim_ = _dim_*2

ida_aug_conf = {
        "resize_lim": (0.37, 0.45),
        "final_dim": (320, 640),
        "bot_pct_lim": (0.0, 0.0),
        "rot_lim": (0.0, 0.0),
        "H": 900,
        "W": 1600,
        "rand_flip": False,
    }

# Object name mapping (simplified for GRPO)
NameMapping = {
    # Vehicles
    'vehicle.audi.etron': 'car',
    'vehicle.chevrolet.impala': 'car',
    'vehicle.tesla.model3': 'car',
    # Pedestrians
    'walker.pedestrian.0001': 'pedestrian',
    'walker.pedestrian.0002': 'pedestrian',
    # Traffic signs
    'traffic.stop': 'traffic_sign',
    'traffic.yield': 'traffic_sign',
    'traffic.traffic_light': 'traffic_light',
    # Traffic cones
    'static.prop.constructioncone': 'traffic_cone',
    'static.prop.trafficwarning': 'traffic_cone',
}

class_names = [
    'car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others'
]

eval_cfg = {
    "dist_ths": [0.5, 1.0, 2.0, 4.0],
    "dist_th_tp": 2.0,
    "min_recall": 0.1,
    "min_precision": 0.1,
    "mean_ap_weight": 5,
    "class_names": ['car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian'],
    "tp_metrics": ['trans_err', 'scale_err', 'orient_err', 'vel_err'],
    "err_name_maping": {'trans_err': 'mATE','scale_err': 'mASE','orient_err': 'mAOE','vel_err': 'mAVE','attr_err': 'mAAE'},
    "class_range": {'car':(50,50),'van':(50,50),'truck':(50,50),'bicycle':(40,40),'traffic_sign':(30,30),'traffic_cone':(30,30),'traffic_light':(30,30),'pedestrian':(40,40)}
}

# Training configuration
queue_length = 1
use_memory = True
num_gpus = 1  # Reduced for GRPO training
batch_size = 2  # Reduced batch size due to K trajectory sampling
num_iters_per_epoch = 234769 // (num_gpus * batch_size)
num_epochs = 6
llm_path = '/root/autodl-tmp/OmniDrive/ckpts/pretrain_qformer'
use_gen_token = True  # Enable VAE trajectory generation
use_col_loss = True   # Enable collision loss for rewards
collect_keys = ['lidar2img', 'cam_intrinsic', 'timestamp', 'ego_pose', 'ego_pose_inv', 'command']

# GRPO specific parameters
grpo_num_samples = 6  # K=6 trajectory samples per state
grpo_kl_coeff = 0.05
grpo_normalize_adv = True
grpo_mix_ratio = 0.5  # 50% RL + 50% supervised learning

input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

model = dict(
    type='Orion',
    save_path='./results_grpo/',
    use_grid_mask=True,
    frozen=False,
    use_lora=True,
    tokenizer=llm_path,
    lm_head=llm_path,
    
    # VAE trajectory generation (required for GRPO)
    use_gen_token=True,
    use_diff_decoder=False,  # Use VAE for easier probability computation
    use_mlp_decoder=False,
    use_col_loss=True,
    
    # GRPO specific configuration
    use_grpo=True,
    grpo_num_samples=grpo_num_samples,
    grpo_kl_coeff=grpo_kl_coeff,
    grpo_normalize_adv=grpo_normalize_adv,
    grpo_mix_ratio=grpo_mix_ratio,
    ref_ckpt='./ckpts/models--poleyzdk--Orion/Orion.pth',  # Reference policy checkpoint
    freeze_backbone=True,  # Freeze vision backbone for stable RL training
    
    # Planning losses (reduced weights for mixed training)
    loss_plan_reg=dict(type='L1Loss', loss_weight=1.5),  # Reduced from 3.0
    loss_plan_bound=dict(type='PlanMapBoundLoss', loss_weight=1.5, dis_thresh=1.0),  # Reduced from 3.0
    loss_plan_col=dict(type='PlanCollisionLoss', loss_weight=0.5),  # Reduced from 1.0
    loss_vae_gen=dict(type='ProbabilisticLoss', loss_weight=1.5),  # Reduced from 3.0
    
     # Human driving preference weights (replacing generic rewards)
     grpo_reward_weights=dict(
         safety=4.0,       # 安全性：最高优先级
         comfort=2.0,      # 舒适性：重要
         efficiency=1.5,   # 效率性：适中  
         social=1.0,       # 社会规范：基础
         legality=3.0      # 合法性：很高
     ),
     
     # Use human preference reward calculator
     use_human_preference_rewards=True,
    
    # Vision backbone (frozen for RL)
    img_backbone=dict(
        type='EVAViT',
        img_size=640, 
        patch_size=16,
        window_size=16,
        in_chans=3,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4*2/3,
        window_block_indexes = (
        list(range(0, 2)) + list(range(3, 5)) + list(range(6, 8)) + list(range(9, 11)) + list(range(12, 14)) + list(range(15, 17)) + list(range(18, 20)) + list(range(21, 23))
        ),
        qkv_bias=True,
        drop_path_rate=0.3,
        flash_attn=True,
        with_cp=True, 
        frozen=True,  # Frozen for RL training
    ), 
    
    # Map head
    map_head=dict(
        type='OrionHeadM',
        num_classes=6,
        in_channels=1024,
        out_dims=4096,
        memory_len=600,
        with_mask=True,
        topk_proposals=300,
        num_lane=1800,
        num_lanes_one2one=300,
        k_one2many=5,
        lambda_one2many=1.0,
        num_extra=256,
        n_control=11,
        pc_range=point_cloud_range,
        code_weights = [1.0, 1.0],
        score_threshold=0.2,
        transformer=dict(
            type='PETRTemporalTransformer',
                 input_dimension=256,
                 output_dimension=256,
                 num_layers=6,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_dims=2048,
                 dropout=0.1,
                 with_cp=True,
                 flash_attn=True,),
        train_cfg=dict(
                assigner=dict(
                    type='LaneHungarianAssigner',
                    cls_cost=dict(type='FocalLossCost', weight=1.5),
                    reg_cost=dict(type='LaneL1Cost', weight=0.02),
                    iou_cost=dict(type='IoUCost', weight=0.0))),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.5),
        loss_bbox=dict(type='L1Loss', loss_weight=0.02),
        loss_dir=dict(type='PtsDirCosLoss', loss_weight=0.0)),
        
    # Detection head
    pts_bbox_head=dict(
        type='OrionHead',
        num_classes=9,
        in_channels=1024,
        out_dims=4096,
        num_query=600,
        with_mask=True,
        memory_len=600,
        topk_proposals=300,
        num_propagated=300,
        num_extra=256,
        n_control=11,
        match_with_velo=False,
        pred_traffic_light_state=True,
        use_col_loss=True,
        use_memory=True,
        scalar=10,
        noise_scale=1.0, 
        dn_weight=1.0,
        split=0.75,
        use_pe=False,
        memory_decoder_transformer = dict(
            type='OrionTransformerDecoder',
            num_layers=1,
            embed_dims=_dim_,
            num_heads=8,
            dropout=0.0,
            feedforward_dims=_ffn_dim_,
            with_cp=True,
            flash_attn=True,
            return_intermediate=False),
        motion_transformer_decoder=dict(
            type='OrionTransformerDecoder',
            num_layers=1,
            embed_dims=_dim_,
            num_heads=8,
            dropout=0.0,
            feedforward_dims=_ffn_dim_,
            with_cp=True,
            flash_attn=True,
            return_intermediate=False,
            ),
        code_weights = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        score_threshold=0.2,
        class_agnostic_nms=dict(
            classes=[0, 1, 2, 3, 4, 5, 6, 7, 8], 
            compensate=[0, 0, 0.3, 0, 0, 0, 0, 0.3, 0],
            pre_max_size=1000,
            post_max_size=300,
            nms_thr=0.1,
        ),
        transformer=dict(
            type='PETRTemporalTransformer',
                 input_dimension=256,
                 output_dimension=256,
                 num_layers=6,
                 embed_dims=256,
                 num_heads=8,
                 feedforward_dims=2048,
                 dropout=0.1,
                 with_cp=True,
                 flash_attn=True,
            ),
        bbox_coder=dict(
            type='CustomNMSFreeCoder',
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            num_classes=9), 
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_traffic=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0),
    ),
    
    # Training configuration
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4,
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0.0),
            pc_range=point_cloud_range),))
)

# Dataset configuration
dataset_type = "B2DOrionDataset"
data_root = "data/bench2drive"
info_root = "data/infos"
map_root = "data/bench2drive/maps"
map_file = "data/infos/b2d_map_infos.pkl"

file_client_args = dict(backend="disk")
ann_file_train = info_root + f"/b2d_infos_train.pkl"
ann_file_val = info_root + f"/b2d_infos_val.pkl"
ann_file_test = info_root + f"/b2d_infos_val.pkl"

# Training pipeline
train_pipeline = [
    dict(type="LoadMultiViewImageFromFilesInCeph", to_float32=True),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True,with_light_state=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),
    
    dict(type='LoadAnnoatationVQA', 
        base_desc_path='./data/chat-B2D/train',
        tokenizer=llm_path, 
        max_length=2048, 
        use_gen_token=use_gen_token,
        planning_qa_ratio=0.8,
        mix_qa_training=True,
        ),

    dict(type='ResizeCropFlipRotImage', data_aug_conf = ida_aug_conf, training=True),
    dict(type='ResizeMultiview3D', img_scale=(640, 640), keep_ratio=False, multiscale_mode='value'),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PETRFormatBundle3D", class_names=class_names, collect_keys = collect_keys),
    dict(type='CustomCollect3D',
         keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'ego_his_trajs','input_ids','gt_attr_labels', 'ego_fut_trajs', 'ego_fut_masks','ego_fut_cmd', 'ego_lcf_feat','vlm_labels','can_bus', 'traffic_state_mask', 'traffic_state']+collect_keys),
]

# Test pipeline
test_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),
    
    dict(type='ResizeCropFlipRotImage', data_aug_conf = ida_aug_conf, training=False),
    dict(type='ResizeMultiview3D', img_scale=(640, 640), keep_ratio=False, multiscale_mode='value'),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type='LoadAnnoatationCriticalVQATest', 
         load_type=["critical_qa"],
         tokenizer=llm_path, 
         use_gen_token=use_gen_token,
         max_length=2048,),

    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='PETRFormatBundle3D',
                collect_keys=collect_keys,
                class_names=class_names,
                with_label=False),
            dict(type='CustomCollect3D',
                keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'ego_his_trajs','input_ids','gt_attr_labels', 'ego_fut_trajs', 'ego_fut_masks','ego_fut_cmd', 'ego_lcf_feat','vlm_labels','can_bus','fut_valid_flag']+collect_keys,
                )]
    )
]

# Data configuration
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        seq_mode=True,
        seq_split_num=1,
        data_root=data_root,
        ann_file=ann_file_train,
        pipeline=train_pipeline,
        classes=class_names,
        name_mapping=NameMapping,
        map_root=map_root,
        map_file=map_file,
        modality=input_modality,
        queue_length=queue_length,
        past_frames=past_frames,
        future_frames=future_frames,
        point_cloud_range=point_cloud_range,
        polyline_points_num=map_fixed_ptsnum_per_gt_line,
        box_type_3d='LiDAR',
        ),
    val=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    test=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    shuffler_sampler=dict(
        type="InfiniteGroupEachSampleInBatchSampler",
        seq_split_num=10,
        warmup_split_num=80,
        num_iters_to_seq=num_iters_per_epoch,),
    nonshuffler_sampler=dict(type="DistributedSampler"),
)

# Optimizer configuration (lower learning rate for RL fine-tuning)
optimizer = dict(
    constructor='LearningRateDecayOptimizerConstructor', 
    type='AdamW', 
    lr=2e-5,  # Lower learning rate for RL fine-tuning
    betas=(0.9, 0.999), 
    weight_decay=1e-5,
    paramwise_cfg={
        'decay_rate': 0.9,
        'head_decay_rate': 4.0,
        'lm_head_decay_rate': 0.1,
        'decay_type': 'vit_wise',
        'num_layers': 24,
        # GRPO specific parameter settings
        'grpo_components': {
            'ego_fut_decoder': {'lr_mult': 1.0},      # Full learning rate for trajectory decoder
            'present_distribution': {'lr_mult': 1.0}, # Full learning rate for VAE components
            'future_distribution': {'lr_mult': 1.0},
            'predict_model': {'lr_mult': 1.0},
        }
    }
)

optimizer_config = dict(
    type='Fp16OptimizerHook', 
    loss_scale='dynamic', 
    grad_clip=dict(max_norm=10, norm_type=2)  # Reduced grad norm for RL stability
)

# Learning rate schedule
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-4,  # Higher min lr for RL
)

# Evaluation and training schedule
evaluation = dict(interval=num_iters_per_epoch, pipeline=test_pipeline)  # Evaluate every epoch
find_unused_parameters = False
checkpoint_config = dict(interval=num_iters_per_epoch//2, max_keep_ckpts=5)  # More frequent checkpointing

runner = dict(
    type='IterBasedRunner', 
    max_iters=num_epochs * num_iters_per_epoch
)

# Logging configuration
log_config = dict(
    interval=50,  # More frequent logging for RL monitoring
    hooks=[
        dict(type="TextLoggerHook"), 
        dict(type="TensorboardLoggerHook"),
        # GRPO specific logging
        dict(type="GRPOLoggingHook", 
             log_rewards=True,
             log_advantages=True,
             log_kl_div=True,
             log_interval=100)
    ]
)

# Load from supervised Stage 3 checkpoint
load_from = './ckpts/models--poleyzdk--Orion/Orion.pth'
resume_from = None

# GRPO training configuration
grpo_config = dict(
    method='grpo',
    num_samples_per_state=grpo_num_samples,
    kl_coeff=grpo_kl_coeff,
    normalize_adv=grpo_normalize_adv,
    mix_ratio=grpo_mix_ratio,
    reward_config=dict(
        collision_weight=3.0,
        boundary_weight=1.0,
        smoothness_weight=0.5,
        progress_weight=1.0,
        l1_gt_weight=0.2
    ),
    exploration_config=dict(
        initial_noise_scale=0.1,
        noise_decay=0.995,
        min_noise_scale=0.01
    ),
    kl_schedule=dict(
        initial_kl_coeff=0.05,
        target_kl=0.1,
        kl_tolerance=2.0,
        adaptation_rate=1.5
    )
)

# Work directory
work_dir = './work_dirs/orion_stage3_grpo'
