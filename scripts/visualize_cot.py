import argparse
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from mmcv.utils import Config, DictAction, set_random_seed, load_checkpoint
from mmcv.models import build_model, fuse_conv_bn
from mmcv.datasets import build_dataset, build_dataloader, replace_ImageToTensor
from torch.nn import DataParallel
from adzoo.orion.apis.visualizer import project_3d_to_2d

DEBUG_KOBJ_PRINTED = False

def parse_args():
    parser = argparse.ArgumentParser(description='CoT Playback Visualization (Standalone)')
    parser.add_argument('--config', type=str, default='/root/autodl-tmp/Orion/adzoo/orion/configs/orion_stage3_cot.py', help='config file path')
    parser.add_argument('--checkpoint', type=str, default='/root/autodl-tmp/Orion/ckpts/models--poleyzdk--Orion/Orion.pth', help='checkpoint file path')

    parser.add_argument('--samples', type=int, default=20, help='number of samples to visualize (<=0 for full)')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--deterministic', action='store_true', help='deterministic CUDNN')

    # display tuning
    parser.add_argument('--cot-delay-ms', type=int, default=200, help='delay per CoT round in milliseconds')
    parser.add_argument('--cot-font-scale', type=float, default=0.6, help='font scale for CoT text')
    parser.add_argument('--cot-line-space', type=int, default=18, help='line spacing in pixels')
    parser.add_argument('--window', type=str, default='COT Visualization', help='OpenCV window name')
    parser.add_argument('--save-video', type=str, default='./cot_demo.mp4', help='optional path to save mp4 video')
    parser.add_argument('--headless', action='store_true', help='run in headless mode (no display, only save video)')
    parser.add_argument('--force-cpu', action='store_true', help='force CPU for projection test')

    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='override some settings in the used config, the key-value pair in xxx=yyy format')
    return parser.parse_args()


def ensure_test_mode(cfg):
    # in case the test dataset is concatenated
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max([ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)


def read_images_from_paths(paths: List[str], cell_size: Tuple[int, int]) -> List[np.ndarray]:
    imgs = []
    for p in paths[:6]:
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, cell_size, interpolation=cv2.INTER_LINEAR)
        imgs.append(img)
    # pad to 6
    while len(imgs) < 6:
        imgs.append(np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8))
    return imgs


CAM_ORDER_TAGS = [
    'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'
]


def infer_cam_tag_from_path(path: str) -> Optional[str]:
    name = path.lower()
    # Check specific tokens first to avoid ambiguities (front_left contains front)
    if 'front_left' in name or 'cam_front_left' in name:
        return 'CAM_FRONT_LEFT'
    if 'front_right' in name or 'cam_front_right' in name:
        return 'CAM_FRONT_RIGHT'
    if 'back_left' in name or 'cam_back_left' in name:
        return 'CAM_BACK_LEFT'
    if 'back_right' in name or 'cam_back_right' in name:
        return 'CAM_BACK_RIGHT'
    if 'cam_front' in name or ('front' in name and 'right' not in name and 'left' not in name):
        return 'CAM_FRONT'
    if 'cam_back' in name or ('back' in name and 'right' not in name and 'left' not in name):
        return 'CAM_BACK'
    return None


def reorder_cam_paths(cam_paths: List[str]) -> Tuple[List[Optional[str]], List[str]]:
    tag_to_path = {}
    for p in cam_paths:
        tag = infer_cam_tag_from_path(p)
        if tag is not None and tag not in tag_to_path:
            tag_to_path[tag] = p
    ordered_paths: List[Optional[str]] = []
    ordered_tags: List[str] = []
    for tag in CAM_ORDER_TAGS:
        ordered_paths.append(tag_to_path.get(tag, None))
        ordered_tags.append(tag)
    return ordered_paths, ordered_tags


def read_and_resize_ordered(ordered_paths: List[Optional[str]], cell_size: Tuple[int, int]) -> Tuple[List[np.ndarray], dict]:
    imgs: List[np.ndarray] = []
    orig_sizes: dict = {}
    for tag, p in zip(CAM_ORDER_TAGS, ordered_paths):
        if p is None:
            img = np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8)
            imgs.append(img)
            continue
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8)
            imgs.append(img)
            continue
        h, w = img.shape[:2]
        orig_sizes[tag] = (w, h)
        img = cv2.resize(img, cell_size, interpolation=cv2.INTER_LINEAR)
        imgs.append(img)
    return imgs, orig_sizes


def normalize_cam_name(cam: str) -> Optional[str]:
    c = cam.upper()
    # Accept both with and without CAM_ prefix
    if c in CAM_ORDER_TAGS:
        return c
    if c.startswith('CAM_') and c in CAM_ORDER_TAGS:
        return c
    # Short forms
    mapping = {
        'FRONT_LEFT': 'CAM_FRONT_LEFT', 'FRONT': 'CAM_FRONT', 'FRONT_RIGHT': 'CAM_FRONT_RIGHT',
        'BACK_LEFT': 'CAM_BACK_LEFT', 'BACK': 'CAM_BACK', 'BACK_RIGHT': 'CAM_BACK_RIGHT'
    }
    return mapping.get(c, None)


def get_ego2img_for_tag(tag: str, metas0: dict, data_info: Optional[dict]) -> Optional[np.ndarray]:
    # Prefer dataset data_info calibration
    try:
        if data_info and 'sensors' in data_info and tag in data_info['sensors']:
            cam = data_info['sensors'][tag]
            intrinsic = np.array(cam['intrinsic'])
            cam2ego = np.array(cam['cam2ego'])
            intrinsic_pad = np.eye(4, dtype=np.float32)
            intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            ego2cam = np.linalg.inv(cam2ego)
            ego2img = intrinsic_pad @ ego2cam
            return ego2img[:3, :]
    except Exception:
        pass
    # Fallback: metas dict-of-cams
    try:
        if 'intrinsic' in metas0 and isinstance(metas0['intrinsic'], dict) and \
           'cam2ego' in metas0 and isinstance(metas0['cam2ego'], dict):
            intrinsic = np.array(metas0['intrinsic'].get(tag))
            cam2ego = np.array(metas0['cam2ego'].get(tag))
            if intrinsic is not None and cam2ego is not None:
                intrinsic_pad = np.eye(4, dtype=np.float32)
                intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                ego2cam = np.linalg.inv(cam2ego)
                ego2img = intrinsic_pad @ ego2cam
                return ego2img[:3, :]
    except Exception:
        pass
    return None


def corners_3d_from_box(center: List[float], size: List[float], yaw: float) -> np.ndarray:
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    dx, dy, dz = float(size[0]), float(size[1]), float(size[2])
    # box axes: x forward, y left, z up in ego
    x_c = dx / 2.0
    y_c = dy / 2.0
    z_c = dz / 2.0
    corners = np.array([
        [ x_c,  y_c,  z_c], [ x_c, -y_c,  z_c], [-x_c, -y_c,  z_c], [-x_c,  y_c,  z_c],
        [ x_c,  y_c, -z_c], [ x_c, -y_c, -z_c], [-x_c, -y_c, -z_c], [-x_c,  y_c, -z_c],
    ], dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    corners = corners @ R.T
    corners += np.array([cx, cy, cz], dtype=np.float32)
    return corners


def draw_key_objects_rects(
    imgs: List[np.ndarray],
    ordered_tags: List[str],
    orig_sizes: dict,
    key_objects: Optional[List[dict]],
    cell_size: Tuple[int, int],
    metas0: dict,
    data_info: Optional[dict]
) -> None:
    if not key_objects:
        return
    tag_to_index = {tag: idx for idx, tag in enumerate(ordered_tags)}
    cell_w, cell_h = cell_size
    for obj in key_objects:
        # 1) 2D bbox per camera
        cam = obj.get('cam') or obj.get('camera')
        bbox2d = obj.get('bbox2d')
        if cam and bbox2d and isinstance(bbox2d, (list, tuple)) and len(bbox2d) == 4:
            tag = normalize_cam_name(cam)
            if tag is None or tag not in tag_to_index or tag not in orig_sizes:
                continue
            idx = tag_to_index[tag]
            orig_w, orig_h = orig_sizes.get(tag, (cell_w, cell_h))
            sx, sy = cell_w / max(1, orig_w), cell_h / max(1, orig_h)
            x1, y1, x2, y2 = bbox2d
            pt1 = (int(x1 * sx), int(y1 * sy))
            pt2 = (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(imgs[idx], pt1, pt2, (0, 0, 255), 2)
            continue
        # 2) 3D box in ego coords: {box3d: {center:[x,y,z], size:[dx,dy,dz], yaw:float}}
        box3d = obj.get('box3d') or obj.get('bbox3d')
        if box3d and all(k in box3d for k in ['center', 'size', 'yaw']):
            corners = corners_3d_from_box(box3d['center'], box3d['size'], float(box3d['yaw']))
            ones = np.ones((corners.shape[0], 1), dtype=np.float32)
            corners_h = np.concatenate([corners, ones], axis=1)  # [8,4]
            for tag, idx in tag_to_index.items():
                proj = get_ego2img_for_tag(tag, metas0, data_info)
                if proj is None:
                    continue
                pts_img = (proj @ corners_h.T).T  # [8,3]
                depth = pts_img[:, 2:3]
                valid = depth.squeeze() > 0.1
                if not np.any(valid):
                    continue
                pts_img = pts_img[valid]
                pts_2d = pts_img[:, :2] / pts_img[:, 2:3]
                if tag in orig_sizes:
                    orig_w, orig_h = orig_sizes[tag]
                else:
                    orig_w, orig_h = cell_w, cell_h
                sx, sy = cell_w / max(1, orig_w), cell_h / max(1, orig_h)
                x1, y1 = np.min(pts_2d, axis=0)
                x2, y2 = np.max(pts_2d, axis=0)
                pt1 = (int(x1 * sx), int(y1 * sy))
                pt2 = (int(x2 * sx), int(y2 * sy))
                cv2.rectangle(imgs[idx], pt1, pt2, (0, 0, 255), 2)


def compute_front_trajectory_2d(
    item: dict,
    metas0: dict,
    ordered_tags: Optional[List[str]] = None,
    ordered_paths: Optional[List[Optional[str]]] = None,
    orig_cam_paths: Optional[List[str]] = None,
    dataset=None,
    data_info: Optional[dict] = None
) -> Optional[np.ndarray]:
    try:
        pts_bbox = item.get('pts_bbox', {})
        ego_fut_preds = pts_bbox.get('ego_fut_preds', None)
        if ego_fut_preds is None:
            # Debug: trajectory not present
            print('[COT-VIZ] No ego_fut_preds in item[\'pts_bbox\']')
            return None
        ego_fut_cmd = item.get('ego_fut_cmd', pts_bbox.get('ego_fut_cmd', None))
        if isinstance(ego_fut_preds, torch.Tensor):
            traj = ego_fut_preds
        else:
            traj = torch.as_tensor(ego_fut_preds)
        # Select mode by command if available
        if traj.dim() == 3:  # [num_modes, T, 2]
            mode_idx = 0
            if ego_fut_cmd is not None:
                cmd = ego_fut_cmd
                if isinstance(cmd, torch.Tensor):
                    pass
                else:
                    cmd = torch.as_tensor(cmd)
                if cmd.ndim >= 2:
                    cmd = cmd[0, 0] if cmd.ndim == 3 else cmd[0]
                nz = torch.nonzero(cmd)
                if nz.numel() > 0:
                    mode_idx = int(nz[0, 0].item())
            traj = traj[mode_idx]
        # cumsum to absolute positions
        traj = traj.cumsum(dim=-2)
        # swap [Y,X] -> [X,Y], set Z=0
        traj3d = torch.zeros((traj.shape[0], 3), dtype=torch.float32)
        traj3d[:, 0] = traj[:, 1]
        traj3d[:, 1] = traj[:, 0]
        traj3d[:, 2] = 0.0

        # Determine front index according to ordered_tags
        front_idx = 0
        if ordered_tags is not None:
            try:
                front_idx = ordered_tags.index('CAM_FRONT')
            except ValueError:
                front_idx = 0

        # Try path A: Use dataset.data_info (preferred and robust)
        if data_info is not None and 'sensors' in data_info and 'CAM_FRONT' in data_info['sensors']:
            try:
                cam_info = data_info['sensors']['CAM_FRONT']
                intrinsic = np.array(cam_info['intrinsic'])
                cam2ego = np.array(cam_info['cam2ego'])
                intrinsic_pad = np.eye(4, dtype=np.float32)
                intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                ego2cam = np.linalg.inv(cam2ego)
                ego2img = intrinsic_pad @ ego2cam
                ego2img_tensor = torch.from_numpy(ego2img[:3, :]).float()
                traj_2d = project_3d_to_2d(traj3d, ego2img_tensor)
                return traj_2d.cpu().numpy()
            except Exception:
                pass

        # Path A-alt: Build ego2img using intrinsic + cam2ego from metas (if provided)
        sensors = metas0.get('sensors', None)
        intrinsic = None
        cam2ego = None
        if sensors and isinstance(sensors, dict) and 'CAM_FRONT' in sensors:
            cam_info = sensors['CAM_FRONT']
            if 'intrinsic' in cam_info:
                intrinsic = np.array(cam_info['intrinsic'])
            if 'cam2ego' in cam_info:
                cam2ego = np.array(cam_info['cam2ego'])
        # Alternative dict-of-cams structure on metas
        if intrinsic is None and 'intrinsic' in metas0 and isinstance(metas0['intrinsic'], dict):
            intr = metas0['intrinsic'].get('CAM_FRONT', None)
            if intr is not None:
                intrinsic = np.array(intr)
        if cam2ego is None and 'cam2ego' in metas0 and isinstance(metas0['cam2ego'], dict):
            c2e = metas0['cam2ego'].get('CAM_FRONT', None)
            if c2e is not None:
                cam2ego = np.array(c2e)
        if intrinsic is not None and cam2ego is not None:
            intrinsic_pad = np.eye(4, dtype=np.float32)
            intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            ego2cam = np.linalg.inv(cam2ego)
            ego2img = intrinsic_pad @ ego2cam
            ego2img_tensor = torch.from_numpy(ego2img[:3, :]).float()
            traj_2d = project_3d_to_2d(traj3d, ego2img_tensor)
            return traj_2d.cpu().numpy()

        # Path B: Use lidar2img list and lidar2ego to transform ego->lidar then project
        lidar2img_list = metas0.get('lidar2img', None)
        # Determine correct index into lidar2img by matching the original cam paths order
        l2i_index = front_idx
        if orig_cam_paths is not None and ordered_paths is not None:
            try:
                path_front = ordered_paths[front_idx]
                if path_front is not None and isinstance(orig_cam_paths, list):
                    l2i_index = next((i for i, p in enumerate(orig_cam_paths) if p == path_front), l2i_index)
                    # If direct match fails, try contains-based match on filename tokens
                    if (l2i_index == front_idx) and isinstance(lidar2img_list, (list, tuple)):
                        tokens = ['front', 'cam_front']
                        for i, p in enumerate(orig_cam_paths):
                            lower = p.lower()
                            if any(t in lower for t in tokens) and 'left' not in lower and 'right' not in lower:
                                l2i_index = i
                                break
            except Exception:
                pass
        lidar2ego = metas0.get('lidar2ego', None)
        if isinstance(lidar2img_list, (list, tuple)) and len(lidar2img_list) > l2i_index:
            l2i = np.array(lidar2img_list[l2i_index])
            # Ensure 3x4
            if l2i.shape[0] == 4 and l2i.shape[1] == 4:
                l2i_3x4 = l2i[:3, :]
            elif l2i.shape[0] == 3 and l2i.shape[1] == 4:
                l2i_3x4 = l2i
            else:
                l2i_3x4 = l2i[:3, :4]
            # Ego->LiDAR: if metas missing, assume identity (ego == lidar)
            if lidar2ego is not None:
                l2e = np.array(lidar2ego)
                try:
                    e2l = np.linalg.inv(l2e)
                except np.linalg.LinAlgError:
                    e2l = np.eye(4, dtype=np.float32)
            else:
                e2l = np.eye(4, dtype=np.float32)
            ones = torch.ones((traj3d.shape[0], 1), dtype=traj3d.dtype)
            traj_ego_h = torch.cat([traj3d, ones], dim=1)
            e2l_t = torch.from_numpy(e2l).float()
            traj_lidar_h = e2l_t.matmul(traj_ego_h.T).T
            traj_lidar = traj_lidar_h[:, :3]
            traj_2d = project_3d_to_2d(traj_lidar, torch.from_numpy(l2i_3x4).float())
            return traj_2d.cpu().numpy()

        # Path C: Resolve via dataset.data_infos by matching CAM_FRONT image path
        try:
            if dataset is not None and hasattr(dataset, 'data_infos'):
                # Determine front image path from metas paths
                front_img_path = None
                if orig_cam_paths is not None and ordered_paths is not None:
                    try:
                        idx_f = ordered_tags.index('CAM_FRONT') if ordered_tags is not None else 1
                    except Exception:
                        idx_f = 1
                    front_img_path = ordered_paths[idx_f] if idx_f < len(ordered_paths) else None
                    if front_img_path is None and isinstance(orig_cam_paths, list) and len(orig_cam_paths) > 0:
                        # fallback to any path containing front
                        for p in orig_cam_paths:
                            low = p.lower()
                            if ('front' in low or 'cam_front' in low) and 'left' not in low and 'right' not in low:
                                front_img_path = p
                                break
                # Search matching data_info by suffix match
                match_idx = None
                if front_img_path is not None:
                    front_tail = os.path.basename(front_img_path)
                    for i, info in enumerate(dataset.data_infos):
                        try:
                            cam = info['sensors']['CAM_FRONT']
                            data_path = cam.get('data_path', '')
                            if os.path.basename(data_path) == front_tail or data_path.endswith(front_tail):
                                match_idx = i
                                break
                        except Exception:
                            continue
                if match_idx is None:
                    # as last resort, use running index from metas
                    match_idx = metas0.get('sample_idx', None) or metas0.get('frame_idx', None)
                if match_idx is not None:
                    info = dataset.data_infos[int(match_idx)]
                    cam_info = info['sensors']['CAM_FRONT']
                    intrinsic = np.array(cam_info['intrinsic'])
                    cam2ego = np.array(cam_info['cam2ego'])
                    intrinsic_pad = np.eye(4, dtype=np.float32)
                    intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                    ego2cam = np.linalg.inv(cam2ego)
                    ego2img = intrinsic_pad @ ego2cam
                    ego2img_tensor = torch.from_numpy(ego2img[:3, :]).float()
                    traj_2d = project_3d_to_2d(traj3d, ego2img_tensor)
                    return traj_2d.cpu().numpy()
        except Exception:
            pass
        print('[COT-VIZ] Missing projection matrices for front camera')
        return None
        intrinsic_pad = np.eye(4, dtype=np.float32)
        intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
        ego2cam = np.linalg.inv(cam2ego)
        ego2img = intrinsic_pad @ ego2cam
        ego2img_tensor = torch.from_numpy(ego2img[:3, :]).float()
        traj_2d = project_3d_to_2d(traj3d, ego2img_tensor)
        return traj_2d.cpu().numpy()
    except Exception:
        return None


def draw_front_trajectory(
    imgs: List[np.ndarray],
    ordered_tags: List[str],
    orig_sizes: dict,
    traj_2d_proj: Optional[np.ndarray],
    cell_size: Tuple[int, int]
) -> None:
    if traj_2d_proj is None:
        return
    # Find front index
    try:
        idx = ordered_tags.index('CAM_FRONT')
    except ValueError:
        return
    img = imgs[idx]
    cell_w, cell_h = cell_size
    # If original size known, scale; otherwise assume metas projection was on full image size and try to infer
    orig_w, orig_h = orig_sizes.get('CAM_FRONT', (cell_w, cell_h))
    sx, sy = cell_w / max(1, orig_w), cell_h / max(1, orig_h)
    pts = traj_2d_proj.astype(np.float32)
    num_points = pts.shape[0]
    # color gradient green->red
    colors = (np.linspace(0, 1, num_points).reshape(-1, 1) * np.array([0, 0, 255]) +
              (1 - np.linspace(0, 1, num_points).reshape(-1, 1)) * np.array([0, 255, 0]))
    # Draw lines
    for i in range(num_points - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        p1 = (int(x1 * sx), int(y1 * sy))
        p2 = (int(x2 * sx), int(y2 * sy))
        color = tuple(int(v) for v in colors[i][::-1])  # to BGR
        # Only draw segments within reasonable bounds
        if -1e6 < x1 < 1e6 and -1e6 < y1 < 1e6 and -1e6 < x2 < 1e6 and -1e6 < y2 < 1e6:
            cv2.line(img, p1, p2, color, 3)
    # Draw points
    for i in range(num_points):
        x, y = pts[i]
        if not (-1e6 < x < 1e6 and -1e6 < y < 1e6):
            continue
        p = (int(x * sx), int(y * sy))
        color = tuple(int(v) for v in colors[i][::-1])
        cv2.circle(img, p, 5, color, -1)


def _to_numpy(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    try:
        return np.asarray(x)
    except Exception:
        return None


def extract_boxes3d_from_pts_bbox(pts_bbox: dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    # Avoid boolean evaluation of tensors; check keys explicitly
    boxes = pts_bbox.get('boxes_3d', None)
    if boxes is None:
        boxes = pts_bbox.get('bboxes_3d', None)
    if boxes is None:
        boxes = pts_bbox.get('box3d', None)

    scores = pts_bbox.get('scores_3d', None)
    if scores is None:
        scores = pts_bbox.get('scores', None)

    boxes_np = _to_numpy(boxes)
    scores_np = _to_numpy(scores)
    if scores_np is not None:
        scores_np = scores_np.reshape(-1).astype(np.float32)
    # Expect shape [N, 7+] (x, y, z, dx, dy, dz, yaw)
    if boxes_np is not None and boxes_np.ndim == 2 and boxes_np.shape[1] >= 7:
        return boxes_np.astype(np.float32), scores_np
    return None, scores_np


def compute_point_to_polyline_min_dist(point_xy: np.ndarray, polyline_xy: np.ndarray) -> float:
    # polyline_xy: [T, 2]
    if polyline_xy is None or len(polyline_xy) < 2:
        return float('inf')
    px, py = point_xy
    min_d = float('inf')
    for i in range(len(polyline_xy) - 1):
        x1, y1 = polyline_xy[i]
        x2, y2 = polyline_xy[i + 1]
        vx, vy = x2 - x1, y2 - y1
        wx, wy = px - x1, py - y1
        seg_len2 = vx * vx + vy * vy
        if seg_len2 <= 1e-6:
            d = np.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len2))
            projx, projy = x1 + t * vx, y1 + t * vy
            d = np.hypot(px - projx, py - projy)
        if d < min_d:
            min_d = d
    return float(min_d)


def unnormalize_and_split_imgs(tensor: torch.Tensor, cell_size: Tuple[int, int],
                               mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)) -> List[np.ndarray]:
    # tensor shape could be (N, C, H, W) or (B, N, C, H, W) with B==1
    if tensor.dim() == 5:
        tensor = tensor[0]
    assert tensor.dim() == 4, f'Unexpected img tensor shape: {tuple(tensor.shape)}'
    imgs = []
    for i in range(min(6, tensor.size(0))):
        t = tensor[i].detach().cpu().float()
        # unnormalize
        for c in range(3):
            t[c] = t[c] * std[c] + mean[c]
        img = t.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, cell_size, interpolation=cv2.INTER_LINEAR)
        imgs.append(img)
    while len(imgs) < 6:
        imgs.append(np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8))
    return imgs


def make_mosaic(imgs: List[np.ndarray], mosaic_size: Tuple[int, int] = (960, 640)) -> np.ndarray:
    mw, mh = mosaic_size
    cw, ch = mw // 3, mh // 2
    canvas = np.zeros((mh, mw, 3), dtype=np.uint8)
    coords = [(0, 0), (cw, 0), (2 * cw, 0), (0, ch), (cw, ch), (2 * cw, ch)]
    for img, (x, y) in zip(imgs, coords):
        if img.shape[1] != cw or img.shape[0] != ch:
            img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_LINEAR)
        canvas[y:y + ch, x:x + cw] = img
    return canvas


def wrap_text(text: str, max_width_px: int, font, font_scale: float, thickness: int) -> List[str]:
    # naive greedy wrapping by measuring text width
    words = text.split(' ')
    lines = []
    cur = ''
    for w in words:
        test = w if cur == '' else cur + ' ' + w
        (tw, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if tw <= max_width_px:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_cot_panel(text_rounds: List[dict], width: int = 480, height: int = 640,
                   highlight_idx: Optional[int] = None, font_scale: float = 0.6,
                   line_space: int = 18) -> np.ndarray:
    panel = np.full((height, width, 3), 255, dtype=np.uint8)
    x_pad, y = 10, 20
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    max_width_px = width - 2 * x_pad
    for idx, qa in enumerate(text_rounds):
        color = (0, 0, 255) if (highlight_idx is not None and idx == highlight_idx) else (0, 0, 0)
        q = str(qa.get('Q', ''))
        a_val = qa.get('A', '')
        a = a_val[0] if isinstance(a_val, (list, tuple)) and len(a_val) > 0 else str(a_val)

        q_lines = wrap_text(f'Users: {q}', max_width_px, font, font_scale, thickness)
        a_lines = wrap_text(f'ORION: {a}', max_width_px, font, font_scale, thickness)

        for ln in q_lines:
            cv2.putText(panel, ln, (x_pad, y), font, font_scale, color, thickness, cv2.LINE_AA)
            y += line_space
            if y > height - line_space:
                return panel
        for ln in a_lines:
            cv2.putText(panel, ln, (x_pad, y), font, font_scale, color, thickness, cv2.LINE_AA)
            y += line_space
            if y > height - line_space:
                return panel
        y += line_space // 2
        if y > height - line_space:
            break
    return panel


def stack_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # match heights
    h = max(left.shape[0], right.shape[0])
    if left.shape[0] != h:
        new_w = int(left.shape[1] * (h / left.shape[0]))
        left = cv2.resize(left, (new_w, h), interpolation=cv2.INTER_LINEAR)
    if right.shape[0] != h:
        new_w = int(right.shape[1] * (h / right.shape[0]))
        right = cv2.resize(right, (new_w, h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([left, right], axis=1)


def extract_cam_paths_from_metas(data) -> Optional[List[str]]:
    try:
        metas0 = data['img_metas'][0][0]
        if isinstance(metas0.get('filename', None), list):
            return metas0['filename']
        if 'img_filenames' in metas0:
            return metas0['img_filenames']
        if 'img_paths' in metas0:
            return metas0['img_paths']
    except Exception:
        return None
    return None


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Set seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # cudnn benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    if cfg.get('close_tf32', False):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cfg.model.pretrained = None
    ensure_test_mode(cfg)

    # Build dataset/loader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=cfg.data.get('samples_per_gpu', 1),
        workers_per_gpu=cfg.data.get('workers_per_gpu', 4),
        dist=False,
        shuffle=False,
        nonshuffler_sampler=cfg.data.get('nonshuffler_sampler', None),
    )

    # Build model
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']

    # optional fuse conv-bn if desired
    # model = fuse_conv_bn(model)

    if torch.cuda.is_available() and not args.force_cpu:
        model = model.cuda()
        model = DataParallel(model, device_ids=[0])
    model.eval()

    # Video writer optional
    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # approximate size: mosaic(960x640) + panel(480x640)
        out_w, out_h = 1440, 640
        writer = cv2.VideoWriter(args.save_video, fourcc, max(1.0, 1000.0 / args.cot_delay_ms), (out_w, out_h))

    if not args.headless:
        cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)

    # Iterate loader
    num_processed = 0
    for idx, data in enumerate(data_loader):
        # Prepare mosaic images
        mw, mh = 960, 640
        cell_size = (mw // 3, mh // 2)
        cam_paths = extract_cam_paths_from_metas(data)
        ordered_paths: List[Optional[str]] = [None] * 6
        ordered_tags = CAM_ORDER_TAGS.copy()
        orig_sizes = {}
        if cam_paths is not None:
            ordered_paths, ordered_tags = reorder_cam_paths(cam_paths)
            imgs, orig_sizes = read_and_resize_ordered(ordered_paths, cell_size)
        else:
            # fallback from tensors (approximate denormalization)
            imgs = unnormalize_and_split_imgs(data['img'][0], cell_size)
        # Prepare metas for projections/overlays
        try:
            metas0 = data['img_metas'][0][0]
        except Exception:
            metas0 = {}
        # Attach dataset reference for projection fallback
        metas0['__dataset__'] = dataset
        # Attach data_info for current sample deterministically from enumerate index
        try:
            if hasattr(dataset, 'data_infos') and idx < len(dataset.data_infos):
                metas0['__data_info__'] = dataset.data_infos[idx]
        except Exception:
            pass

        # Inference
        with torch.no_grad():
            result = model(data, return_loss=False)

        # Orion returns list per sample
        if isinstance(result, (list, tuple)) and len(result) > 0:
            item = result[0]
        elif isinstance(result, dict):
            item = result
        else:
            item = None

        text_rounds = []
        if item is not None and 'text_out' in item:
            text_rounds = item['text_out'] or []

        # Debug print once: inspect available keys and key_objects structure
        global DEBUG_KOBJ_PRINTED
        if item is not None and not DEBUG_KOBJ_PRINTED:
            try:
                print('[COT-VIZ][DEBUG] item keys:', list(item.keys()))
                if isinstance(item.get('pts_bbox', None), dict):
                    print('[COT-VIZ][DEBUG] pts_bbox keys:', list(item['pts_bbox'].keys()))
                ko_candidate = item.get('key_objects', None)
                if ko_candidate is None and isinstance(item.get('pts_bbox', None), dict):
                    ko_candidate = item['pts_bbox'].get('key_objects', None)
                if ko_candidate is None:
                    print('[COT-VIZ][DEBUG] key_objects: None')
                else:
                    try:
                        ln = len(ko_candidate)
                    except Exception:
                        ln = 'NA'
                    print('[COT-VIZ][DEBUG] key_objects type:', type(ko_candidate), 'len:', ln)
                    if isinstance(ko_candidate, (list, tuple)) and len(ko_candidate) > 0:
                        sample = ko_candidate[0]
                        if isinstance(sample, dict):
                            print('[COT-VIZ][DEBUG] key_objects[0] keys:', list(sample.keys()))
                        else:
                            print('[COT-VIZ][DEBUG] key_objects[0] type:', type(sample))
                # metas / calibration presence
                print('[COT-VIZ][DEBUG] metas0 keys:', list(metas0.keys()))
                if 'sensors' in metas0:
                    print('[COT-VIZ][DEBUG] metas0.sensors keys:', list(metas0['sensors'].keys()))
                if '__data_info__' in metas0 and isinstance(metas0['__data_info__'], dict):
                    try:
                        s = metas0['__data_info__'].get('sensors', {})
                        print('[COT-VIZ][DEBUG] data_info.sensors keys:', list(s.keys()))
                        if 'CAM_FRONT' in s:
                            print('[COT-VIZ][DEBUG] data_info.CAM_FRONT fields:', list(s['CAM_FRONT'].keys()))
                    except Exception:
                        pass
                # camera ordering info
                print('[COT-VIZ][DEBUG] ordered_tags:', ordered_tags)
                print('[COT-VIZ][DEBUG] have orig_sizes for tags:', list(orig_sizes.keys()))
            except Exception as e:
                print('[COT-VIZ][DEBUG] print error:', str(e))
            DEBUG_KOBJ_PRINTED = True

        # Draw key objects if provided by model output (result-level or in pts_bbox)
        key_objects = None
        if item is not None:
            key_objects = item.get('key_objects', None)
            if key_objects is None and isinstance(item.get('pts_bbox', None), dict):
                key_objects = item['pts_bbox'].get('key_objects', None)

        # Overlay predicted trajectory on front camera if available
        traj_2d_proj = None
        if item is not None:
            traj_2d_proj = compute_front_trajectory_2d(
                item,
                metas0,
                ordered_tags,
                ordered_paths,
                cam_paths if cam_paths is not None else None,
                metas0.get('__dataset__'),
                metas0.get('__data_info__')
            )
        draw_front_trajectory(imgs, ordered_tags, orig_sizes, traj_2d_proj, cell_size)

        # If no explicit key_objects, derive from 3D detections near trajectory (or top-K)
        derived_key_objects = None
        if (not key_objects) and isinstance(item.get('pts_bbox', None), dict):
            boxes3d, scores3d = extract_boxes3d_from_pts_bbox(item['pts_bbox'])
            if boxes3d is not None and len(boxes3d) > 0:
                # boxes3d: [N, >=7] in ego coords (x,y,z,dx,dy,dz,yaw)
                N = boxes3d.shape[0]
                keep_idx = []
                # Build ego-trajectory polyline in ego coords if available
                traj_poly = None
                if traj_2d_proj is not None:
                    # We need ego-trajectory in ego coords: we earlier had traj3d (local to function).
                    # Approximate with selecting front corridor x in (0,30] and |y|<3 if we cannot reuse traj3d here.
                    traj_poly = None
                # Selection rule: prefer near-front corridor if no ego polyline available
                for i in range(N):
                    x, y, z, dx, dy, dz, yaw = boxes3d[i, :7]
                    ok = (x > 0.0 and x <= 30.0 and abs(y) <= 3.0)
                    if ok:
                        keep_idx.append(i)
                if not keep_idx:
                    # fallback to top K by score
                    if scores3d is not None:
                        order = np.argsort(-scores3d)[:10]
                    else:
                        order = np.arange(min(10, N))
                    keep_idx = list(order)
                derived_key_objects = []
                for i in keep_idx:
                    x, y, z, dx, dy, dz, yaw = boxes3d[i, :7]
                    derived_key_objects.append({
                        'box3d': {
                            'center': [float(x), float(y), float(z)],
                            'size': [float(dx), float(dy), float(dz)],
                            'yaw': float(yaw)
                        }
                    })

        draw_key_objects_rects(
            imgs, ordered_tags, orig_sizes, key_objects or derived_key_objects, cell_size,
            metas0, metas0.get('__data_info__')
        )

        # Build mosaic after overlays
        mosaic = make_mosaic(imgs, mosaic_size=(mw, mh))

        if not text_rounds:
            # show without CoT, just notify
            panel = draw_cot_panel([{'Q': 'No CoT available', 'A': ''}], width=480, height=640,
                                   highlight_idx=None, font_scale=args.cot_font_scale,
                                   line_space=args.cot_line_space)
            frame = stack_side_by_side(mosaic, panel)
            if not args.headless:
                cv2.imshow(args.window, frame)
            if writer is not None:
                writer.write(frame)
            if not args.headless:
                key = cv2.waitKey(max(1, args.cot_delay_ms))
                if key == ord('q') or key == 27:
                    break
        else:
            for r in range(len(text_rounds)):
                panel = draw_cot_panel(text_rounds, width=480, height=640,
                                       highlight_idx=r, font_scale=args.cot_font_scale,
                                       line_space=args.cot_line_space)
                frame = stack_side_by_side(mosaic, panel)
                if not args.headless:
                    cv2.imshow(args.window, frame)
                if writer is not None:
                    writer.write(frame)
                if not args.headless:
                    key = cv2.waitKey(max(1, args.cot_delay_ms))
                    if key == ord('q') or key == 27:
                        if writer is not None:
                            writer.release()
                        cv2.destroyAllWindows()
                        return

        num_processed += 1
        if args.samples > 0 and num_processed >= args.samples:
            break

        if not args.headless:
            key = cv2.waitKey(30)
            if key == ord('q') or key == 27:
                break

    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()


