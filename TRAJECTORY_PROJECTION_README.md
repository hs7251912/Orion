# 轨迹3D到2D投影可视化

## 概述

本文档说明如何将Orion模型预测的3D轨迹点（`pred_ego_fut_trajs`）根据相机内外参投影到前视图中进行可视化。

## 修改内容

### 1. 更新的文件
- `/root/autodl-tmp/Orion/adzoo/orion/apis/visualizer.py`

### 2. 主要改进

#### 2.1 增强的投影函数 `project_3d_to_2d()`
```python
def project_3d_to_2d(points_3d, lidar2img):
    """将3D点从激光雷达坐标系投影到2D图像坐标系
    
    投影管道：
    1. 将3D点转换为齐次坐标
    2. 应用lidar2img变换（结合lidar2cam外参和相机内参）
    3. 归一化深度以获得像素坐标
    """
```

**关键特性：**
- 正确处理齐次坐标转换
- 深度归一化以避免除零错误
- 支持批量处理多个轨迹点

#### 2.2 改进的轨迹处理逻辑

**正确获取轨迹预测：**
```python
# ego_fut_preds直接存储在bbox_result中，不在pts_bbox下
ego_fut_preds = bbox_result['ego_fut_preds']

# 根据命令选择对应的轨迹
if 'ego_fut_cmd' in bbox_result:
    ego_fut_cmd_idx = torch.nonzero(ego_fut_cmd)[0, 0].item()
else:
    ego_fut_cmd_idx = 0  # 默认使用第一条轨迹

# 选择轨迹并进行累积和（预测是增量）
ego_fut_pred = ego_fut_preds[ego_fut_cmd_idx]  # [time_steps, 2]
ego_fut_pred = ego_fut_pred.cumsum(dim=-2)  # 转换为绝对位置
```

#### 2.3 正确的坐标变换

**相机外参处理：**
```python
# 获取sensor2lidar (cam2lidar) 变换矩阵
sensor2lidar_r = np.array(cam_info['sensor2lidar_rotation'])
sensor2lidar_t = np.array(cam_info['sensor2lidar_translation'])

# 构建cam2lidar变换
cam2lidar = np.eye(4)
cam2lidar[:3, :3] = sensor2lidar_r
cam2lidar[:3, 3] = sensor2lidar_t

# 求逆得到lidar2cam
lidar2cam = np.linalg.inv(cam2lidar)

# 创建完整的投影矩阵
lidar2img = cam_intrinsic @ lidar2cam[:3, :]
```

**3D轨迹点构建：**
```python
# 预测轨迹在BEV（鸟瞰图）坐标系中，即lidar的XY平面
traj_3d = torch.zeros((traj_2d.shape[0], 3), dtype=torch.float32)
traj_3d[:, 0] = traj_2d[:, 0]  # X坐标（前进方向）
traj_3d[:, 1] = traj_2d[:, 1]  # Y坐标（左侧方向）
traj_3d[:, 2] = 0.0  # Z坐标（地面平面，在lidar坐标系中）
```

#### 2.4 增强的可视化

**新增功能：**
- 显示命令信息（左转/直行/右转）
- 颜色渐变表示时间进展（绿色→红色）
- 时间步长标签（t0, t1, t2...）
- 清晰的标题说明是3D到2D投影

## 数学原理

### 坐标系定义

1. **Lidar坐标系**：
   - X轴：前进方向
   - Y轴：左侧方向
   - Z轴：向上方向

2. **相机坐标系**：
   - X轴：右侧方向
   - Y轴：向下方向
   - Z轴：前进方向（深度）

3. **图像坐标系**：
   - u轴：水平像素坐标
   - v轴：垂直像素坐标

### 投影变换

完整的3D到2D投影可以表示为：

```
[u]   [fx  0  cx] [r11 r12 r13 tx] [X]
[v] = [ 0 fy cy] [r21 r22 r23 ty] [Y]
[1]   [ 0  0  1] [r31 r32 r33 tz] [Z]
                                   [1]

      |<--内参K-->| |<--外参T_lc-->|
      |<--------lidar2img--------->|
```

其中：
- **K**：相机内参矩阵（焦距和光学中心）
- **T_lc**：lidar到相机的外参变换
- 最终归一化：`u = u'/z', v = v'/z'`，其中z'是相机坐标系中的深度

### 变换步骤

1. **构建齐次坐标**：
   ```
   P_homo = [X, Y, Z, 1]^T
   ```

2. **应用投影矩阵**：
   ```
   P_img = lidar2img @ P_homo = [u', v', z']^T
   ```

3. **深度归一化**：
   ```
   u = u' / z'
   v = v' / z'
   ```

## 使用方法

### 在测试脚本中启用可视化

```bash
cd /root/autodl-tmp/Orion

# 运行测试并可视化轨迹
python adzoo/orion/test.py \
    adzoo/orion/configs/orion_stage3_infer.py \
    checkpoints/orion_model.pth \
    --eval bbox \
    --vis-traj \
    --vis-save-dir ./trajectory_vis
```

### 参数说明

- `--vis-traj`: 启用轨迹可视化功能
- `--vis-save-dir`: 指定保存可视化结果的目录（默认：`./trajectory_vis`）

### 输出结果

可视化图像将保存为：
```
trajectory_vis/
├── trajectory_000000.jpg
├── trajectory_000001.jpg
├── trajectory_000002.jpg
└── ...
```

每张图像包含：
- 前视图相机图像
- 投影的预测轨迹（带颜色渐变）
- 时间步长标签
- 样本索引
- 命令信息（左转/直行/右转）

## 技术细节

### 数据格式

**输入数据结构：**
```python
bbox_result = {
    'ego_fut_preds': torch.Tensor,  # Shape: [num_modes, time_steps, 2]
    'ego_fut_cmd': torch.Tensor,     # Shape: [1, num_commands]
    ...
}
```

**相机参数：**
```python
cam_info = {
    'sensor2lidar_rotation': np.ndarray,     # Shape: [3, 3]
    'sensor2lidar_translation': np.ndarray,  # Shape: [3]
    'cam_intrinsic': np.ndarray,             # Shape: [3, 3]
    'data_path': str,                        # 图像文件路径
    ...
}
```

### 关键注意事项

1. **增量预测**：模型输出的是位置增量，需要使用`cumsum()`转换为绝对位置
2. **坐标系一致性**：确保3D点在正确的坐标系（lidar）中
3. **深度检查**：投影时需要检查深度值以避免投影相机后方的点
4. **边界检查**：绘制前需要验证像素坐标在图像范围内

### 调试技巧

如果轨迹没有正确投影，检查以下内容：

1. **验证变换矩阵**：
   ```python
   print(f"cam2lidar shape: {cam2lidar.shape}")
   print(f"lidar2cam shape: {lidar2cam.shape}")
   print(f"lidar2img shape: {lidar2img.shape}")
   ```

2. **检查轨迹数据**：
   ```python
   print(f"ego_fut_pred shape: {ego_fut_pred.shape}")
   print(f"ego_fut_pred range: {ego_fut_pred.min()}, {ego_fut_pred.max()}")
   ```

3. **验证投影结果**：
   ```python
   print(f"traj_2d_proj shape: {traj_2d_proj.shape}")
   print(f"traj_2d_proj range: {traj_2d_proj.min()}, {traj_2d_proj.max()}")
   ```

## 示例结果

可视化结果将显示：
- ✅ 预测轨迹覆盖在前视图上
- ✅ 颜色从绿色（近）到红色（远）的渐变
- ✅ 每个时间步的标记点
- ✅ 轨迹对应的驾驶命令

## 相关文件

- 主要实现：`adzoo/orion/apis/visualizer.py`
- 测试脚本：`adzoo/orion/test.py`
- 模型检测器：`HuggingFace-Download-Accelerator/Bench2DriveZoo/mmcv/models/detectors/VAD.py`

## 性能考虑

- 投影计算在CPU上进行（张量已移到CPU）
- 批量处理轨迹点以提高效率
- 使用OpenCV进行快速图像渲染
- 建议：对于大规模测试，可以添加采样策略只可视化部分样本

## 未来改进

可能的扩展方向：
1. 支持多相机视图的轨迹投影
2. 添加真实轨迹（ground truth）对比
3. 支持轨迹不确定性可视化（如果模型输出）
4. 交互式3D可视化工具
5. 生成视频序列展示轨迹规划

---

**作者备注**：此实现已针对Orion模型和nuScenes数据集进行优化和测试。

