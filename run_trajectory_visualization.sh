#!/bin/bash
# 轨迹可视化运行脚本
# 用法: bash run_trajectory_visualization.sh

echo "=========================================="
echo "Orion 轨迹3D到2D投影可视化"
echo "=========================================="
echo ""

# 设置路径
ORION_ROOT="/root/autodl-tmp/Orion"
CONFIG="adzoo/orion/configs/orion_stage3_infer.py"
CHECKPOINT="./ckpts/models--poleyzdk--Orion/Orion.pth"  # 请根据实际路径修改
VIS_DIR="./trajectory_visualization_results"

cd $ORION_ROOT

# 检查配置文件是否存在
if [ ! -f "$CONFIG" ]; then
    echo "❌ 错误: 配置文件不存在: $CONFIG"
    exit 1
fi

# 检查checkpoint是否存在（如果不存在，给出提示）
if [ ! -f "$CHECKPOINT" ]; then
    echo "⚠️  警告: Checkpoint文件不存在: $CHECKPOINT"
    echo "   请下载模型权重或修改CHECKPOINT变量"
    echo ""
    read -p "是否继续？(y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 创建输出目录
mkdir -p $VIS_DIR

echo "配置信息:"
echo "  - 配置文件: $CONFIG"
echo "  - 模型权重: $CHECKPOINT"
echo "  - 输出目录: $VIS_DIR"
echo ""

# 运行测试和可视化
echo "开始运行模型推理和轨迹可视化..."
echo ""

python adzoo/orion/test.py \
    $CONFIG \
    $CHECKPOINT \
    --eval bbox \
    --vis-traj \
    --vis-save-dir $VIS_DIR

# 检查是否成功
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ 可视化完成！"
    echo "=========================================="
    echo ""
    echo "结果已保存到: $VIS_DIR"
    echo ""
    
    # 统计生成的图像数量
    NUM_IMAGES=$(ls -1 $VIS_DIR/trajectory_*.jpg 2>/dev/null | wc -l)
    echo "生成了 $NUM_IMAGES 张可视化图像"
    
    # 显示前几个文件
    if [ $NUM_IMAGES -gt 0 ]; then
        echo ""
        echo "示例文件:"
        ls -lh $VIS_DIR/trajectory_*.jpg | head -5
    fi
else
    echo ""
    echo "❌ 可视化失败，请检查错误信息"
    exit 1
fi

