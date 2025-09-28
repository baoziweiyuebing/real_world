#!/bin/bash
# 启动NaVILA推理服务的脚本


# 设置环境变量
export PYTHONPATH=$PYTHONPATH:$(pwd)
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

# 启动服务
echo "开发模式启动NaVILA推理服务（自动重载）..."
CUDA_VISIBLE_DEVICES="0" uvicorn service:app --host 0.0.0.0 --port 8000 --reload