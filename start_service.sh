#!/bin/bash
# 启动NaVILA推理服务的脚本


# 设置环境变量
export PYTHONPATH=$PYTHONPATH:$(pwd)
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

# 启动服务
echo "启动NaVILA推理服务..."
uvicorn service:app --host 0.0.0.0 --port 8000 --workers 4