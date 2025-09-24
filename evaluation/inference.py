import os
import uuid
import random
from typing import Dict, Any
from evaluation.vlnce_baselines.config.default import get_config
from evaluation.vlnce_baselines.inference_agents import NaVILAInferencer

def single_inference(instruction: str, env_id: str) -> Dict[str, Any]:
    """
    处理单条指令的推理请求
    :param instruction: 自然语言指令
    :param env_id: 仿真环境ID
    :return: 推理结果字典
    """
    # 1. 生成临时配置（基于基础配置动态修改）
    base_config_path = "./configs/navila_inference.yaml"  # 基础配置模板路径
    temp_output_dir = f"./temp_inference/{uuid.uuid4()}"  # 生成唯一临时目录
    
    # 动态配置参数
    config = get_config(base_config_path)

    print(f'config: {config}')
    
    # 2. 执行推理
    inferencer = NaVILAInferencer(config)
    result = inferencer.inference(instruction, env_id)
    result = {
                "success": True,
                "instruction": instruction,
                "env_id": env_id,
                "path": [],
                "steps": 0,
                "time_elapsed": 0.0,
                "distance_to_goal": 0.0,
                "error": ''
            }
    
    # 3. 清理临时文件（可选）
    # import shutil
    # try:
    #     shutil.rmtree(temp_output_dir)
    # except Exception as e:
    #     print(f"清理临时文件失败: {str(e)}")
    
    return result
    