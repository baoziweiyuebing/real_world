import uuid
import random
from typing import Dict, Any
from vlnce_baselines.config.default import get_config
from vlnce_baselines.inference_agents import nonlearning_inference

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
    config = get_config(
        base_config_path,
        opts=[
            f"TASK_CONFIG.DATASET.SCENES_DIR=./data/scene_datasets/mp3d",  # 场景文件目录
            f"TASK_CONFIG.ENVIRONMENT_ID={env_id}",          # 设置环境ID
            f"TASK_CONFIG.TASK.INSTRUCTION={instruction}",   # 设置指令
            f"INFERENCE.OUTPUT_DIR={temp_output_dir}",       # 临时输出目录
            f"TASK_CONFIG.SEED={random.randint(0, 10000)}"   # 随机种子
        ]
    )
    
    # 2. 执行推理
    result = nonlearning_inference(config, return_result=True)
    
    # 3. 清理临时文件（可选）
    # import shutil
    # try:
    #     shutil.rmtree(temp_output_dir)
    # except Exception as e:
    #     print(f"清理临时文件失败: {str(e)}")
    
    return result
    