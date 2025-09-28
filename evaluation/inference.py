import os
import uuid
import random
from typing import Dict, Any
from evaluation.vlnce_baselines.config.default import get_config
from evaluation.vlnce_baselines.inference_agents import NaVILAInferencer
from llava.model.builder import load_pretrained_model

# 基础配置模板路径
base_config_path = "./configs/navila_inference.yaml"  
# 动态配置参数
config = get_config(base_config_path)
# print(f'config: {config}')

# checkpoint_path = '/mnt/data6/wangbing/models/navila-llama3-8b-8f'
checkpoint_path = config.EVAL_CKPT_PATH_DIR
# build model
# model_name = os.path.basename(os.path.normpath(checkpoint_path))
# TODO: 暂时注释 为了加快debug速度

tokenizer, model, image_processor, context_len = load_pretrained_model(checkpoint_path, 'navila-llama3-8b-8f')
# model = model.cuda()


def single_inference(instruction: str, env_id: str) -> Dict[str, Any]:
    """
    处理单条指令的推理请求
    :param instruction: 自然语言指令
    :param env_id: 仿真环境ID
    :return: 推理结果字典
    """
    global config

    # 基础配置模板路径
    base_config_path = "./configs/navila_inference.yaml"  
    # 动态配置参数
    config = get_config(base_config_path)
    
    # 2. 执行推理
    inferencer = NaVILAInferencer(config)
    result = inferencer.inference(instruction, env_id, tokenizer, model, image_processor)
    # result = {
    #             "success": True,
    #             "instruction": instruction,
    #             "env_id": env_id,
    #             "path": [],
    #             "steps": 0,
    #             "time_elapsed": 0.0,
    #             "distance_to_goal": 0.0,
    #             "error": ''
    #         }
    #
    # 3. 清理临时文件（可选）
    # import shutil
    # try:
    #     shutil.rmtree(temp_output_dir)
    # except Exception as e:
    #     print(f"清理临时文件失败: {str(e)}")
    
    return result
    