import copy
import gc
import json
import os
import random
import re
import sys
import time
from typing import Optional, Dict, Any
import warnings
from collections import defaultdict

import lmdb
import msgpack_numpy
import numpy as np
import torch
import tqdm
from habitat import logger
from habitat.utils.visualizations.utils import append_text_to_image
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from habitat_baselines.rl.ddppo.algo.ddp_utils import is_slurm_batch_job
from habitat_baselines.utils.common import batch_obs
from habitat_extensions.utils import generate_video, observations_to_image
from PIL import Image
from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.common.base_il_trainer import BaseVLNCETrainer
from vlnce_baselines.common.env_utils import construct_envs, construct_envs_auto_reset_false
from vlnce_baselines.common.utils import extract_instruction_tokens

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model


@baseline_registry.register_trainer(name="inferencer")
class NaVILAInferencer(BaseVLNCETrainer):

    def __init__(self, config=None, num_chunks=1, chunk_idx=0):
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        super().__init__(config)

    def nonlearning_inference(self, return_result: bool = False) -> Optional[Dict[str, Any]]:
        """
        执行非学习型智能体的推理，支持返回结果或仅保存到文件
        :param config: 推理配置
        :param return_result: 是否返回推理结果
        :return: 推理结果字典（当return_result为True时）
        """
        
        config = self.config.clone()
        # 加载模型
        checkpoint_path = config.EVAL_CKPT_PATH_DIR
        print(f"Loading model from: {checkpoint_path}")

        # build model
        import os
        model_name = os.path.basename(os.path.normpath(checkpoint_path))
        tokenizer, model, image_processor, context_len = load_pretrained_model(checkpoint_path, model_name)
        model = model.cuda()

        split = config.EVAL.SPLIT

        config.defrost()
        config.TASK_CONFIG.DATASET.SPLIT = split
        config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        config.TASK_CONFIG.DATASET.LANGUAGES = config.EVAL.LANGUAGES
        config.TASK_CONFIG.TASK.NDTW.SPLIT = split
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        config.TASK_CONFIG.DATASET.NUM_CHUNKS = 1
        config.TASK_CONFIG.DATASET.CHUNK_IDX = 0
        config.RESULTS_DIR = os.path.join(
            config.RESULTS_DIR, model_name, config.TASK_CONFIG.DATASET.TYPE, config.TASK_CONFIG.DATASET.SPLIT
        )
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        config.VIDEO_DIR = os.path.join(config.RESULTS_DIR, "videos")
        config.use_pbar = True

        # 初始化环境
        env = construct_envs_auto_reset_false(config, get_env_class(config.ENV_NAME))
        observations = env.reset()
        observations = extract_instruction_tokens(observations, config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
        batch = batch_obs(observations, self.device)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        # TODO: 还没写完

        
        # 记录开始时间
        start_time = time.time()
        
        # 获取当前 episode（根据环境ID和指令）
        episode = env.current_episode
        assert isinstance(episode, NavigationEpisode), "必须是导航任务场景"
        
        # 执行导航逻辑（这里简化实现，实际应替换为NaVILA的核心推理）
        path = []
        success = False
        steps = 0
        
        # 模拟导航过程（实际中应调用模型推理）
        while not env.episode_over:
            # 获取当前观测
            observations = env.step(env.action_space.sample())  # 替换为实际动作生成
            
            # 记录路径点
            current_position = observations["robot_state"]["position"]
            path.append(current_position.tolist())
            steps += 1
            
            # 检查是否成功到达目标
            if observations["success"]:
                success = True
                break
        
        # 计算耗时
        time_elapsed = time.time() - start_time
        
        # 整理结果
        results = {
            "instruction": episode.instruction.text,
            "env_id": episode.scene_id,
            "success": success,
            "path": path,
            "steps": steps,
            "time_elapsed": time_elapsed,
            "distance_to_goal": observations.get("distance_to_goal", 0.0)
        }
        
        # 保存结果到文件（保留原功能）
        output_dir = config.INFERENCE.OUTPUT_DIR
        import os
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump(results, f, indent=2)
        
        # 关闭环境
        env.close()
        
        # 按需返回结果
        if return_result:
            return results
        return None
    