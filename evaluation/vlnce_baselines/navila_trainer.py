import copy
import gc
import json
import os
import random
import re
import sys
import time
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
from vlnce_baselines.actions import *

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model


def sample_and_pad_images(images, num_frames=8, width=512, height=512):
    frames = copy.deepcopy(images)

    if len(frames) < num_frames:
        padding_frames = num_frames - len(frames)
        while len(frames) < num_frames:
            frames.insert(0, Image.new("RGB", (width, height), color=(0, 0, 0)))
    else:
        padding_frames = 0

    latest_frame = frames[-1]
    sampled_indices = np.linspace(0, len(frames) - 1, num=num_frames - 1, endpoint=False, dtype=int)
    sampled_frames = [frames[i] for i in sampled_indices] + [latest_frame]

    return sampled_frames


@baseline_registry.register_trainer(name="navila")
class NaVILATrainer(BaseVLNCETrainer):
    def __init__(self, config=None, num_chunks=1, chunk_idx=0):
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx

        super().__init__(config)

    def _make_dirs(self) -> None:
        if self.config.EVAL.SAVE_RESULTS:
            self._make_results_dir()

    def train(self) -> None:
        raise NotImplementedError

    def _eval_checkpoint(
        self,
        checkpoint_path: str,
        writer: TensorboardWriter,
    ) -> None:
        """Evaluates a single checkpoint.

        Args:
            checkpoint_path: path of checkpoint
            writer: tensorboard writer object
        """
        logger.info(f"checkpoint_path: {checkpoint_path}")

        # build model
        model_name = os.path.basename(os.path.normpath(checkpoint_path))
        tokenizer, model, image_processor, context_len = load_pretrained_model(checkpoint_path, model_name)
        model = model.cuda()

        config = self.config.clone()
        split = config.EVAL.SPLIT

        config.defrost()
        config.TASK_CONFIG.DATASET.SPLIT = split
        config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        config.TASK_CONFIG.DATASET.LANGUAGES = config.EVAL.LANGUAGES
        config.TASK_CONFIG.TASK.NDTW.SPLIT = split
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        config.TASK_CONFIG.DATASET.NUM_CHUNKS = self.num_chunks
        config.TASK_CONFIG.DATASET.CHUNK_IDX = self.chunk_idx
        config.RESULTS_DIR = os.path.join(
            config.RESULTS_DIR, model_name, config.TASK_CONFIG.DATASET.TYPE, config.TASK_CONFIG.DATASET.SPLIT
        )
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        config.VIDEO_DIR = os.path.join(config.RESULTS_DIR, "videos")
        config.use_pbar = not is_slurm_batch_job()

        # 因为这里 VIDEO_OPTION = ["disk"]，所以需要俯视图的视角画图
        if len(config.VIDEO_OPTION) > 0:
            config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")

        config.freeze()

        if config.EVAL.SAVE_RESULTS:
            fname = os.path.join(
                config.RESULTS_DIR,
                f"{split}_{self.num_chunks}-{self.chunk_idx}.json",
            )
            print(f'\n\nWarning: Rerun {fname} results !!!\n\n')
            # if os.path.exists(fname):
            #     logger.info("skipping -- evaluation exists.")
            #     return

        # 数据集在环境里构建的
        envs = construct_envs_auto_reset_false(config, get_env_class(config.ENV_NAME))
        observations = envs.reset()
        # import ipdb; ipdb.set_trace()
        # ipdb> [k for k in observations[0].keys()]
        # ['rgb', 'depth', 'instruction', 'shortest_path_sensor', 'progress']
        # observations[0]['instruction'] : {'text': 'Walk through the bedroom and out of the door. And then walk left. Continue into the bedroom with a round mirror on the wall and butterfly sculpture. ', 'tokens': [0], 'trajectory_id': '132'}
        
        # self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID 是 'instruction'
        # 这里会把 instruction 那个字典，变成 token 里的 token_id 列表，方便后面转为 tensor 统一处理
        # 其实这个 token_id 后面也没用到，就用了 RGB
        observations = extract_instruction_tokens(observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
        # import ipdb; ipdb.set_trace()

        batch = batch_obs(observations, self.device)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        stats_episodes = {}

        past_rgbs = [[] for _ in range(envs.num_envs)]
        rgb_frames = [[] for _ in range(envs.num_envs)]  # this is for visualization, contains text and map

        if len(config.VIDEO_OPTION) > 0:
            os.makedirs(config.VIDEO_DIR, exist_ok=True)

        num_eps = sum(envs.number_of_episodes) # 测试的episode个数
        # import ipdb; ipdb.set_trace()

        if config.EVAL.EPISODE_COUNT > -1:
            num_eps = min(config.EVAL.EPISODE_COUNT, num_eps)

        pbar = tqdm.tqdm(total=num_eps) if config.use_pbar else None
        log_str = (
            f"[Ckpt: {checkpoint_path}]" " [Episodes evaluated: {evaluated}/{total}]" " [Time elapsed (s): {time}]"
        )
        start_time = time.time()

        # 只能跑一个 envs
        assert envs.num_envs == 1

        # 用来存储拆解的多步相同的action的
        queue_actions = []

        while envs.num_envs > 0 and len(stats_episodes) < num_eps:

            current_episodes = envs.current_episodes()
            # current_episodes = [VLNExtendedEpisode(episode_id='36', scene_id='data/inference_scene_datasets/mp3d/TbHJrupSAjP/TbHJrupSAjP.glb', start_position=[1.1446900367736816, 3.4365439414978027, -9.352140426635742], start_rotation=[-0.0, 0.8660254037844385, -0.0, -0.5000000000000002], info={'geodesic_distance': 7.18794059753418}, _shortest_path_cache=<habitat_sim._ext.habitat_sim_bindings.MultiGoalShortestPath object at 0x7fc9e6f44a30>, start_room=None, shortest_paths=None, goals=[NavigationGoal(position=[2.638849973678589, 3.4244003295898438, -2.374039888381958], radius=3.0)], reference_path=[[1.1446900367736816, 3.4365439414978027, -9.352140426635742], [2.124690055847168, 3.493797779083252, -9.706689834594727], [1.8453099727630615, 3.600543260574341, -7.446040153503418], [2.1461100578308105, 3.5395541191101074, -6.301770210266113], [2.1451499462127686, 3.560312509536743, -5.003729820251465], [2.3382298946380615, 3.487471103668213, -3.7762300968170166], [2.638849973678589, 3.4244003295898438, -2.374039888381958]], instruction=InstructionData(instruction_text='Walk through the bedroom and out of the door. And then walk left. Continue into the bedroom with a round mirror on the wall and butterfly sculpture. ', instruction_tokens=[0]), trajectory_id='132')]
            # import ipdb; ipdb.set_trace();

            if len(queue_actions) > 0:
                # queue_actions 里面有好几个连续的相同的连续动作，用于大角度转向拆解或者前进远距离的拆解
                outputs = envs.step([queue_actions[0]])
                queue_actions.pop(0)

            else:
                with torch.no_grad():
                    curr_rgb = Image.fromarray(np.uint8(batch[0]["rgb"].cpu().numpy())).convert("RGB")

                    past_and_current_rgbs = past_rgbs[0] + [curr_rgb]
                    num_video_frames = model.config.num_video_frames
                    # print(f"num_video_frames: {num_video_frames}") # 8
                    # import ipdb; ipdb.set_trace()

                    past_and_current_rgbs = sample_and_pad_images(past_and_current_rgbs, num_frames=num_video_frames)

                    instruction = current_episodes[0].instruction.instruction_text

                    interleaved_images = "<image>\n" * (len(past_and_current_rgbs) - 1)

                    frame_length = len(past_and_current_rgbs)
                    # print(f"input frame length {frame_length}")

                    question = (
                        f"Imagine you are a robot programmed for navigation tasks. You have been given a video "
                        f'of historical observations {interleaved_images}, and current observation <image>\n. Your assigned task is: "{instruction}" '
                        f"Analyze this series of images to decide your next action, which could be turning left or right by a specific "
                        f"degree, moving forward a certain distance, or stop if the task is completed."
                    )

                    conv_mode = "llama_3"
                    conv = conv_templates[conv_mode].copy()
                    conv.append_message(conv.roles[0], question)
                    conv.append_message(conv.roles[1], None)
                    prompt = conv.get_prompt()

                    images_tensor = process_images(past_and_current_rgbs, image_processor, model.config).to(
                        model.device, dtype=torch.float16
                    )
                    input_ids = (
                        tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                        .unsqueeze(0)
                        .cuda()
                    )

                    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                    keywords = [stop_str]
                    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

                    with torch.inference_mode():
                        output_ids = model.generate(
                            input_ids,
                            images=images_tensor.half().cuda(),
                            do_sample=False,
                            temperature=0.0,
                            max_new_tokens=32,
                            use_cache=True,
                            stopping_criteria=[stopping_criteria],
                            pad_token_id=tokenizer.eos_token_id,
                        )

                    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
                    outputs = outputs.strip()

                    if outputs.endswith(stop_str):
                        outputs = outputs[: -len(stop_str)]
                    outputs = outputs.strip()
                    print(f"\n\nModel generation outputs: {outputs}")
                    """
                    outputs: The next action is move forward 75 cm.
                    outputs: The next action is turn left 15 degree.
                    outputs: The next action is turn right 15 degree.
                    outputs: I think I should stop because I have finished the instruction.
                    """

                    # Define the regex patterns for each action
                    patterns = {
                        ACTION_STOP: re.compile(r"\bstop\b", re.IGNORECASE),
                        ACTION_MOVE_FORWARD: re.compile(r"\bis move forward\b", re.IGNORECASE),
                        ACTION_TURN_LEFT: re.compile(r"\bis turn left\b", re.IGNORECASE),
                        ACTION_TURN_RIGHT: re.compile(r"\bis turn right\b", re.IGNORECASE),
                    }

                    # Function to map a string to an action integer
                    def map_string_to_action(s):
                        for action, pattern in patterns.items():
                            if pattern.search(s):
                                return action
                        return None  # Return None if no match is found

                    try:
                        cur_action = map_string_to_action(outputs)
                    except:
                        cur_action = ACTION_MOVE_FORWARD

                    print(f"cur_action: {ACTION_ID_TO_NAME[cur_action]}")

                if cur_action == ACTION_MOVE_FORWARD:
                    try:
                        match = re.search(r"move forward (\d+) cm", outputs)
                        distance = int(match.group(1))
                    except:
                        distance = 25
                    if (distance % 25) != 0:
                        distance = min([25, 50, 75], key=lambda x: abs(x - distance))
                    outputs = envs.step([ACTION_MOVE_FORWARD])

                    for _ in range(int(distance // 25) - 1):
                        queue_actions.append(ACTION_MOVE_FORWARD)

                elif cur_action == ACTION_TURN_LEFT:
                    try:
                        match = re.search(r"turn left (\d+) degree", outputs)
                        degree = int(match.group(1))
                    except:
                        degree = 15
                    if (degree % 15) != 0:
                        degree = min([15, 30, 45], key=lambda x: abs(x - degree))
                    outputs = envs.step([ACTION_TURN_LEFT])

                    for _ in range(int(degree // 15) - 1):
                        queue_actions.append(ACTION_TURN_LEFT)

                elif cur_action == ACTION_TURN_RIGHT:
                    try:
                        match = re.search(r"turn right (\d+) degree", outputs)
                        degree = int(match.group(1))
                    except:
                        degree = 15
                    if (degree % 15) != 0:
                        degree = min([15, 30, 45], key=lambda x: abs(x - degree))
                    outputs = envs.step([ACTION_TURN_RIGHT])

                    for _ in range(int(degree // 15) - 1):
                        queue_actions.append(ACTION_TURN_RIGHT)

                else:  # 0, stop
                    outputs = envs.step([cur_action])

            # 每走一步，开始观察
            observations, _, dones, infos = [list(x) for x in zip(*outputs)]
            # observations[0] 的 keys ['rgb', 'depth', 'instruction', 'shortest_path_sensor', 'progress']
            # dones: [False] or [True]
            """
            infos [{'distance_to_goal': 7.18794059753418, 'success': 0.0, 'spl': 0.0, 'ndtw': 0.3457310169237625, 'path_length': 0.0, 'oracle_success': 0.0, 'steps_taken': 1.0, 'oracle_spl': 0.0, 'top_down_map_vlnce': {'map': array([[0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       ...,
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0]], dtype=uint8), 'fog_of_war_mask': array([[0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       ...,
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 0, ..., 0, 0, 0]], dtype=uint8), 'agent_map_coord': (285, 455), 'agent_angle': 0.785398183011901, 'bounds': {'lower': array([ -5.77249 ,  -2.7756  , -13.687768], dtype=float32), 'upper': array([9.773885 , 8.5683155, 1.937618 ], dtype=float32)}, 'meters_per_px': 0.015182007104158401}}]
            """
            # import ipdb; ipdb.set_trace();

            # reset envs and observations if necessary
            for i in range(envs.num_envs):
                past_rgbs[i].append(Image.fromarray(batch[0]["rgb"].cpu().numpy()).convert("RGB"))

                if len(config.VIDEO_OPTION) > 0:
                    frame = observations_to_image(observations[i], infos[i])
                    frame = append_text_to_image(frame, current_episodes[i].instruction.instruction_text)
                    rgb_frames[i].append(frame)

                if not dones[i]:
                    continue

                ep_id = current_episodes[i].episode_id
                stats_episodes[ep_id] = infos[i]
                observations[i] = envs.reset_at(i)[0]
                past_rgbs[i] = []

                if config.use_pbar:
                    pbar.update()
                else:
                    logger.info(
                        log_str.format(
                            evaluated=len(stats_episodes),
                            total=num_eps,
                            time=round(time.time() - start_time),
                        )
                    )

                if len(config.VIDEO_OPTION) > 0:
                    generate_video(
                        video_option=config.VIDEO_OPTION,
                        video_dir=config.VIDEO_DIR,
                        images=rgb_frames[i],
                        episode_id=ep_id,
                        checkpoint_idx="0",
                        metrics={"spl": stats_episodes[ep_id]["spl"]},
                        tb_writer=writer,
                    )
                    del stats_episodes[ep_id]["top_down_map_vlnce"]
                    rgb_frames[i] = []

            observations = extract_instruction_tokens(
                observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
            )
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

            envs_to_pause = []
            # 如果只有一个 episode 的话，那返回的还是第一个 episode
            next_episodes = envs.current_episodes()
            # import ipdb; ipdb.set_trace();
            # print(next_episodes)

            for i in range(envs.num_envs):
                if next_episodes[i].episode_id in stats_episodes:
                    envs_to_pause.append(i)

            (envs, batch, rgb_frames,) = self._pause_envs(
                envs_to_pause,
                envs,
                batch,
                rgb_frames,
            )

        # while 结束 关闭环境；如果是多次任务推理场景，可能不能关闭环境，得等所有结束了才行
        envs.close()
        if config.use_pbar:
            pbar.close()

        if config.EVAL.SAVE_RESULTS:
            with open(fname, "w") as f:
                json.dump(stats_episodes, f, indent=4)

    @staticmethod
    def _pause_envs(
        envs_to_pause,
        envs,
        batch,
        rgb_frames=None,
    ):
        # pausing envs with no new episode
        if len(envs_to_pause) > 0:
            state_index = list(range(envs.num_envs))
            for idx in reversed(envs_to_pause):
                state_index.pop(idx)
                envs.pause_at(idx)

            # indexing along the batch dimensions
            for k, v in batch.items():
                batch[k] = v[state_index]

            if rgb_frames is not None:
                rgb_frames = [rgb_frames[i] for i in state_index]

        return (
            envs,
            batch,
            rgb_frames,
        )

    def eval(self) -> None:
        self.device = (
            torch.device("cuda", self.config.TORCH_GPU_ID) if torch.cuda.is_available() else torch.device("cpu")
        )
        if "tensorboard" in self.config.VIDEO_OPTION:
            assert len(self.config.TENSORBOARD_DIR) > 0, "Must specify a tensorboard directory for video display"
            os.makedirs(self.config.TENSORBOARD_DIR, exist_ok=True)
        if "disk" in self.config.VIDEO_OPTION:
            assert len(self.config.VIDEO_DIR) > 0, "Must specify a directory for storing videos on disk"

        with TensorboardWriter(self.config.TENSORBOARD_DIR, flush_secs=self.flush_secs) as writer:
            if os.path.isdir(self.config.EVAL_CKPT_PATH_DIR):
                self._eval_checkpoint(
                    self.config.EVAL_CKPT_PATH_DIR,
                    writer,
                )
    
    # TODO: 这段代码纯是框架，还没跑通过，先占个位
    # def inference(self, scene_id: str, instruction: str, save_video: bool = True, save_results: bool = True, output_dir: str = None) -> dict:
    #     """
    #     带视频和结果保存功能的纯推理接口
    #     :param scene_id: 目标场景ID
    #     :param instruction: 导航指令
    #     :param save_video: 是否保存视频
    #     :param save_results: 是否保存结果
    #     :param output_dir: 输出目录，默认自动生成
    #     :return: 包含路径、动作序列、成功率等的结果字典
    #     """
    #     import time
    #     import json
    #     import os
    #     from datetime import datetime
    #     from habitat.utils.visualizations.utils import images_to_video
        
    #     # 记录开始时间
    #     start_time = time.time()
        
    #     # 1. 加载模型（复用 eval 中的模型加载逻辑）
    #     model_path = self.config.EVAL_CKPT_PATH_DIR
    #     model_name = os.path.basename(os.path.normpath(model_path))
    #     tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, model_name)
    #     model = model.cuda()

    #     # 2. 配置推理环境
    #     config = self.config.clone()
    #     config.defrost()
        
    #     # 设置自定义场景ID
    #     config.TASK_CONFIG.SCENE = scene_id
        
    #     # 禁用数据集依赖
    #     config.TASK_CONFIG.DATASET.SPLIT = ""
    #     config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        
    #     # 配置视频保存
    #     if save_video:
    #         config.VIDEO_OPTION = ["disk"]  # 启用视频保存到磁盘
    #     else:
    #         config.VIDEO_OPTION = []
            
    #     # 配置结果保存
    #     config.EVAL.SAVE_RESULTS = save_results
        
    #     # 禁用自动重置和随机化
    #     config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    #     config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        
    #     # 配置输出目录
    #     if output_dir is None:
    #         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #         output_dir = os.path.join("inference_results", f"{scene_id}_{timestamp}")
    #     config.OUTPUT_DIR = output_dir
    #     os.makedirs(output_dir, exist_ok=True)
        
    #     config.use_pbar = False
    #     config.freeze()

    #     # 3. 构建单环境实例
    #     envs = construct_envs_auto_reset_false(config, get_env_class(config.ENV_NAME))
    #     envs.current_episodes()[0].instruction.instruction_text = instruction
    #     observations = envs.reset()
    #     observations = extract_instruction_tokens(
    #         observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID
    #     )
    #     batch = batch_obs(observations, self.device)
    #     batch = apply_obs_transforms_batch(batch, self.obs_transforms)

    #     # 4. 初始化推理状态变量
    #     past_rgbs = [[] for _ in range(envs.num_envs)]
    #     action_sequence = []
    #     path_coords = []
    #     success = False
    #     steps = 0
    #     queue_actions = []
    #     video_frames = []  # 存储视频帧

    #     # 5. 执行推理循环
    #     while envs.num_envs > 0:
    #         current_episodes = envs.current_episodes()
    #         steps += 1

    #         # 记录当前位置
    #         if "position" in observations[0]:
    #             path_coords.append(observations[0]["position"].tolist())
                
    #         # 保存视频帧
    #         if save_video and "rgb" in observations[0]:
    #             video_frames.append(observations[0]["rgb"])

    #         # 处理动作队列
    #         if len(queue_actions) > 0:
    #             action = queue_actions.pop(0)
    #             outputs = envs.step([action])
    #             action_sequence.append(action)
    #         else:
    #             # 生成下一步动作（复用 eval 中的LLM推理逻辑）
    #             with torch.no_grad():
    #                 # 处理当前视觉观测
    #                 curr_rgb = Image.fromarray(np.uint8(batch[0]["rgb"].cpu().numpy())).convert("RGB")
    #                 past_and_current_rgbs = past_rgbs[0] + [curr_rgb]
    #                 num_video_frames = model.config.num_video_frames
    #                 past_and_current_rgbs = sample_and_pad_images(past_and_current_rgbs, num_frames=num_video_frames)

    #                 # 构建LLM提示词
    #                 interleaved_images = "<image>\n" * (len(past_and_current_rgbs) - 1)
    #                 question = (
    #                     f"Imagine you are a robot programmed for navigation tasks. You have been given a video "
    #                     f'of historical observations {interleaved_images}, and current observation <image>\n. Your assigned task is: "{instruction}" '
    #                     f"Analyze this series of images to decide your next action, which could be turning left or right by a specific "
    #                     f"degree, moving forward a certain distance, or stop if the task is completed."
    #                 )

    #                 # LLM对话模板和输入处理
    #                 conv_mode = "llama_3"
    #                 conv = conv_templates[conv_mode].copy()
    #                 conv.append_message(conv.roles[0], question)
    #                 conv.append_message(conv.roles[1], None)
    #                 prompt = conv.get_prompt()

    #                 # 图像和文本编码
    #                 images_tensor = process_images(past_and_current_rgbs, image_processor, model.config).to(
    #                     model.device, dtype=torch.float16
    #                 )
    #                 input_ids = (
    #                     tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    #                     .unsqueeze(0)
    #                     .cuda()
    #                 )

    #                 # LLM生成动作指令
    #                 stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    #                 stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    #                 with torch.inference_mode():
    #                     output_ids = model.generate(
    #                         input_ids,
    #                         images=images_tensor.half().cuda(),
    #                         do_sample=False,
    #                         temperature=0.0,
    #                         max_new_tokens=32,
    #                         use_cache=True,
    #                         stopping_criteria=[stopping_criteria],
    #                         pad_token_id=tokenizer.eos_token_id,
    #                     )
    #                 outputs_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    #                 if outputs_text.endswith(stop_str):
    #                     outputs_text = outputs_text[: -len(stop_str)].strip()

    #                 # 解析动作
    #                 patterns = {
    #                     0: re.compile(r"\bstop\b", re.IGNORECASE),
    #                     1: re.compile(r"\bmov(e|ing) forward\b", re.IGNORECASE),
    #                     2: re.compile(r"\bturn(ing)? left\b", re.IGNORECASE),
    #                     3: re.compile(r"\bturn(ing)? right\b", re.IGNORECASE),
    #                 }
    #                 def map_to_action(s):
    #                     for action, pattern in patterns.items():
    #                         if pattern.search(s):
    #                             return action
    #                     return 1  # 默认前进
    #                 action = map_to_action(outputs_text)
    #                 action_sequence.append(action)

    #                 # 处理连续动作
    #                 if action == 1:  # 前进
    #                     try:
    #                         match = re.search(r"move forward (\d+) cm", outputs_text)
    #                         distance = int(match.group(1))
    #                     except:
    #                         distance = 25
    #                     distance = min([25, 50, 75], key=lambda x: abs(x - distance))
    #                     queue_actions = [1] * (int(distance // 25) - 1)
    #                     outputs = envs.step([1])
    #                 elif action == 2:  # 左转
    #                     try:
    #                         match = re.search(r"turn left (\d+) degree", outputs_text)
    #                         degree = int(match.group(1))
    #                     except:
    #                         degree = 15
    #                     degree = min([15, 30, 45], key=lambda x: abs(x - degree))
    #                     queue_actions = [2] * (int(degree // 15) - 1)
    #                     outputs = envs.step([2])
    #                 elif action == 3:  # 右转
    #                     try:
    #                         match = re.search(r"turn right (\d+) degree", outputs_text)
    #                         degree = int(match.group(1))
    #                     except:
    #                         degree = 15
    #                     degree = min([15, 30, 45], key=lambda x: abs(x - degree))
    #                     queue_actions = [3] * (int(degree // 15) - 1)
    #                     outputs = envs.step([3])
    #                 else:  # 停止
    #                     outputs = envs.step([0])

    #         # 处理环境输出
    #         observations, _, dones, infos = [list(x) for x in zip(*outputs)]

    #         # 检查是否完成
    #         if dones[0] or action == 0:
    #             success = infos[0].get("success", False) if "success" in infos[0] else (action == 0)
    #             break

    #         # 更新历史帧和批量观测
    #         past_rgbs[0].append(Image.fromarray(batch[0]["rgb"].cpu().numpy()).convert("RGB"))
    #         observations = extract_instruction_tokens(
    #             observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID
    #         )
    #         batch = batch_obs(observations, self.device)
    #         batch = apply_obs_transforms_batch(batch, self.obs_transforms)

    #     # 保存视频
    #     if save_video and video_frames:
    #         video_path = os.path.join(output_dir, "navigation_video.mp4")
    #         images_to_video(video_frames, video_path, fps=10)  # 10fps的视频
            
    #     # 清理环境
    #     envs.close()

    #     # 整理结果
    #     result = {
    #         "scene_id": scene_id,
    #         "instruction": instruction,
    #         "success": success,
    #         "steps": steps,
    #         "action_sequence": action_sequence,
    #         "path_coords": path_coords,
    #         "execution_time": time.time() - start_time,
    #         "output_dir": output_dir
    #     }
        
    #     # 保存结果到JSON文件
    #     if save_results:
    #         result_path = os.path.join(output_dir, "inference_result.json")
    #         with open(result_path, "w", encoding="utf-8") as f:
    #             json.dump(result, f, indent=2, ensure_ascii=False)
        
    #     return result
    
