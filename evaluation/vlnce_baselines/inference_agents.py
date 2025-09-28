import copy
import math
import os
import re
import numpy as np
import torch
import tqdm
from sympy.physics.units import velocity
from sympy.physics.units.definitions.dimension_definitions import angle

from habitat import logger
from habitat.utils.visualizations.utils import images_to_video
from habitat.utils.visualizations.utils import append_text_to_image
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from habitat_baselines.rl.ddppo.algo.ddp_utils import is_slurm_batch_job
from habitat_baselines.utils.common import batch_obs
# from llava.trl.extras.dataset_formatting import instructions_formatting_function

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
from .Action_Mapping import *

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


@baseline_registry.register_trainer(name="inferencer")
class NaVILAInferencer(BaseVLNCETrainer):

    def __init__(self, config=None, num_chunks=1, chunk_idx=0):
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx
        config.defrost()
        config.LOG_METRICS = False
        config.EVAL_SAVE_RESULTS = False
        config.freeze()

        self.agent_record_infos = {
            'images': [],
            'actions': [],
            'positions': []
        }


        super().__init__(config)
    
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


    def is_sub_task_finished(self, infos, idx_instruction, instruction, constraints=None):
        stop_reason = infos[0].get("stop_reason", "")
        if stop_reason == "reached_goal":
            return True
        return False

    # 新增：状态更新线程函数（专门调用get_state()并更新到env）


    def inference(self, new_instruction, env_id, tokenizer, model, image_processor):
        """
        执行非学习型智能体的推理，支持返回结果或仅保存到文件
        :param config: 推理配置
        :param return_result: 是否返回推理结果
        :return: 推理结果字典（当return_result为True时）
        """

        max_step = self.config.EVAL.MAX_STEPS
        
        checkpoint_path = self.config.EVAL_CKPT_PATH_DIR
        model_name = os.path.basename(os.path.normpath(checkpoint_path))

        config = self.config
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

        # 数据集在环境里构建的
        # envs = construct_envs_auto_reset_false(config, get_env_class(config.ENV_NAME))

        from .real_world_env import RealWorld_Env
        envs=RealWorld_Env({})
        observations = envs.reset()
        instructions=observations['instruction']['text']


        observations = extract_instruction_tokens([observations], self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
        

        batch = batch_obs(observations, self.device)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        stats_episodes = {}
        shutdown_event = threading.Event()  # 线程停止信号

        # 使用新的初始化函数
        sport_client, state_sub = init_Agent()

        # 2. 启动持续发送动作的线程（更新为新接口）
        action_thread = threading.Thread(target=keep_sending_action,
                                         args=(sport_client,)
                                         )

        action_thread.daemon = True
        action_thread.start()

        # 3. 启动状态更新线程：调用get_state()并更新到envs._env.highstate
        state_update_thread = threading.Thread(
            target=update_env_state,
            args=(envs, shutdown_event)  # 传入RealWorld_Env实例和停止信号
        )
        state_update_thread.daemon = True
        state_update_thread.start()
        print("Go2w状态更新线程已启动")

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

        assert envs.num_envs == 1


        # TODO: 写死子任务，跑通他

        # sub_instructions = [
        #     "Go through the bedroom, exit via the door, and then turn left.",
        #     "Continue moving forward into the bedroom that features a round mirror on the wall and a butterfly sculpture.",
        # ]

        # num_instructions = len(sub_instructions)
        # idx_instruction = 0

        

        # 用来存储拆解的多步相同的action的
        queue_actions = []

        
        cur_step = 0

        stop_flag = False

        while not stop_flag:

            # if idx_instruction >= num_instructions:
            #     print("所有子任务指令均已完成，结束当前任务")
            #     stop_flag = True
            #     break
            
            # new_instruction = sub_instructions[idx_instruction]

            cur_step += 1
            print(f"\n--- Step {cur_step}/{max_step} ---")



            if len(queue_actions) > 0:
                # queue_actions 里面有好几个连续的相同的连续动作，用于大角度转向拆解或者前进远距离的拆解
                outputs = envs.step(queue_actions[0])
                queue_actions.pop(0)

            else:
                with torch.no_grad():
                    curr_rgb = Image.fromarray(np.uint8(batch[0]["rgb"].cpu().numpy())).convert("RGB")

                    past_and_current_rgbs = past_rgbs[0] + [curr_rgb]
                    num_video_frames = model.config.num_video_frames

                    past_and_current_rgbs = sample_and_pad_images(past_and_current_rgbs, num_frames=num_video_frames)



                    instruction = new_instruction

                    print(f"\n\nInstruction: {instruction}\n\n")

                    interleaved_images = "<image>\n" * (len(past_and_current_rgbs) - 1)

                    frame_length = len(past_and_current_rgbs)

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
                        duration = [1, 2, 3]
                        #根据移动距离选择相应速度大小
                    actions_current = set_action(ACTION_MOVE_FORWARD,duration=duration[[25,50,75].index(distance)])
                    print(f'actions_current: {actions_current}')
                    outputs = envs.step(ACTION_MOVE_FORWARD)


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
                    actions_current = set_action(ACTION_TURN_LEFT, angle=degree / 15 * math.pi / 12)
                    print(f'actions_current: {actions_current}')
                    outputs = envs.step(ACTION_TURN_LEFT,)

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
                    actions_current = set_action(ACTION_TURN_RIGHT, angle=degree / 15 * math.pi / 12)
                    print(f'actions_current: {actions_current}')
                    outputs = envs.step(ACTION_TURN_RIGHT)

                    for _ in range(int(degree // 15) - 1):
                        queue_actions.append(ACTION_TURN_RIGHT)

                else:  # 0, stop
                    set_action(ACTION_STOP)
                    outputs = envs.step(cur_action)

            # 每走一步，开始观察
            observations, _, dones, infos = outputs
            observations=[observations]
            dones=[dones]
            infos=[infos]
            # import ipdb; ipdb.set_trace()
            """
            infos[0]: {'position': [1.1446900367736816, 3.4365439414978027, -9.352140426635742], 'heading': -2.356194470577892, 'stop': False}
            """


            # reset envs and observations if necessary
            # cur_img = Image.fromarray(batch[0]["rgb"].cpu().numpy()).convert("RGB")
            rgb_array = batch[0]["rgb"].cpu().numpy()

            # 1. 强制转换为 np.uint8。由于你的值已经在 0-255 范围，直接转换即可。
            rgb_array_uint8 = rgb_array.astype(np.uint8)

            # 2. 使用 PIL.Image.fromarray 创建图像
            cur_img = Image.fromarray(rgb_array_uint8).convert("RGB")
            past_rgbs[0].append(cur_img)
            self.agent_record_infos['images'].append(cur_img)
            self.agent_record_infos['actions'].append(cur_action)
            cur_position = infos[0].get('position', [0.0, 0.0, 0.0])
            cur_position = [round(kkk, 3) for kkk in cur_position]
            self.agent_record_infos['positions'].append(cur_position)

            if len(config.VIDEO_OPTION) > 0:
                frame = observations_to_image(observations[0], infos[0])
                frame = append_text_to_image(frame, instructions)
                rgb_frames[0].append(frame)

            if cur_step >= max_step:
                print(f"达到最大步数 {max_step}，强制结束当前任务")
                stop_flag = True
            
            if dones[0] or stop_flag:
                stop_flag = True

                ep_id = 1
                stats_episodes[ep_id] = infos[0]
                observations[0] = envs.reset_at(0)[0]
                past_rgbs[0] = []

                # 保存当前任务的图像和动作等信息到文件夹
                episode_output_dir = os.path.join(config.RESULTS_DIR, "episode_outputs")
                os.makedirs(episode_output_dir, exist_ok=True)
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                episode_dir = os.path.join(episode_output_dir, f"episode_{ep_id}_{timestamp}")
                os.makedirs(episode_dir, exist_ok=True)
                # 保存图像
                for idx, img in enumerate(self.agent_record_infos['images']):
                    img.save(os.path.join(episode_dir, f"step_{idx:03d}.png"))
                # 保存动作
                with open(os.path.join(episode_dir, "actions.txt"), "w") as f:
                    for idx, action in enumerate(self.agent_record_infos['actions']):
                        f.write(f"Step {idx:03d}: {ACTION_ID_TO_NAME[action]}\n")
                # 保存位置
                with open(os.path.join(episode_dir, "positions.txt"), "w") as f:
                    for idx, position_lst in enumerate(self.agent_record_infos['positions']):
                        f.write(f"Step {idx:03d}: Position (x, y, angle): {position_lst}\n")
                
                # 清空记录
                self.agent_record_infos = {
                    'images': [],
                    'actions': [],
                    'positions': []
                }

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
                    from datetime import datetime
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    video_name = f'inference_demo_{timestamp}_{ep_id}'
                    images_to_video(rgb_frames[0], config.VIDEO_DIR, video_name, fps=4)
                    if 'top_down_map_vlnce' in stats_episodes[ep_id]:
                        del stats_episodes[ep_id]["top_down_map_vlnce"]
                    rgb_frames[0] = []

            
            
            # 如果当前指令已经完成，切换到下一个子任务指令
            # TODO: infos 应该传哪些内容呢？
            # if self.is_sub_task_finished(infos, idx_instruction, new_instruction):
            #     idx_instruction += 1
            #     if idx_instruction < num_instructions:
            #         new_instruction = sub_instructions[idx_instruction]
            #         print(f"切换到下一个子任务指令: {new_instruction}")
            #     else:
            #         print("所有子任务指令均已完成，继续执行当前指令直到任务结束")
                
            
            
            observations = extract_instruction_tokens(
                observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
            )
            batch = batch_obs(observations, self.device)

            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

            envs_to_pause = []
            # 如果只有一个 episode 的话，那返回的还是第一个 episode
            # next_episodes = envs.current_episodes()
            # import ipdb; ipdb.set_trace();
            # print(next_episodes)
            #
            # if next_episodes[0].episode_id in stats_episodes:
            #     envs_to_pause.append(0)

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
        
        return 1
def update_env_state(env, shutdown_event):
    """
    在后台线程中持续调用get_state()，将最新状态赋值给env.highstate
    :param env: RealWorld_Env实例（envs._env）
    :param shutdown_event: 线程停止信号
    """
    while not shutdown_event.is_set():
        try:
            # 1. 调用Unigoal_Action_Mapping.py的get_state()获取最新状态
            latest_robot_state = get_state()
            # 2. 将状态赋值给env的highstate（复用原结构，无需改real_world_env.py）
            if latest_robot_state is not None:
                env.highstate = latest_robot_state
                # envs._env.highstate = state
            # 3. 控制状态更新频率（100Hz，与机器人状态发布频率匹配）
            time.sleep(0.01)
        except Exception as e:
            print(f"状态更新线程错误: {e}")
            time.sleep(0.1)