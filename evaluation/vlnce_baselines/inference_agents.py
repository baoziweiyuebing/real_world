import time
import json
from typing import Dict, Any, Optional
from habitat import Env
from habitat.core.utils import try_cv2_import
from habitat.tasks.nav.nav import NavigationEpisode

cv2 = try_cv2_import()

def nonlearning_inference(config, return_result: bool = False) -> Optional[Dict[str, Any]]:
    """
    执行非学习型智能体的推理，支持返回结果或仅保存到文件
    :param config: 推理配置
    :param return_result: 是否返回推理结果
    :return: 推理结果字典（当return_result为True时）
    """
    # 初始化环境
    env = Env(config.TASK_CONFIG)
    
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
    