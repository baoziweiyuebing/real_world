#!/usr/bin/env python3

import argparse
import os
import json
import random

import numpy as np
import torch
from habitat import logger
from habitat_baselines.common.baseline_registry import baseline_registry
from vlnce_baselines.config.default import get_config
from vlnce_baselines.nonlearning_agents import evaluate_agent, nonlearning_inference

import math

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-type",
        choices=["train", "eval", "inference"],
        required=True,
        help="run type of the experiment (train, eval, inference)",
    )
    parser.add_argument(
        "--exp-config",
        type=str,
        required=True,
        help="path to config yaml containing info about experiment",
    )
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )

    args = parser.parse_args()
    run_exp(**vars(args))


def run_exp(exp_config: str, run_type: str, num_chunks: int, chunk_idx: int, opts=None) -> None:
    """Runs experiment given mode and config

    Args:
        exp_config: path to config file.
        run_type: "train" or "eval.
        opts: list of strings of additional config options.
    """
    config = get_config(exp_config, opts)
    logger.info(f"config: {config}")
    logdir = "/".join(config.LOG_FILE.split("/")[:-1])
    if logdir:
        os.makedirs(logdir, exist_ok=True)
    logger.add_filehandler(config.LOG_FILE)

    random.seed(config.TASK_CONFIG.SEED)
    np.random.seed(config.TASK_CONFIG.SEED)
    torch.manual_seed(config.TASK_CONFIG.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.set_num_threads(1)

    json.dump(dict(config), open("cur_config.json", "w"), indent=4)
    # import ipdb; ipdb.set_trace()

    if run_type == "eval":
        torch.backends.cudnn.deterministic = True
        if config.EVAL.EVAL_NONLEARNING:
            evaluate_agent(config)
            return

    if run_type == "inference" and config.INFERENCE.INFERENCE_NONLEARNING:
        nonlearning_inference(config)
        return

    trainer_init = baseline_registry.get_trainer(config.TRAINER_NAME)
    assert trainer_init is not None, f"{config.TRAINER_NAME} is not supported"

    trainer = trainer_init(config, num_chunks, chunk_idx)

    if run_type == "train":
        trainer.train()
    elif run_type == "eval":
        trainer.eval()
    # elif run_type == "inference":
    #     # TODO: 执行推理并保存视频和结果
    #     # 这段代码还没跑通过，占个位置
    #     result = trainer.inference(
    #         scene_id="habitat_apt_01",
    #         instruction="移动到红色桌子旁并停止",
    #         save_video=True,
    #         save_results=True,
    #         output_dir="my_inference_results"  # 可选，不指定则自动生成
    #     )

    #     # 打印结果信息
    #     print(f"推理完成，结果已保存到: {result['output_dir']}")
    #     print(f"视频路径: {os.path.join(result['output_dir'], 'navigation_video.mp4')}")
    #     print(f"成功率: {'成功' if result['success'] else '失败'}")


if __name__ == "__main__":
    main()
