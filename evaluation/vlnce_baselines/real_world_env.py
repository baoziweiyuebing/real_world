import numpy as np
import quaternion
import cv2
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation  # 用于处理旋转
import threading
# from collections import Queue
# from collections import deque
from queue import Queue
import time
import os
from datetime import datetime


class RealWorld_Env:
    # def __init__(self, args):
    def __init__(self, args, sport_client=None, state_sub=None): # 新增参数
        self.args = args
        self.episode_over = False
        self.num_envs=1
        self.number_of_episodes=[1]
        self.highstate = None
        self.last_position = None
        self.last_rotation = None

        # # 新增：保存机器人客户端和状态订阅器
        # self.sport_client = sport_client
        # self.state_sub = state_sub

        # ---------------- 相机配置 ----------------
        self.rs_pipeline = rs.pipeline()
        config = rs.config()
        # 根据你的相机调整分辨率和帧率
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        self.profile = self.rs_pipeline.start(config)

        # 创建一个对齐对象，将深度图与彩色图对齐
        self.align = rs.align(rs.stream.color)

        # --- 3. 设置多线程数据交换 ---
        self.latest_obs = Queue(maxsize=1)  # 使用队列保证数据最新
        self.latest_pose = None
        self.shutdown_event = threading.Event()

        # 图像保存设置
        self.save_images = getattr(args, 'save_images', False)
        self.save_interval = getattr(args, 'save_interval', 10)  # 每10帧保存一次
        self.save_video = getattr(args, 'save_video', False)  # 是否保存为视频
        self.video_fps = getattr(args, 'video_fps', 10)  # 视频帧率
        self.frame_count = 0
        self.video_writer = None
        self.depth_video_writer = None

        if self.save_images:
            # 创建保存目录
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.save_dir = os.path.join("saved_images", f"realsense_{timestamp}")
            os.makedirs(self.save_dir, exist_ok=True)
            os.makedirs(os.path.join(self.save_dir, "rgb"), exist_ok=True)
            os.makedirs(os.path.join(self.save_dir, "depth"), exist_ok=True)
            print(f"图像将保存到: {self.save_dir}")

            # 初始化视频写入器
            if self.save_video:
                self._init_video_writers()

        # 启动后台传感器和定位线程
        self.sensor_thread = threading.Thread(target=self._sensor_loop)
        self.sensor_thread.start()

        print("真实世界环境已初始化。")

    # 已实现
    def seed(self, seed):
        return

    def _sensor_loop(self):
        """
        这个函数在后台线程中运行，持续获取传感器数据和位姿。
        """
        # 定义视频编码器和VideoWriter对象
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 'mp4v'是比较通用的mp4编码
            out = cv2.VideoWriter('output.mp4', fourcc, 15, (640, 480))
            while not self.shutdown_event.is_set():
                try:
                    # 等待一整套连贯的帧：深度、彩色、IMU、位姿
                    frames = self.rs_pipeline.wait_for_frames()

                    # --- 获取对齐后的图像帧 ---
                    aligned_frames = self.align.process(frames)
                    depth_frame = aligned_frames.get_depth_frame()
                    color_frame = aligned_frames.get_color_frame()

                    if not depth_frame or not color_frame:
                        continue

                    # --- 数据转换 ---
                    rgb_image = np.asanyarray(color_frame.get_data())
                    depth_image = np.asanyarray(depth_frame.get_data())

                    # 写入视频
                    out.write(rgb_image)

                    # 深度单位转换为米
                    depth_in_meters = depth_image.astype(
                        np.float32) * self.profile.get_device().first_depth_sensor().get_depth_scale()


                    # 保存原始图像（可选）
                    if self.save_images and self.frame_count % self.save_interval == 0:
                        self._save_images(rgb_image, depth_image, self.frame_count)

                    # 保存到视频（如果启用）
                    if self.save_video and self.video_writer is not None:
                        self._write_video_frame(rgb_image, depth_image)

                    self.frame_count += 1

                    # # 更新机器人状态（新增）
                    # self.highstate = self._get_robot_state()

                    # 将处理好的数据放入队列
                    obs_data = {
                        'rgb': cv2.resize(rgb_image,(512,512)),
                        'depth': cv2.resize(depth_in_meters,(256,256)),
                    }

                    if self.latest_obs.full():
                        self.latest_obs.get_nowait()  # 如果队列满了，丢弃旧数据
                    self.latest_obs.put(obs_data)

                except RuntimeError as e:
                    print(f"RealSense 运行时错误: {e}")
                    time.sleep(0.1)
        finally:
            print("录制结束，释放资源。")
            self.rs_pipeline.stop()
            out.release()

    # def _get_robot_state(self):
    #     """获取最新的机器人状态（新增）"""
    #     if hasattr(self, 'state_sub') and self.state_sub is not None:
    #         return get_state()  # 调用Unigoal_Action_Mapping中的get_state
    #     return None

    def _save_images(self, rgb_image, depth_image, frame_num):
        """保存RGB和深度图像到文件"""
        try:
            # 保存RGB图像
            rgb_filename = os.path.join(self.save_dir, "rgb", f"rgb_{frame_num:06d}.jpg")
            cv2.imwrite(rgb_filename, rgb_image)

            # 保存深度图像（转换为16位PNG以保持精度）
            depth_filename = os.path.join(self.save_dir, "depth", f"depth_{frame_num:06d}.png")
            cv2.imwrite(depth_filename, depth_image.astype(np.uint16))

            # 可选：保存深度图像的可视化版本
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            depth_vis_filename = os.path.join(self.save_dir, "depth", f"depth_vis_{frame_num:06d}.jpg")
            cv2.imwrite(depth_vis_filename, depth_colormap)

            if frame_num % 100 == 0:  # 每100帧打印一次进度
                print(f"已保存第 {frame_num} 帧图像")

        except Exception as e:
            print(f"保存图像时出错: {e}")

    def _init_video_writers(self):
        """初始化视频写入器"""
        try:
            # RGB视频文件路径
            rgb_video_path = os.path.join(self.save_dir, "rgb_video.mp4")
            depth_video_path = os.path.join(self.save_dir, "depth_video.mp4")

            # 获取图像尺寸（假设640x480，实际应该从RealSense获取）
            width, height = 640, 480

            # 定义编解码器和创建VideoWriter对象
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')

            self.video_writer = cv2.VideoWriter(
                rgb_video_path, fourcc, self.video_fps, (width, height)
            )

            self.depth_video_writer = cv2.VideoWriter(
                depth_video_path, fourcc, self.video_fps, (width, height)
            )

            print(f"视频将保存为: {rgb_video_path} 和 {depth_video_path}")

        except Exception as e:
            print(f"初始化视频写入器失败: {e}")
            self.video_writer = None
            self.depth_video_writer = None

    def _write_video_frame(self, rgb_image, depth_image):
        """将帧写入视频文件"""
        try:
            # 写入RGB帧
            if self.video_writer is not None:
                self.video_writer.write(rgb_image)

            # 写入深度帧（转换为彩色可视化）
            if self.depth_video_writer is not None:
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_image, alpha=0.03),
                    cv2.COLORMAP_JET
                )
                self.depth_video_writer.write(depth_colormap)

        except Exception as e:
            print(f"写入视频帧时出错: {e}")

    def _release_video_writers(self):
        """释放视频写入器资源"""
        try:
            if self.video_writer is not None:
                self.video_writer.release()
                print("RGB视频保存完成")

            if self.depth_video_writer is not None:
                self.depth_video_writer.release()
                print("深度视频保存完成")

        except Exception as e:
            print(f"释放视频写入器时出错: {e}")

    def __del__(self):
        """析构函数，确保资源正确释放"""
        try:
            # 停止传感器线程
            if hasattr(self, 'shutdown_event'):
                self.shutdown_event.set()

            # 释放视频写入器
            if hasattr(self, 'save_video') and self.save_video:
                self._release_video_writers()

            # 停止RealSense管道
            if hasattr(self, 'rs_pipeline'):
                self.rs_pipeline.stop()

        except Exception as e:
            print(f"释放资源时出错: {e}")

    # 重置环境
    def reset(self):
        # 重置状态变量
        # ['rgb', 'depth', 'instruction', 'shortest_path_sensor', 'progress']
        # observations[0]['instruction'] : {'text': 'Walk through the bedroom and out of the door. And then walk left. Continue into the bedroom with a round mirror on the wall and butterfly sculpture. ', 'tokens': [0], 'trajectory_id': '132'}
        self.episode_over = False
        self.stopped = False
        self.timestep = 0
        self.path_length = 0.0
        self.info = {}
        self.last_position = None
        self.last_rotation = None

        # 获取当前起点和朝向
        pose = self.get_agent_pose()
        self.start_height = pose['position'][1]
        self.agent_height = getattr(self.args, 'camera_height', 1.5)

        return self.get_observation()

    # 执行一步操作
    def step(self, action):
        """Function to take an action in the real environment.
        Args:
            action (dict):
                dict with following keys:
                    'action' (int): 0: stop, 1: forward, 2: left, 3: right
        Returns:
            obs (ndarray): RGBD observations (4 x H x W)
            #reward (float): amount of reward returned after previous action
            done (bool): whether the episode has ended
            info (dict): contains timestep, pose, goal category and
                         evaluation metric info
        """
        if action == 0:
            self.stopped = True

        obs = self.get_observation()

        agent_pose = self.get_agent_pose()
        camera_height = getattr(self.args, 'camera_height', 1.5)
        self.agent_height = camera_height + agent_pose['position'][1] - self.start_height


        dx, dy, do = self.get_location_change()
        # self.info['sensor_pose'] = [dx, dy, do]
        self.path_length += (dx ** 2 + dy ** 2) ** 0.5
        self.info['position']=[dx, dy, do]
        self.info['heading']=do
        self.info['stop']=self.stopped
        done = False
        if getattr(self, 'stopped', False):
            done = True

        # 计算评估指标
        # if done:
        #     metrics = self.get_metrics()
        #     self.info.update({
        #         'distance_to_goal': metrics['distance_to_goal'],
        #         'spl': metrics['spl'],
        #         'success': metrics['success'],
        #         'soft_spl': metrics['soft_spl']
        #     })

        self.timestep += 1
        # self.info['time'] = self.timestep

        return obs, '' ,done, self.info

    def get_observation(self) -> dict:
        obs_data = self.latest_obs.get()
        rgb = obs_data['rgb']
        dep = obs_data['depth']
        # go1
        # self.highstate.imu.rpy[2]
        # go2w
        # if self.highstate is not None:
        #     compass = np.array([self.highstate.imu_state.rpy[2]], dtype=np.float32)
        #     gps = np.array([self.highstate.position[0], self.highstate.position[1]], dtype=np.float32)
        # else:
        #     compass = np.array([0.], dtype=np.float32)
        #     gps = np.array([0., 0.], dtype=np.float32)
        # print(f'%%%%%%%%%%%%%%%%%%%%%%%%%%%%%compass value-self.highstate.imu.rpy is {compass}')
        # print(f'%%%%%%%%%%%%%%%%%%%%%%%%%%%%%gps_value_x is {gps[0]}, gps_value_y is {gps[1]}')

        observation = {}
        observation['rgb'] = rgb.astype(np.float32)
        observation['depth'] = dep[:, :, np.newaxis].astype(np.float32)
        observation['instruction']={
            'text':'Walk through the bedroom and out of the door. And then walk left. Continue into the bedroom with a round mirror on the wall and butterfly sculpture',
            'tokens':[0],
            'trajectory_id':'132'
        }
        observation['shortest_path_sensor']=np.array([0])
        observation['progress']=np.array([0.],dtype=np.float64)


        return observation

    # 无需实现
    def get_metrics(self):
        metrics = {}
        metrics['spl'] = 0.
        metrics['success'] = 0.
        metrics['distance_to_goal'] = 0.
        metrics['soft_spl'] = 0.
        return metrics

    def get_agent_pose(self):
        position = np.array([0., 0., 0.], dtype=np.float32)
        rotation = quaternion.quaternion(1., 0., 0., 0.)  # IMU

        if self.highstate is not None:
            # print("self.highstate.position:", self.highstate.position)
            # print("self.highstate.imu.quaternion:", self.highstate.imu.quaternion)
            print("self.highstate.imu_state.quaternion:", self.highstate.imu_state.quaternion)
            position = np.array(self.highstate.position, dtype=np.float32)
            # rotation = quaternion.quaternion(self.highstate.imu.quaternion[0],
            #                                  self.highstate.imu.quaternion[1],
            #                                  self.highstate.imu.quaternion[2],
            #                                  self.highstate.imu.quaternion[3])
            rotation = quaternion.quaternion(self.highstate.imu_state.quaternion[0],
                                             self.highstate.imu_state.quaternion[1],
                                             self.highstate.imu_state.quaternion[2],
                                             self.highstate.imu_state.quaternion[3])
        return {'position': position, 'rotation': rotation}

    def get_location_change(self):
        """通过比较前后两次位姿计算位移变化"""
        current_pos = np.array(self.highstate.position, dtype=np.float32)
        current_rot = np.array(self.highstate.imu_state.rpy[2], dtype=np.float32)

        if self.last_position is not None and self.last_rotation is not None:
            dx = current_pos[0] - self.last_position[0]
            dy = current_pos[2] - self.last_position[2]

            current_yaw = np.array([self.highstate.imu_state.rpy[2]], dtype=np.float32)
            last_yaw = self.last_rotation
            delta_o = current_yaw - last_yaw
            delta_o = delta_o[0]

            self.last_position = current_pos.copy()
            self.last_rotation = current_rot

            print(f"dx : {dx}")
            print(f"dy : {dy}")
            print(f"ddelta_o : {delta_o}")

            print(f"位置变化: dx={dx:.2f}, dy={dy:.2f}, yaw变化={delta_o:.2f}弧度")
            return dx, dy, delta_o
        else:
            # 首次调用，初始化
            self.last_position = current_pos.copy()
            self.last_rotation = current_rot
            return 0.0, 0.0, 0.0

    def close(self):
        pass
