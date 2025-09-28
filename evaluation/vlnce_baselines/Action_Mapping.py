import sys
import time
import math
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # 新增：导入通道初始化工具
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from queue import Queue
import threading

# for go2w
# 全局状态变量 - 用于存储msg_handler处理后的状态
latest_state = Queue(maxsize=1)  # 缓存最新的msg状态

current_action = 0
current_velocity,current_angle=0.1,math.pi/12
current_time=1
keep_running = False
last_action_time = time.time()
action_lock = threading.Lock()  # 新增锁


def init_Agent(ifname="enx607d099f16d2", topic="rt/lf/sportmodestate"):
    """初始化机器人连接和状态订阅，核心是设置msg_handler处理状态"""
    # 初始化网络通道
    ChannelFactoryInitialize(0, ifname)

    # 第二步：初始化运动客户端
    sport_client = SportClient()
    sport_client.SetTimeout(10.0)
    sport_client.Init()

    # 核心：定义msg_handler处理接收到的msg并缓存
    def msg_handler(msg: SportModeState_):
        """msg处理函数，所有状态信息都从这里获取"""
        # 仅保留最新的状态信息
        if latest_state.full():
            latest_state.get_nowait()
        # 将完整的msg存入队列，供其他函数使用
        latest_state.put(msg)
        # 可在此处添加额外的msg处理逻辑
        # print(f"msg_handler处理新状态: {msg.timestamp}")

    # update for go2w
    sport_mode_state_sub = ChannelSubscriber(topic, SportModeState_)
    sport_mode_state_sub.Init(msg_handler, 10)  # 初始化订阅者，建立与主题的连接, 10为队列大小

    return sport_client, sport_mode_state_sub


def send_action_to_Agent(action, sport_client, velocity=0.1, angle=math.pi / 12):
    """
    # action(Navila): int, 1-前进，2-左转，3-右转， 0-停止
    # action(Unigoal): int, 1-前进，2-左转，3-右转， 0-停止
    # go1
    udp, cmd: 由init_Agent初始化得到
    state: sdk.HighState, 用于接收状态数据
    # go2w
    sport_client: init_Agent 初始化得到，发送动作指令
    velocity: float, 前进速度
    angle: float, 转向角度
    """
    """发送动作指令到机器人"""
    if action == 1:
        sport_client.Move(vx=velocity, vy=0, vyaw=0)
    elif action == 2:
        sport_client.Move(vx=velocity, vy=0, vyaw=angle)
    elif action == 3:
        sport_client.Move(vx=velocity, vy=0, vyaw=-angle)
    else:
        sport_client.Move(vx=0, vy=0, vyaw=0)


def set_action(action,velocity=0.1,angle=math.pi/12,duration=1):
    """设置当前动作，更新时间戳"""
    global current_action, last_action_time,current_velocity,current_angle,current_time
    # current_action = action
    # last_action_time = time.time()
    with action_lock:  # 加锁
        current_action = action
        current_velocity=velocity
        current_angle=angle
        current_time=duration
        last_action_time = time.time()
    return current_action


def get_state():
    """从msg_handler处理后的队列中获取最新状态"""
    if not latest_state.empty():
        return latest_state.get()  # 返回完整的msg对象
    return None


def keep_sending_action(sport_client, velocity=0.1, angle=math.pi/12):
    """持续发送动作的线程函数"""
    global keep_running, current_action, last_action_time,current_velocity,current_angle,current_time
    keep_running = True
    while keep_running:
        with action_lock:
            time_since_last = time.time() - last_action_time
            action = current_action
            velocity = current_velocity
            angle = current_angle
            # print(f'time_since_last: {time_since_last}')
            # print(f'current_time: {current_time}')
            if time_since_last > current_time:
                action = 0
                # set_action(action)  # 同步更新current_action (update)
                current_action = action  # 直接更新，避免锁嵌套
                last_action_time = time.time()
            # 发送动作
        # print(f'action is {action}')
        send_action_to_Agent(action, sport_client, velocity, angle)
        # time.sleep(0.002)  # 500Hz
        # time.sleep(0.02) # 50Hz
        # time.sleep(0.1)  # 10Hz
        time.sleep(0.05) # 20Hz，根据机器人响应调整