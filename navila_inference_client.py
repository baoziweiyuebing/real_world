import requests
import json

class NavilaInferenceClient:
    def __init__(self, service_url: str):
        """
        初始化推理服务客户端
        :param service_url: 推理服务的基础URL，如 "http://localhost:8000"
        """
        self.service_url = service_url
        self.infer_endpoint = f"{service_url}/infer"
        
        # 检查服务是否可用
        try:
            response = requests.get(f"{service_url}/docs")
            if response.status_code != 200:
                raise ConnectionError("推理服务未正常运行")
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"无法连接到推理服务: {str(e)}")

    def send_inference_request(self, instruction: str, env_id: str) -> dict:
        """
        发送推理请求到服务端
        :param instruction: 自然语言指令
        :param env_id: 仿真环境ID
        :return: 推理结果字典
        """
        # 构建请求数据
        payload = {
            "instruction": instruction,
            "env_id": env_id
        }
        
        try:
            # 发送POST请求
            response = requests.post(
                self.infer_endpoint,
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload),
                timeout=300  # 推理可能耗时较长，设置较长超时时间
            )
            
            # 检查响应状态
            if response.status_code == 200:
                return response.json()
            else:
                raise Exception(
                    f"请求失败，状态码: {response.status_code}, "
                    f"错误信息: {response.text}"
                )
                
        except requests.exceptions.Timeout:
            raise TimeoutError("推理请求超时")
        except requests.exceptions.RequestException as e:
            raise Exception(f"请求发生错误: {str(e)}")

# 使用示例
if __name__ == "__main__":
    # 推理服务地址（根据实际部署情况修改）
    SERVICE_URL = "http://localhost:8000"
    
    try:
        # 初始化客户端
        client = NavilaInferenceClient(SERVICE_URL)
        print("成功连接到推理服务")
        
        # 示例请求：指令和环境ID
        instruction = "移动到房间角落的红色沙发旁"
        env_id = "habitat_apartment_04"
        
        # 发送请求
        print(f"发送推理请求 - 指令: {instruction}, 环境ID: {env_id}")
        result = client.send_inference_request(instruction, env_id)
        
        # 打印结果
        print("\n推理结果:")
        print(f"是否成功: {result['success']}")
        print(f"步数: {result['steps']}")
        print(f"耗时: {result['time_elapsed']:.2f}秒")
        print(f"路径点数量: {len(result['path'])}")
        
    except Exception as e:
        print(f"发生错误: {str(e)}")
