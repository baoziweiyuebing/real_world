import unittest
import time
from typing import Dict, Any
from inference import single_inference  # 替换为实际模块名

class TestSingleInference(unittest.TestCase):
    """测试single_inference函数的单元测试类"""
    
    # 测试用例：有效指令和环境ID
    def test_valid_instruction_and_env(self):
        """测试有效的指令和环境ID组合"""
        test_cases = [
            {
                "instruction": "移动到房间中央的桌子旁边",
                "env_id": "habitat_apt_01"
            },
            {
                "instruction": "找到并靠近红色的沙发",
                "env_id": "habitat_apartment_04"
            },
            {
                "instruction": "走到窗边然后停下来",
                "env_id": "habitat_office_01"
            }
        ]
        
        for case in test_cases:
            with self.subTest(case=case):
                start_time = time.time()
                result = single_inference(
                    instruction=case["instruction"],
                    env_id=case["env_id"]
                )
                elapsed_time = time.time() - start_time
                
                # 验证返回结果格式
                self._validate_result_format(result, case)
                
                # 打印测试结果
                print(f"\n测试用例: {case['instruction']}")
                print(f"环境ID: {case['env_id']}")
                print(f"执行结果: {'成功' if result['success'] else '失败'}")
                print(f"步数: {result['steps']}")
                print(f"耗时: {elapsed_time:.2f}秒")

    # 测试用例：无效环境ID
    def test_invalid_env_id(self):
        """测试使用无效环境ID的情况"""
        invalid_env_id = "non_existent_env_123"
        instruction = "移动到门口"
        
        with self.assertRaises(Exception) as context:
            single_inference(instruction, invalid_env_id)
        
        # 验证错误信息包含环境相关内容
        self.assertIn("环境", str(context.exception).lower() or 
                      "env" in str(context.exception).lower())

    # 测试用例：空指令
    def test_empty_instruction(self):
        """测试空指令的处理情况"""
        empty_instruction = ""
        env_id = "habitat_apt_01"
        
        with self.assertRaises(ValueError) as context:
            single_inference(empty_instruction, env_id)
        
        self.assertIn("指令", str(context.exception))

    # 辅助方法：验证结果格式
    def _validate_result_format(self, result: Dict[str, Any], test_case: Dict[str, str]):
        """验证推理结果的格式和必要字段"""
        # 验证返回类型
        self.assertIsInstance(result, dict)
        
        # 验证必要字段存在
        required_fields = ["instruction", "env_id", "success", "path", "steps", "time_elapsed"]
        for field in required_fields:
            self.assertIn(field, result, f"结果缺少必要字段: {field}")
        
        # 验证字段类型
        self.assertEqual(result["instruction"], test_case["instruction"])
        self.assertEqual(result["env_id"], test_case["env_id"])
        self.assertIsInstance(result["success"], bool)
        self.assertIsInstance(result["path"], list)
        self.assertIsInstance(result["steps"], int)
        self.assertGreaterEqual(result["steps"], 0)
        self.assertIsInstance(result["time_elapsed"], float)
        self.assertGreaterEqual(result["time_elapsed"], 0)

if __name__ == "__main__":
    # 运行所有测试用例，添加详细输出
    unittest.main(verbosity=2)
    