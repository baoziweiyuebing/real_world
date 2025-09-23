import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import inference as run

# 初始化FastAPI应用
app = FastAPI(
    title="NaVILA 推理服务",
    description="腿式机器人视觉-语言导航推理API",
    version="1.0.0"
)

# 定义请求模型
class InferenceRequest(BaseModel):
    instruction: str
    env_id: str

# 定义响应模型
class InferenceResponse(BaseModel):
    success: bool
    instruction: str
    env_id: str
    path: List[List[float]]  # 路径坐标列表 [x, y, z]
    steps: int
    time_elapsed: float
    distance_to_goal: float

# 健康检查接口
@app.get("/health", response_model=Dict[str, str])
def health_check():
    return {"status": "healthy", "service": "navila-inference"}

# 推理接口
@app.post("/infer", response_model=InferenceResponse)
def infer(request: InferenceRequest):
    try:
        # 调用单条推理函数
        result = run.single_inference(
            instruction=request.instruction,
            env_id=request.env_id
        )
        return result
    except Exception as e:
        raise e
        raise HTTPException(status_code=500, detail=str(e))

# 批量推理接口（可选）
@app.post("/infer/batch", response_model=List[InferenceResponse])
def batch_infer(requests: List[InferenceRequest]):
    results = []
    for req in requests:
        try:
            result = run.single_inference(req.instruction, req.env_id)
            results.append(result)
        except Exception as e:
            results.append({
                "success": False,
                "instruction": req.instruction,
                "env_id": req.env_id,
                "path": [],
                "steps": 0,
                "time_elapsed": 0.0,
                "distance_to_goal": 0.0,
                "error": str(e)
            })
    return results
    