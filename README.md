# Auto-AVSR — RunPod Serverless Worker (Silent Lip Reader)

Auto-AVSR 视觉语音识别（读唇）模型的 RunPod Serverless worker。
输入一个视频 URL，输出按嘴部运动切分的 transcript + 带时间戳的 segments。
全程只使用视频（无声也可以），不依赖任何音频。

## 仓库结构

- `handler.py`        RunPod serverless handler（模型在 worker 启动时加载一次）
- `engine/`           从 HF Space `aaahmet/silent-lip-reader` 拷贝的推理管线
  （mediapipe 人脸检测 → 嘴部 ROI 裁剪 → lip-motion 分段 → Auto-AVSR beam search）
- `Dockerfile`        pytorch 2.2.2 CUDA 12.1 基础镜像
- `requirements.txt`  Python 依赖
- `TEST_REPORT.md`    bgpu 冒烟测试报告（2026-08-09，推理成功）

**模型权重不入仓库**（~1GB）。通过 RunPod Model Caching 提供，见下方部署。

## 模型路径解析顺序（handler.py `_model_files()`）

1. RunPod Model Caching 挂载：`/runpod-volume/huggingface-cache/hub/models--*/snapshots/*/`
2. 本地目录：`LIPREAD_MODELS_DIR`（默认 `/app/models`，镜像内空目录）
3. 冷启动兜底：从 HuggingFace 下载 `aaahmet/silent-lip-reader-model`

## 请求格式

POST 到端点 `/run`（或 `/runsync`）：

```json
{
  "input": {
    "video_url": "https://.../clip.mp4",
    "hflip": false,
    "max_seconds": 40,
    "nbest": 5,
    "progress": false
  }
}
```

响应 `output`：

```json
{
  "transcript": "hello world this is a test",
  "segments": [
    { "text": "hello world", "start": 0.0, "end": 2.5,
      "score": -3.21, "nbest": [ { "text": "hello world", "score": -3.21 } ] }
  ],
  "n_segments": 1,
  "no_face": false,
  "hflip": false,
  "detector": "mediapipe",
  "device": "cuda"
}
```

## 本地测试

```bash
conda create -p /path/to/envs/lipread python=3.11 ffmpeg -y -c conda-forge
conda activate /path/to/envs/lipread   # 或直接 /path/to/envs/lipread/bin/pip
pip install -r requirements.txt runpod
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2  # 测试机可装 CPU 版

# 模型放 LIPREAD_MODELS_DIR 指向的目录，test_input.json 里 video_url 填 file:// 或 http(s)://
LIPREAD_MODELS_DIR=/path/to/models python handler.py
```

冒烟测试经验（见 TEST_REPORT.md）：
- mediapipe 固定在 ==0.10.15（0.10.9 已从 PyPI 移除；0.10.15 仍保留 mp.solutions API）
- engine 的 np.load 需 allow_pickle=True（numpy 1.26+）
- git clone 拉 HF Space 需 git-lfs，否则 npy 文件是 LFS 指针

## 部署到 RunPod（GitHub 集成，无需本地 Docker）

1. 本仓库推到 GitHub（私有即可，模型不入库）。
2. RunPod 控制台 → Settings → Connections → GitHub → Connect，授权该仓库。
3. Serverless → New Endpoint → **Import Git Repository** → 选本仓库。
4. 端点配置：
   - Endpoint Type: **Queue**
   - GPU: 16GB 档（A4000/A4500/RTX 4000, $0.00016/s ≈ $0.58/hr）即可，
     实测 fp32 峰值显存 ~2.2GB；要更多并发选 24GB 档
   - Max Workers: 按并发需求（如 3-5）
   - **Model: `aaahmet/silent-lip-reader-model`**（Model Caching 开启，模型自动挂载到宿主机缓存）
   - FlashBoot: 默认开启（加速冷启动）
5. Deploy Endpoint → Builds 页看构建状态。
6. Requests 页测试：
   ```json
   { "input": { "video_url": "https://example.com/silent-clip.mp4" } }
   ```

### 备选：Docker Hub 导入（有本地 Docker 时）

```bash
docker build --platform linux/amd64 -t <your-dockerhub>/auto-avsr:latest .
docker push <your-dockerhub>/auto-avsr:latest
```

New Endpoint → **Import from Docker Registry**。同样在端点配置里填 Model 开 Model Caching。

## 费用参考

- Serverless 按秒计费（worker 启动 → 停止，含 idle 5s 默认）。
- 16GB 档 ~$0.58/hr；单次任务（10-40s 视频）约 $0.005-0.01。
- Model Caching 下载不计费；container disk ~$0.10/GB/月。
- 无请求时 worker 缩到 0，不产生费用。
- 冷启动优化：FlashBoot + Model Caching + idle timeout 10-30s；持续流量可设 Active Workers ≥1。

## 与 LipRead 后端对接

后端 `app/services/lipread_service.py` 当前走 Replicate。切换 RunPod 时：
把提交逻辑改为 `POST https://api.runpod.ai/v2/<endpoint_id>/runsync`
（body: `{"input": {"video_url": <R2 直链>}}`，header `Authorization: Bearer <RUNPOD_API_KEY>`），
返回结构映射到现有 `build_task_response()` 即可。Webhook 不需要——/runsync 同步返回。

## 已知限制（模型本身）

- 单人、正脸、清晰口型；2–40 秒视频（handler 默认 max_seconds=40）
- ~19-30% WER（干净语音），唇读本质有歧义
- 输出英文小写，无标点
