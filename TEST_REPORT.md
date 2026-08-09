# Silent Lip Reader — RunPod Worker 冒烟测试报告

日期: 2026-08-09
测试机: bgpu (117.50.183.124) — 公司 GPU 测试机
测试人: Hermes (LipRead 项目)

---

## 1. 测试结论

**✅ 测试视频推理成功**

输入 test.mp4（12.76s 无声/含音视频）成功识别出完整语音转写：
> "thank you that's what the mechanics program has to do they use mechanics or certain tracks to maintain"

共 4 个分段，时间戳准确，输出包含 n-best 假设与置信度分数。整条管线（视频下载 → 人脸检测 → 嘴部裁剪 → 唇动分段 → Auto-AVSR 推理 → 文本输出）端到端跑通。

---

## 2. 测试环境

| 项目 | 值 |
|------|-----|
| 机器 | bgpu (117.50.183.124), Ubuntu |
| CPU | Intel Xeon Platinum 8352V x16 (2.10GHz) |
| 内存 | 62 GB（测试时可用 45 GB） |
| GPU | NVIDIA GeForce RTX 4090 24GB（空闲 2850 MiB，未停线上服务） |
| Python | 3.11.15 (conda env: /home/ubuntu/envs/lipread) |
| ffmpeg | 8.1.2 (conda-forge，装于测试 env 内，不碰系统) |
| torch | 2.2.2 (CUDA 版, cu121) |
| torchvision / torchaudio | 0.17.2 / 2.2.2 |
| mediapipe | 0.10.9（必须 pin；0.10.14+ 移除 mp.solutions API） |
| numpy | 1.26.4 |
| opencv-python | 4.11.0 |
| pytorch-lightning | 2.6.5 |
| runpod | 1.7.13 |
| sentencepiece | 0.2.2 |

模型: aaahmet/silent-lip-reader-model (Auto-AVSR, 250.4M 参数, fp32 权重 ~1GB, MIT)

---

## 3. 测试视频

| 属性 | 值 |
|------|-----|
| 文件 | test.mp4 |
| 大小 | 4,579,366 字节 (~4.6 MB) |
| 编码 | H.264 |
| 分辨率 | 1280x720 |
| 帧率 | 23.98 fps |
| 时长 | 12.76 秒 |

---

## 4. 测试过程与耗时

| 阶段 | 耗时 |
|------|------|
| 模型加载（含 mediapipe 初始化） | 5.6 s |
| 视频下载（file:// 本地路径） | ~0.1 s |
| 转写（人脸检测+裁剪+分段+推理） | 12.9 s |
| **端到端** | **~18.6 s**（冷启动不含） |

推理设备: cuda（GPU）
检测器: mediapipe（face detection, full-range → short-range 回退）

---

## 5. 识别结果

完整转写:
```
thank you that's what the mechanics program has to do they use mechanics or certain tracks to maintain
```

| # | 时间戳 | 文本 | 分数 |
|---|--------|------|------|
| 1 | 0.00 – 2.12s | thank you | -6.618 |
| 2 | 2.40 – 9.04s | that's what the mechanics program has to do they use mechanics | -24.044 |
| 3 | 9.40 – 11.44s | or certain tracks | -7.620 |
| 4 | 11.92 – 12.76s | to maintain | -5.094 |

n-best 示例（seg 2）:
1. THAT'S WHAT THE MECHANICS PROGRAM HAS TO DO THEY USE MECHANICS (-24.044)
2. SO IT'S THE MECHANICS PROGRAM IT'S THE USE AND USE MECHANICS (-25.812)
3. THAT'S WHAT THE MECHANICS PROGRAM HAS IN ORDER TO USE MECHANICS TO SPEAK (-26.359)

分段由唇部运动能量（lip-motion VAD）自动切分，无需音频。

---

## 6. 修复的问题清单（冒烟测试前必须处理）

| # | 问题 | 修复 |
|---|------|------|
| 1 | mediapipe 0.10.35 移除了 mp.solutions API，作者代码使用旧 API | requirements 固定 mediapipe==0.10.9 |
| 2 | numpy 1.26+ 默认 allow_pickle=False，作者 np.load() 旧格式 npy 失败 | engine 两处 np.load 加 allow_pickle=True |
| 3 | git clone 未装 git-lfs，20words_mean_face.npy 是 LFS 指针文本（1KB）而非真实数据（1.2KB 有效 npy） | 从 HF resolve URL 下载真实文件 |
| 4 | 传输时 mediapipe/video_process.py 被 retinaface 版覆盖（68点 landmarks vs mediapipe 4点） | 恢复 4 点适配版（stable_points=(0,1,2,3)） |

**对 Docker 构建的提示**：第 3 条同样影响 Docker 构建（若用 git clone 拉 Space 代码必须装 git-lfs）；本项目 Dockerfile 已直接 COPY 本地 engine/，且模型改为构建时 curl 下载，规避此问题。

---

## 7. 资源与线上服务影响

| 项 | 值 |
|----|-----|
| 测试前 GPU 显存 | 21234 / 24564 MiB used（线上 ComfyUI 驻留） |
| 测试后 GPU 显存 | 21234 / 24564 MiB used（完全一致） |
| 线上服务影响 | **无**（未停止/未重启任何服务，测试进程退出后显存自动释放） |
| 测试进程显存占用 | ~1.6-2.0 GB（模型 fp32 1GB + 激活 + CUDA context） |

---

## 8. RunPod 生产预估（基于本次实测）

| 项 | 值 |
|----|-----|
| GPU 档位 | 16GB（A4000/A4500/RTX 4000, $0.00016/s）足够；24GB L4 亦兼容 |
| 单次推理（10-40s 视频） | 5-20s（GPU）；端到端含下载/标准化约 15-30s |
| 单次成本 | ~$0.005-0.01（16GB 档, 含启动+推理+idle 5s） |
| 冷启动 | 模型加载 ~5-15s；FlashBoot / Model Caching 可降至秒级 |
| 模型显存 | fp32 需 ~1.6GB，任何 8GB+ GPU 均可 |

---

## 9. 遗留事项

- [ ] RunPod 端点部署（GitHub 集成 / Docker Hub 二选一）
- [ ] 与 LipRead 后端对接（/api/lipread/upload 中 Replicate 提交改为 RunPod /runsync）
- [ ] 多视频准确率抽样（当前仅 1 个测试视频）
