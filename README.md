# EchoFace

**EchoFace — 本地可视化数字人训练与推理工作台**：环境自检 → 数据预处理 → 训练与实时监控 → 推理。
前端零构建（原生 HTML/CSS/JS），后端仅使用 Python 标准库 `http.server`，不引入 FastAPI / Flask。

覆盖 **168 / 256 / 328** 三条分辨率主线；默认界面为奶油白主题，可一键切换深色训练台。

## 宣传视频

[▶ EchoFace 介绍宣传视频（1080p · 2分17秒 · 含字幕）](docs/demo/EchoFace_promo_1080p_subtitled.mp4)

## 特性

| 模块 | 能力 |
|---|---|
| 环境自检 | Python / torch CUDA / GPU / FFmpeg / NVENC / InsightFace / PFLD / Wav2Lip512 / VGG19 / 磁盘写权限 |
| 数据预处理 | 25fps 抽帧、16k 音频、Wav2Lip512 特征、PFLD110 关键点、168 / 256 / 328 裁剪缓存、QC 拼图 |
| 训练与监控 | 168 / 256 / 328 训练，实时 loss / pixel / mouth / grad / percep / temporal / LR / 显存、曲线、采样图、续训 |
| 推理测试 | 任意音频驱动、原分辨率贴回、fixed / random / auto / self 参考帧、soft（嘴部 ROI 羽化）/ rect 融合、NVENC / x264 |

## 当前演示版本（2026-12-22）

演示素材：`demo_zhuoxin_scene001`（1080×1920，30fps，15.1s，抽帧 378 帧 @ 25fps）
驱动音频：`1.wav`（57.5s）· 输出：1080×1920 / 30fps / H.264 NVENC CQ18 / 48kHz 立体声 AAC

| 管线 | 权重 | 训练 | 成片 |
|---|---|---|---|
| **168 轻量线** | `data/checkpoint/demo_zhuoxin_168_v2/last.pth` | 150 epoch · 11.6 min · 2,784 MB · final loss 0.0525 | `data/result/echoface_168_demo_zhuoxin_v2.mp4` |
| **256 均衡线** | `data/checkpoint/demo_zhuoxin_256_v2/last.pth` | 150 epoch · 16.1 min · 5,094 MB · final loss 0.0627 | `data/result/echoface_256_demo_zhuoxin_v2.mp4` |

本版要点：

- **嘴部 ROI 羽化贴回**：`app/infer_native.py --blend soft` 按 PFLD 90..110 嘴部关键点投影到 inner 空间的 ROI（内缩 4px + 高斯羽化）贴回，只替换唇齿区域，脸颊、鼻唇沟、下巴等周围皮肤全部保留源视频像素，避免整片重绘造成的唇周色差与边缘接缝。
- **输入遮罩与参考帧**：当前帧输入保持较大 `mask_rect`（168 约 65.9% / 256 约 65.3% 面积），参考帧嘴部用 ROI 遮罩（`crop_coords.json`：`mask_ref_mouth: true`，`input_mask: "rect"`）。实测只把输入遮罩缩到嘴部 ROI 会让模型从同帧周围皮肤 inpaint 口型、几乎忽略音频；因此推理端“输入遮罩”和“贴回遮罩”分离设计。
- **训练损失**：L1 + 4.0 × 嘴部 ROI L1 + 4.0 × 嘴部时序 delta + 0.5 × 全帧时序 delta + 0.5 × 嘴部梯度 L1 + 0.01 × VGG19（conv3_3，ImageNet 归一化）感知损失。
- **音频输出**：特征提取使用 16k 单声道转码 wav，成片音轨使用用户原始音频并统一转码为 48kHz 立体声 AAC 192kbps。
- 音频交换检验（24 帧，嘴部 ROI L1，越大越说明口型由音频驱动）：168 匹配 1.32 / 错配 10.55（gap 9.23）；256 匹配 1.42 / 错配 11.99（gap 10.57）。

完整对比图、训练曲线和说明见 [`manual.html`](manual.html)。

## 目录结构

```text
EchoFace/
├─ app/
│  ├─ server.py               # 标准库 HTTP 服务 + API + 静态资源
│  ├─ config.py               # 路径解析（settings.json / 环境变量）
│  ├─ envcheck.py             # 环境自检
│  ├─ library.py              # 数据集 / 权重 / 音频 / 结果发现
│  ├─ jobs.py                 # 训练 / 预处理 / 推理任务管理
│  ├─ preprocess_pipeline.py  # 一键预处理
│  ├─ infer_job.py            # 推理任务包装器
│  ├─ infer_native.py         # 统一推理（168 / 256 / 328）
│  └─ static/                 # 零构建前端
├─ pipeline/echoface/         # 训练与预处理核心代码
│  ├─ datasets/               # 168 / 256 / 328 ROI 数据集
│  ├─ models/                 # UNet / SyncNet 模型
│  ├─ train/                  # 训练入口
│  ├─ preprocessing/          # 抽帧 / 裁剪 / 关键点
│  ├─ data_utils/             # Wav2Lip512 ONNX 特征提取、PFLD
│  ├─ improved_training/      # EMA / 感知损失 / 时序与 ROI 损失
│  └─ face_utils.py           # 关键点 / 裁剪 / 音频窗口工具
├─ assets/                    # 必需权重（不随 git 提交）
├─ tools/
│  ├─ ffmpeg/bin/             # FFmpeg / FFprobe（不随 git 提交）
│  └─ build_manual.py         # 生成 manual.html
├─ docs/demo/                 # 手册用对比图与预览
├─ data/                      # 默认数据根（dataset / checkpoint / result，不随 git 提交）
├─ runtime/                   # uploads / cache / logs（不随 git 提交）
├─ manual.html                # 离线使用手册
├─ requirements.txt
├─ settings.example.json
└─ start_echoface.bat         # Windows 一键启动
```

## 快速开始

### 1. 安装依赖

需要 Python 3.10+ 与可用的 CUDA GPU（推荐）。先按显卡 CUDA 版本安装 PyTorch，再安装其余依赖：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. 准备模型与 FFmpeg

受 git 体积限制，`assets/` 与 `tools/ffmpeg/bin/` 不随仓库提交，请放在以下位置（或用 `settings.json` / 环境变量覆盖）：

| 路径 | 用途 |
|---|---|
| `assets/model_a_general.onnx` | Wav2Lip512 音频特征编码器 |
| `assets/checkpoint_epoch_335.pth.tar` | PFLD110 关键点模型 |
| `assets/mean_face.txt` | 对齐用平均脸关键点 |
| `assets/insightface/models/buffalo_l/` | InsightFace 人脸检测模型 |
| `tools/ffmpeg/bin/ffmpeg.exe`、`ffprobe.exe` | 视频/音频处理（也可将 FFmpeg 加入 `PATH`） |

VGG19 感知损失权重会在首次训练时自动下载（约 548MB，仅一次）。

### 3. 启动

```bat
cd /d <EchoFace 目录>
start_echoface.bat
```

或手动启动：

```bash
python -u app/server.py
```

浏览器打开 `http://127.0.0.1:7888/`（端口被占用时自动顺延），使用手册在 `http://127.0.0.1:7888/manual` 或直接打开 `manual.html`。

## 使用流程

1. **环境自检**：确认 Python / CUDA / FFmpeg / 资产就绪。
2. **数据预处理**：上传或填写源视频 → 数据集名 → 选择 168 / 256 / 328 → 生成 `data/dataset/<name>/`（25fps 帧、landmarks、`aud_wav2lip512.npy`、裁剪缓存、`crop_coords.json`）。
3. **训练与监控**：选择数据集、运行名、epochs / batch / lr，启动后实时查看曲线与采样图；支持历史对比和从 `last.pth` 续训。
4. **推理测试**：选择数据集、权重、源视频与驱动音频（或使用数据集音频），生成成片到 `data/result/`。

## 分辨率与默认训练配置

| 变体 | 裁剪 / inner | 默认 epochs | batch | lr | t_max | 特点 |
|---|---|---|---|---|---|---|
| **168** | 168×168 / 160×160 | 120 | 16 | 1e-3 | 40 | 最快、显存最低，适合 1080p 源脸约 200px |
| **256** | 264×264 / 256×256 | 120 | 12 | 5e-4 | 40 | 细节与速度折中 |
| **328** | 328×456（矩形）/ 320×448 | 120 | 8 | 5e-4 | 40 | 高画质主线 |

所有变体统一采用 EMA 0.999、梯度裁剪 1.0、CosineAnnealingWarmRestarts（按 epoch step）、AMP、完整断点续训、嘴部 ROI / 时序 / 梯度 / VGG19 感知损失。

推理与贴回：

- `--ref_mode auto`：自动从数据集挑选姿态最正、无遮挡的单一规范参考帧；参考帧嘴部按 `mask_ref_mouth` 遮罩。
- `--blend soft`：嘴部 ROI 羽化贴回（推荐）；`rect` 为整块硬贴回。
- `--color_match`：按 `mask_rect` 上/侧锚点边框中值色差做轻微全局颜色匹配。
- 输出音轨固定为 48kHz 立体声 AAC 192kbps。

## API 速查

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/env?fresh=1` | 环境自检（可缓存） |
| GET | `/api/overview` | 数据集 / 权重 / 视频 / 音频 / 结果总览 |
| GET | `/api/job?since=0` | 当前任务与日志增量 |
| GET | `/api/run_metrics?dir=<run>` | 训练曲线数据 |
| GET | `/api/media?path=<file>` | 本地媒体（支持 Range） |
| GET | `/api/probe?path=<video>` | 媒体探测 |
| POST | `/api/preprocess` | 启动预处理 |
| POST | `/api/train` | 启动训练 / 续训 |
| POST | `/api/infer` | 启动推理 |
| POST | `/api/upload` | 上传视频 / 音频 |
| POST | `/api/stop` | 停止当前任务（杀进程树） |

同一时间只允许一个训练 / 预处理 / 推理任务。数据根可通过 `settings.json["data_root"]` 或环境变量 `ECHOFACE_DATA_ROOT` 覆盖；解释器可通过 `ECHOFACE_PYTHON` / `settings.json["python"]` 指定。

## 重新生成手册

```bash
python tools/build_manual.py
```

默认读取 `data/dataset/demo_zhuoxin_scene001`、`data/checkpoint/demo_zhuoxin_168_v2`、`demo_zhuoxin_256_v2`、`data/result/echoface_168_demo_zhuoxin_v2.mp4`、`echoface_256_demo_zhuoxin_v2.mp4` 与 `runtime/uploads/1.wav`，生成 `manual.html` 及 `docs/demo/` 下的图表与预览片段。

## 说明

- 168 / 256 / 328 权重结构不同，不可混用；工作台通过 `library.checkpoint_variant()` 读取权重结构自动识别。
- 单人训练建议 `sync_weight=0`（不启用 SyncNet），依赖 Wav2Lip512 特征与损失配方即可获得稳定口型。
- 当前演示数据、权重和成片位于 `data/` 与 `runtime/uploads/`（不随仓库提交）；克隆仓库后需自行准备素材。

## License

[MIT](LICENSE)
