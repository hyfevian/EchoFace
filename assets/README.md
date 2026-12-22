# EchoFace 模型资产目录

由于体积较大，权重文件不随仓库提交。请将以下文件放到对应位置（或用 `settings.json` 的 `insightface_root`、`ECHOFACE_INSIGHTFACE` 等环境变量指向已有目录）：

| 路径 | 说明 |
|---|---|
| `assets/model_a_general.onnx` | Wav2Lip512 音频特征编码器 |
| `assets/checkpoint_epoch_335.pth.tar` | PFLD110 关键点模型 |
| `assets/mean_face.txt` | 对齐用平均脸关键点 |
| `assets/insightface/models/buffalo_l/` | InsightFace 人脸检测模型（`det_10g.onnx` 等） |

VGG19 感知损失权重会在首次训练时由 torchvision 自动下载并缓存。
