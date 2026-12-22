# EchoFace 数据目录

默认完全自包含在 `EchoFace/data/`：

- `dataset/<name>/`：预处理数据集（25fps 帧、landmarks、Wav2Lip512 音频特征 `aud_wav2lip512.npy`、裁剪缓存、`crop_coords.json`）
- `checkpoint/<run>/`：168 / 256 / 328 训练权重、训练日志 CSV、汇总 JSON 与采样图
- `result/`：推理成片

如需使用其他数据目录：

1. 复制项目根目录的 `settings.example.json` 为 `settings.json`，修改 `"data_root"`；
2. 或设置环境变量 `ECHOFACE_DATA_ROOT`。

`dataset/`、`checkpoint/`、`result/` 内的大文件默认不随 git 提交。
