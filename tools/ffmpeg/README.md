# FFmpeg

`tools/ffmpeg/bin/` 用于放置本地 `ffmpeg.exe` / `ffprobe.exe`（Windows）或 `ffmpeg` / `ffprobe`（Linux/macOS），不随仓库提交。

也可以不放置内置二进制，直接将系统 FFmpeg 加入 `PATH`，或在 `settings.json` / 环境变量 `ECHOFACE_FFMPEG` 中指定路径。
