# ffmpeg

处理视频文件时需要 ffmpeg 来提取音频轨。

## 安装方式

1. 从 [ffmpeg.org](https://ffmpeg.org/download.html) 下载对应系统的版本
2. 将 `ffmpeg.exe`（Windows）或 `ffmpeg`（Linux/macOS）放入此目录
   - 发布包用户：放入程序目录（exe 同级）下的 `ffmpeg/` 文件夹
3. 或将 ffmpeg 的 bin 目录添加到系统 PATH 环境变量中

程序会按此优先级查找：程序目录 `ffmpeg/` → 打包内部目录 → 系统 PATH。
lite 版只处理已有 ASR 文件，无需 ffmpeg。
