# 平板端网页视频美颜 V0.4.8

面向 Android 平板的 Tampermonkey 用户脚本。用 MediaPipe Face Landmarker 跟踪 478 个面部关键点，用 WebGL2 做实时亮肤、磨皮和局部美妆。视频帧和关键点在浏览器本机处理，首次运行需要联网下载 MediaPipe 运行文件和模型。

## 安装与使用

1. 在平板浏览器的 Tampermonkey 中停用旧版。打开「实用工具 → 文件 → 导入」，选择 [Tampermonkey JSON](tampermonkey-video-face-tracking-v0.4.8-backup.json)。也可以用完整的 [用户脚本](video-face-tracking-v0.4.8.user.js) 安装。
2. 刷新视频页并开始播放。点「美颜」启用效果，点「原画」对照。面板中的「网页全屏」可进入网页全屏。
3. 需要排查时，从面板导出诊断 JSON。查看 [完整安装包](video-face-tracking-v0.4.8-package.zip) 和 [验证记录](video-face-tracking-v0.4.8-验证记录.md)。

V0.4.8 增加了下巴微调和面中柔化，可分别用「下巴」和「面中」滑块控制。脚本支持 Worker 与主线程回退、全屏同步和视频跳转重置，遵守浏览器跨域安全限制与 DRM 检测。

桌面 Chromium 已验证 480p Worker 路径和 720p 主线程回退路径。小米平板 7S Pro 上 V0.4.8 的持续播放表现待实测。
