# 印物工作台

本机手机壳印花设计工作台，包含 PySide6 桌面版和浏览器版。首版围绕 UV Apple iPhone 17 Pro Max「天眼阶梯」模板。

## 启动浏览器版

双击 `启动网页版工作台.bat`。工作台服务只绑定本机地址，启动后会自动打开浏览器。默认地址为 `http://127.0.0.1:8088/`，端口被占用时会自动选择其他可用端口。关闭启动窗口即可停止本机服务。

## 启动桌面版

双击 `启动工作台.bat`。首次安装依赖时运行 `setup.bat`。

两个版本共用 `projects`、`user_data`、`exports` 和 Windows 凭据管理器。作品图案与项目 JSON 保存在 `projects`，交付文件保存在 `exports`。API Key 只由本机 Python 服务读写 Windows 凭据管理器，浏览器页面不会读回密钥。

## 模型接口

模型配置按接口类型选择适配器。TokenHub Hy Image 3.5、WAND Vega、Kling Image v3 Omni、Seedream v5 Pro 使用各自的 TokenHub 图像接口。通用 OpenAI 兼容图片服务使用 `/v1/images/generations`。连接测试访问模型目录，不生成图片，也不证明图像生成接口可用。

TokenHub 图像接口参考了官方调用指南：

- [图像生成模型调用概览](https://cloud.tencent.com/document/product/1823/130080)
- [Hy 生图调用指南](https://cloud.tencent.com/document/product/1823/135745)
- [WAND 生图调用指南](https://cloud.tencent.com/document/product/1823/137203)
- [Seedream 生图调用指南](https://cloud.tencent.com/document/product/1823/136609)
- [Kling 生图调用指南](https://cloud.tencent.com/document/product/1823/138803)

API Key 存储在 Windows 凭据管理器中。生成结果中的图片 URL 会在本地下载并保存为 PNG。模型目录连通性测试不会生成图片。

## 生产参数

- UV 17 Pro Max 参考画布为 1618 × 3289 px / 500 DPI。
- 1575 × 3150 px 存图框架与 PDF 中的 16 × 8 cm 参数作为独立参考保存。
- 厂家参考线叠加只用于定位，不会写入生产 TIFF。刀模颜色含义、出血和安全区数值待厂家确认。
- 8 张 PSD 场景使用各自的透视四边形与手指保护区域，配置位于 `assets/scene_calibration.json`。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

浏览器版通过本机 HTTP API 提供页面、作品、PSD 场景合成和交付下载。生图任务在本机后台运行，服务重启后未完成任务状态不保留，已保存作品和导出文件会保留。
