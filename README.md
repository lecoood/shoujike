# 印物工作台

本机手机壳印花设计工作台，包含 PySide6 桌面版和浏览器版。首版围绕 UV Apple iPhone 17 Pro Max「天眼阶梯」模板。

## 启动浏览器版

双击 `启动网页版工作台.bat`。工作台服务只绑定本机地址，启动后会自动打开浏览器。默认地址为 `http://127.0.0.1:8088/`，端口被占用时会自动选择其他可用端口。关闭启动窗口即可停止本机服务。

## 启动桌面版

双击 `启动工作台.bat`。首次安装依赖时运行 `setup.bat`。

两个版本共用 `projects`、`user_data`、`exports` 和 Windows 凭据管理器。作品图案与项目 JSON 保存在 `projects`，交付文件保存在 `exports`。API Key 只由本机 Python 服务读写 Windows 凭据管理器，浏览器页面不会读回密钥。

## 网页版账号管理

1. 备份 `projects`、`user_data`、`exports` 和独立存放的系统凭据，并安装 `requirements-web.txt`。在工作台目录用服务运行账号执行 `python web_server.py --create-admin 管理员邮箱`，按提示设置密码。历史文件保留在原目录，由首个管理员访问。成员数据写入各目录下的独立空间。
2. 对外部署时将 `IMPRINT_PUBLIC_URL` 设为工作台 HTTPS 根地址，例如 `https://studio.example.com`。反向代理保留 Host 和 HTTPS 协议，Uvicorn 在回环地址启动，使用单个进程并只信任本机代理。创建账号数据库后，本机也可以通过回环地址登录。
3. 登录后在「模型配置」填写共享模型单次估价和最高费用，再到「账号管理」分配模型、设置次数与预算并复制邀请链接。成员自带密钥支持 `IMPRINT_MEMBER_MODEL_URLS` 指定的 HTTPS 地址。该变量用逗号分隔完整 API 基础地址，默认允许 OpenAI 和 TokenHub。
4. 共享费用以服务商返回的人民币金额结算，缺少金额时记录估价。超时等无法确认扣费的请求按预留额记账。请按服务商价格设置单次最高费用，工作台据此预留，第三方服务最终扣费独立于工作台账本。

备案期间可显式设置 `IMPRINT_TEMP_HTTP_ACCOUNTS=1`，启用 `http://81.70.213.82:8088` 的独立账号登录。邀请链接使用同一个地址。HTTP 传输未加密，请使用工作台专用密码，优先分配服务端共享模型。切换域名前，配置 HTTPS 反向代理，备份账号数据库，停止工作台服务并运行 `python web_server.py --revoke-login-links` 撤销已有会话和未使用的链接。移除临时开关并设置 `IMPRINT_PUBLIC_URL=https://ywgzt.com` 后启动服务，将旧 IP 入口配置为跳转至域名。账号和期限继续使用原数据库。

## Linux 服务的主体分割缓存

通过 systemd 启动网页版时，若 `ProtectHome=read-only`，请在 `imprint-workbench.service` 的覆盖配置里为 Numba 指定可写缓存目录。

```ini
[Service]
CacheDirectory=imprint-workbench
CacheDirectoryMode=0700
Environment=NUMBA_CACHE_DIR=/var/cache/imprint-workbench/numba
```

用 `sudo systemctl edit imprint-workbench.service` 保存后，重启服务。部署时用服务账号预先下载一次 U²-Net 模型，服务启动后可从该账号的模型目录读取现有文件。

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
- 网页版生图使用 Seedream v5 Pro 或 Hy Image 3.5 生成接近 1:2 的完整图案。符合画幅及图像格式要求的原图直接用于印刷稿和样机合成。打开紫色打印区和顶部摄像头参考线可人工核对主体。
- 旧作品可以从「用原图直接合成」切换到整幅合成。此前被主体检查拦截的直出作品可以从作品列表打开并重新合成。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

浏览器版通过本机 HTTP API 提供页面、作品、PSD 场景合成和交付下载。生图任务在本机后台运行，服务重启后未完成任务状态不保留，已保存作品和导出文件会保留。
