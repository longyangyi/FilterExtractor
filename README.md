# FilterExtractor · 滤镜提取器

在 macOS 上用一张调色后的 JPG 基准图提取全局颜色变化，导出 Canon Picture Style 的 PF2 和 PF3 文件。可用自己的照片同时预览多个滤镜。图像处理在本地完成。

[下载最新版本](https://github.com/longyangyi/FilterExtractor/releases/latest) · [反馈问题](https://github.com/longyangyi/FilterExtractor/issues)

## 启动

1. 安装带 Tk 的 Python 3.11 或更高版本。可使用 [Python 官方 macOS 安装包](https://www.python.org/downloads/macos/)。运行 `python3 -m tkinter` 可以检查图形环境。
2. 下载并解压发布包，将完整目录放到可写入的位置。请保留 App 和同级文件。
3. 首次双击 `run.command`，它会在本目录创建虚拟环境并从 PyPI 安装 NumPy、SciPy 和 Pillow，需要联网。初始化完成后可使用 `FilterExtractor.app`。此版本未签名，未包含 Python 运行时。

也可以在项目目录中手动运行：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## 提取与预览

1. 在「滤镜提取」中生成 JPG 基准图。用修图软件套用目标调色，保持原尺寸和方向，导出高质量 sRGB JPG。建议关闭局部蒙版、颗粒、暗角和自动场景调整。
2. 导入调色后图，填写滤镜名并选择目录。默认同时导出 PF2 和 PF3，同名文件自动编号。
3. 在「滤镜测试」中选择照片、选择一个或多个滤镜，再点「查看效果」。

## 如何理解复刻效果

应用从 35,937 个色块拟合颜色映射。PF2 比较单阶段和双阶段矩阵及曲线，默认加入轻微通透调整。PF3 使用三维查找表。导出后会回读文件，并比较平均 CIEDE2000 色差。

复刻百分比表示相对原基准图消除的色差比例。未改善记为 0%，原始色差为零且仍有残差时显示横线。轻微调色时评分对 JPG 压缩较敏感。评分来自参与拟合的色卡，无法保证新照片或相机直出效果。预览不模拟机内锐化。请先验证目标机型及软件是否支持所生成的文件。

项目为独立实现，与佳能无隶属关系。若要运行七组合成颜色回归测试，请使用 `.venv/bin/python regression.py`。
