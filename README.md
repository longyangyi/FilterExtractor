# FilterExtractor · 滤镜提取器

基准图vs调色图，提取滤镜颜色变化规律，导出 Canon Picture Style 的 PF2 和 PF3 文件

[下载最新版本](https://github.com/longyangyi/FilterExtractor/releases/latest) 

## 安装教程

1. 安装 Python 3.11 或更高版本
2. 下载并解压发布包，双击 `run.command`创建虚拟环境，初始化完成后可使用 `FilterExtractor.app`

也可以手动运行：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## 使用教程

1. 在「滤镜提取」中生成 JPG 基准图。用修图软件调色，保持原尺寸，生成JPG调色后图
2. 导入调色后图，填写滤镜名并选择目录
3. 在「滤镜测试」中选择照片、滤镜，再点「查看效果」

## 滤镜提取原理

本应用从 35,937 个色块拟合颜色映射：
- PF2 比较单阶段和双阶段矩阵及曲线，默认加入轻微通透调整
- PF3 使用三维查找表
