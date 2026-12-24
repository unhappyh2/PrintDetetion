# SegFormer 单品分割 · Windows 运行指南

独立 C++ 库、Windows 构建和三端对比见 [C++ 模板定位指南](cpp.md)。

在 **Windows 命令提示符（CMD）** 中切换到项目根目录。示例使用 `D:\PrintDetetion`，路径有空格时保留双引号。每条命令占一行，可直接粘贴执行。只有 `train` 会训练模型。

```cmd
cd /d "D:\PrintDetetion"
```

## 1. 准备环境

请使用 Python 3.12 x64 和新版 uv。根据下载的包选择一种安装方式。

### 完整项目

根目录包含 pyproject.toml 和 uv.lock。普通依赖与 CUDA 12.8 安装包均已锁定到阿里云镜像。torch 约 2.75 GB，下面将下载超时设为 600 秒。如果现有环境还装有项目外的工具，第一步同步可用 `uv sync --locked --inexact`。

```cmd
set "UV_HTTP_TIMEOUT=600"
uv sync --locked
uv run --locked print-segformer --help
uv run --locked pytest -q tests\segformer
```

### 独立分割增量包

仅在已有 PyTorch 的项目环境中使用。完整项目跳过本节。

```cmd
uv pip install --default-index https://mirrors.aliyun.com/pypi/simple/ --python ".venv\Scripts\python.exe" -r "requirements\segformer.txt"
```

如需单独运行增量包的测试，先确保环境中已安装 pytest。

```cmd
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -m pytest -q tests\segformer
```

### 验证 GPU

以下命令两种安装方式都能使用，无需激活虚拟环境。脚本会检查矩阵乘法、卷积和反向传播，不下载权重。

```cmd
".venv\Scripts\python.exe" scripts\check_gpu.py
echo %ERRORLEVEL%
```

确认显示 RTX 5070、`[PASS]` 和退出码 `0`。失败时不会回退到 CPU。多卡可在验证命令末尾追加 `--device cuda:1`。

## 2. 转换多边形标注

使用人工轮廓标注，类别 0，每行是类别和至少三对归一化坐标。同图多行取并集。空传送带需要同名空 txt。缺文件、检测框、超界点或零面积轮廓会报错。仅接受 8-bit 图，彩色图转灰度。每个批次内的原图和标签目录各自平铺，不递归。

无须测试集或 data.yaml。示例目录如下，图片与标注分目录存放。

```text
datasets/segformer/
├── one/                     批次一
│   ├── images/
│   │   ├── train/   001.png, ...
│   │   └── val/     201.png, ...
│   └── labels/
│       ├── train/   001.txt, ...
│       └── val/     201.txt, ...
├── two/                     批次二, 结构同上
└── cache/                   prepare 输出
```

如果原图放在其他位置，请将这里的 `--root` 和后面验收命令的 `--images`、`--labels` 改为实际路径。程序不会重新划分或改写原图和标签。

数据按批次追加：根目录下每个子目录（one、two、three…）是一个批次，内部同样是 images/{train,val} 与 labels/{train,val}。prepare 扫描全部批次合并进同一 cache。重复运行即增量更新：图和标注的修改时间与大小都没变的样本直接跳过，新样本或改过的样本重新处理；与已有样本像素完全相同的新图会跳过并提示。删除批次或图片后重跑，对应 cache 条目自动清理。size 或 fill 改动后旧 cache 不能复用，请换新 --out。

```cmd
".venv\Scripts\python.exe" scripts\segformer\run.py prepare --root "datasets\segformer" --out "datasets\segformer\cache"
```

省略 `--out` 会写入数据根目录的 cache 子目录。校验问题会汇总为一次报错，报错时不改动 cache；两组均通过检查后才更新最终目录。

- `summary.json` 记录两个集合的图片数和空标签数。若全部图片都有产品，empty 应为 0。
- `train/previews/` 和 `val/previews/` 是去掉补边的预览，绿色表示产品，红色 EMPTY 表示空标签。检查大面积深色印刷是否都在绿色内、固定夹是否在绿色外。标注保留真实边缘，内缩只在推理时执行。
- 每组 `index.json` 记录批次、原文件名、原图尺寸和前景占比，缓存文件名带批次前缀。训练缓存 `images/` 和 `masks/` 已同步缩放，0 为背景，1 为产品，255 为忽略补边。
- 缺标注、孤立标签、两组同名或混用检测框会导致准备失败。检查不识别相似连拍，请另行核对采集批次。

如需单独转换一组，可使用以下命令。单组模式不做像素查重。

```cmd
".venv\Scripts\python.exe" scripts\segformer\run.py prepare --images "datasets\segformer\one\images\train" --labels "datasets\segformer\one\labels\train" --out "datasets\segformer\cache-single\train"
```

### 可选：提取小样和产品素材

在项目根目录执行。无需运行 prepare 或训练。默认从各批次的 images/train 与 labels/train 中轮流取样，根据标注外接框的位置、大小尽量选取不同样本。也支持直接包含 images/train、labels/train 的旧目录。最多选 12 张有产品图和 3 张空标签图，最长边缩至 2048，不补边、不放大。

```cmd
".venv\Scripts\python.exe" scripts\segformer\extract_samples.py
```

输出到独立的 `datasets\generated\时间戳\`。只需传回 `samples.zip`，其中含缩小的整图、原始归一化 TXT 和记录批次、原尺寸、文件名的 manifest.json。服务器另存 masks 二值图、products 透明裁片和 previews 绿线预览。透明度按现有标注生成，原标注漏掉的纸边不会自动恢复。先检查预览中的白边和夹具。

需要更小的传输包可选 JPG。需要在本机建立完整训练素材库可选 --all，提前预留图片、裁片及压缩包空间。

```cmd
".venv\Scripts\python.exe" scripts\segformer\extract_samples.py --count 10 --empty 3 --format jpg --size 2048
".venv\Scripts\python.exe" scripts\segformer\extract_samples.py --all --out "datasets\generated\library-01"
```

默认 --root 为 `datasets\segformer`。脚本不读取 val，按文件名排除 8.bmp、Pic_2026_09_23_134820_3.bmp 和 Pic_2026_09_23_135212_7.bmp，不检查改名副本或近似图。输出目录必须新建且位于输入根目录之外。脚本不会更新训练缓存。

完整训练集可直接在服务器上使用[独立合成数据生成器](generate.md)，输出到单独的 datasets/generated 目录。

## 3. Windows 训练入口

### V2 从 b2-05 微调

在项目根目录运行。沿用已有环境，确认模型目录内包含 config.json 和 model.safetensors。路径不同时修改 segmentation_v2.yaml 第一行的 model。不要覆盖原始权重。

如果原缓存的 size 为 1536、fill 为 114，且两个 index.json 的每个样本都带 shape，直接使用下面的命令。

```cmd
set "HF_HUB_OFFLINE=1"
set "CFG=configs\segformer\segmentation_v2.yaml"
set "CACHE=datasets\segformer\cache"
".venv\Scripts\python.exe" scripts\segformer\run.py train --config "%CFG%" --data "%CACHE%" --out "models\segformer\b2-v2"
```

如果缓存尺寸不同、缺少 shape 或更新过标注，用以下命令生成新缓存并训练。输出目录已存在时请换新名称。

```cmd
set "HF_HUB_OFFLINE=1"
set "CFG=configs\segformer\segmentation_v2.yaml"
set "CACHE=datasets\segformer\cache-v2-1536"
".venv\Scripts\python.exe" scripts\segformer\run.py prepare --config "%CFG%" --root "datasets\segformer" --out "%CACHE%"
".venv\Scripts\python.exe" scripts\segformer\run.py train --config "%CFG%" --data "%CACHE%" --out "models\segformer\b2-v2"
```

- V2 从本地二分类模型完整加载权重。输入 1536，batch 1，最多 50 轮，早停 20 轮。网络结构和推理接口不变。
- 损失为加权交叉熵加加权 Tversky，FP 系数 0.6，FN 系数 0.4。按原图尺寸折算到缓存掩膜，标注外侧 50 px 内权重 0.3，再往外到 120 px 权重 4，内侧 50 px 权重 2，其他区域权重 1，补边忽略。该容差用于降低白边标注偏差的影响，不能推断真实物理边界。
- 第 0 轮只验证初始权重，history.jsonl 的 loss 为 null。每轮直接评估网络分类结果，跳过矩形拟合、兜底和内缩。val_mean_iou 是对原标注的平均前景 IoU，val_recall 为全验证集标注前景召回率。val_overflow_images 和 val_overflow_pixels 分别统计超过外侧容差的图数和像素数，像素以缓存分辨率计。
- best 和早停优先看 val_score，即逐图 Tversky 的均值。仅忽略外侧容差范围内的误检，保留全部漏选惩罚。同分时选原始 IoU 较高的一轮。best_val_mean_iou 记录所选轮的 IoU。如果微调无提升，best 保留第 0 轮，last 为最后一次微调结果。

训练后用同一份 V2 配置分别验收两套权重。以下命令输出最终矩形，保留原有异常兜底，内缩为 0。原图报告中的 fp 仍按标注严格计算，白边也可能计入。建议另外复核 8.bmp 等未参与训练的样本。

```cmd
set "CFG=configs\segformer\segmentation_v2.yaml"
".venv\Scripts\python.exe" scripts\segformer\run.py infer --config "%CFG%" --weights "models\segformer\b2-05\best" --images "datasets\segformer\one\images\val" --labels "datasets\segformer\one\labels\val" --out "outputs\segformer\b2-05-no-inset"
".venv\Scripts\python.exe" scripts\segformer\run.py infer --config "%CFG%" --weights "models\segformer\b2-v2\best" --images "datasets\segformer\one\images\val" --labels "datasets\segformer\one\labels\val" --out "outputs\segformer\b2-v2-val"
```

### V1 从 MIT-B2 训练

服务器仅允许镜像访问，请先将 MIT-B2 的完整预训练模型目录（含 config.json 和权重）放到本地，在 `configs\segformer\segmentation.yaml` 中把 `model` 改为本地路径，例如 `D:/PrintDetetion/models/segformer/mit-b2`。以下命令启用离线加载，再启动训练。已有同名输出目录时，请为本次训练另选名称，并同步调整后续权重路径。

```cmd
set "HF_HUB_OFFLINE=1"
".venv\Scripts\python.exe" scripts\segformer\run.py train --data "datasets\segformer\cache" --out "models\segformer\b2-01"
```

四个子命令均支持 `--config` 指定另一份配置。训练仅加载预训练编码器，二分类解码头随机初始化。部署前核对权重和代码的授权条款。

V1 配置为 2048、batch 8、累积 4、CUDA AMP、交叉熵加前景 Dice，最多 100 轮、早停 20 轮。CUDA 显存峰值尚未实测。若显存不足，先降低 batch，再尝试将 size 改为 1536 或 1024，更换尺寸后需重新准备两组缓存并换输出目录。切换 B3 可修改 model 为 nvidia/mit-b3。

### 训练进度与记录

训练命令默认使用 `--progress auto`。交互式终端中，Train 显示本轮累计平均 Loss，Val 显示已验证样本的平均前景 IoU。方括号内依次为已用时间、当前阶段预计剩余时间和批次速度。每轮摘要中的预计剩余时间按完整计划估算，提前停止会缩短实际用时。

示例输出（模拟数据）：

```text
  Epoch 007/100  ------------------------------------------------
  Train 100%|████████████████| 240/240, Loss 0.02340 [01:24<00:00, 2.86it/s]
  Val   100%|████████████████| 30/30, IoU 98.27% [00:06<00:00, 5.00it/s]
  Loss 0.02340  |  验证 IoU 98.27%  |  最佳 98.27% (第 7 轮)
  已更新最佳权重  |  用时 00:01:32  |  峰值显存 9.23 GiB  |  预计剩余 02:22:36
```

- 终端不显示进度条时，追加 `--progress always`。重定向到文件时，auto 模式按阶段约每 25% 输出一行。追加 `--progress off` 可关闭批次进度，保留每轮摘要。
- 峰值显存只在 CUDA 设备上显示，指当轮 PyTorch 张量分配峰值。连续未提升次数达到 patience 时会提示早停。

history.jsonl 保留每轮损失和验证集平均前景 IoU，并记录耗时、峰值显存、最佳轮次、所选轮的 IoU 和连续未提升次数。best 和 last 是可加载的模型目录，不含优化器状态。V1 按网络原始验证 IoU 选择 best，V2 按上面的容差评分选择。背景泄漏须另做原图验收。

## 4. 原图验收

```cmd
".venv\Scripts\python.exe" scripts\segformer\run.py infer --weights "models\segformer\b2-01\best" --images "datasets\segformer\one\images\val" --labels "datasets\segformer\one\labels\val" --out "outputs\segformer\b2-val"
```

无标签推理省略 --labels。每张图输出原始大小的 0/255 PNG、绿色 ROI 缩略图和 report.json 中的一条记录。坐标 roi 为左、上、右、下，右和下为不包含的终点。失败时 roi 为空，输出全黑，调用方必须先检查 success。

- success 表示通过算法门限。passed 需要标注，要求背景误入像素 fp 为零，四边相对标注外接框的内缩量均在 0 至 50 原图像素之间。空传送带无框才合格。两者含义不同。
- inward_px 依次为左、上、右、下，正值向内，负值向外。fn 包含主动内缩损失。排查优先看 leaking_images、fp、inward_px、coverage 和所有回退样本。
- 面积占比默认下限 0.40，按已知大幅面样本初设，遇到小产品需复核。列和行多数支持拟合轴对齐矩形，可抑制窄夹具凸起。旋转、宽夹具和深色图案可能导致偏差。触发回退会按亮产品、暗背景尝试 Otsu，无法确认则拒绝。confidence 是网络候选的平均概率，不能当作回退置信度。
- 默认 inset_px 为 30，控制在原图上每边主动内缩的像素数。它不保证零泄漏。调节该值后可直接重跑 infer，无需重训。建议在验证集试 20、30、40、50，优先选无泄漏且拒绝率低、覆盖率高的设置，最后在留出集验收。
- 耗时包含预处理、模型调用及后处理，不含模型加载、原图读写、标签评估和文件编码。ONNX 模式使用 CPU 对照，不能代表 TensorRT 性能。

## 5. 导出和对照

```cmd
".venv\Scripts\python.exe" scripts\segformer\run.py export --weights "models\segformer\b2-01\best" --out "models\segformer\b2-01\best.onnx"
".venv\Scripts\python.exe" scripts\segformer\run.py infer --weights "models\segformer\b2-01\best.onnx" --images "datasets\segformer\one\images\val" --labels "datasets\segformer\one\labels\val" --out "outputs\segformer\b2-ort"
```

输入 image 为固定 [1,3,S,S] float32。灰度图先等比线性缩放，居中补 114，复制三通道并除以 255。ImageNet 标准化在模型内部。输出 logits 为 [1,2,S,S]，背景在前，产品在后。去补边、阈值化、矩形拟合、回退和原图内缩在图外执行。保持 size 和 fill 与训练一致。[C++ 独立库](cpp.md) 已实现 ONNX Runtime CPU 推理及后处理。
