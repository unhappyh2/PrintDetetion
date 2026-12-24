# 在 Windows 生成独立的合成数据

在项目根目录的 CMD 运行，使用已有环境的 NumPy、OpenCV 和 tqdm。只运行 CPU 图像处理，不加载权重，不触发训练，不需要额外的图片生成服务。运行文件为 `scripts/segformer/generate.py` 和 `src/segformer/synthetic.py`，依赖项目现有的 `src/segformer/data.py`。

## 先看小样

```cmd
".venv\Scripts\python.exe" scripts\segformer\generate.py --count 24 --seed 5070 --out "datasets\generated\preview-01"
start "" "datasets\generated\preview-01\overview.jpg"
```

绿色轮廓只出现在预览中。检查是否把旧背景、夹具或明显的印刷内容裁到新纸边。默认将原始标注轮廓在 2048 宽尺度内收 4 像素后取材。可用 `--trim 0` 保留原标注内全部内容，或用 `--trim 8` 减少原背景混入。源标签本身漏掉的白边无法自动找回。新画面按合成时的可见纸面生成标注，不再额外内缩。

## 正式生成

```cmd
".venv\Scripts\python.exe" scripts\segformer\generate.py --count 2000 --seed 42 --out "datasets\generated\synthetic-01"
```

省略 --out 时自动使用 datasets 下 generated 文件夹里的新时间戳目录。指定输出目录时，必须位于输入根目录以外，且尚未存在。生成期间先在输出的同级临时目录写入并校验，全部完成才发布。中断后需要重跑。建议先用小样的文件夹大小按数量估算需要的磁盘空间。

### 输入

默认 --root 为 datasets\segformer，读取 one、two 等各批次下的 images\train 和 labels\train，也兼容直接在根目录下存放这两个子目录。可以把 --root 指向解压后的 samples 文件夹，此时要求 manifest.json 中的 split 为 train。正式生成建议直接使用服务器完整训练集。

仅接受 8 位图片、同名类别 0 归一化分割 TXT。空标签不作产品素材。按文件主名排除 8、Pic_2026_09_23_134820_3、Pic_2026_09_23_135212_7。改名副本与近似重复需要另行排查。脚本不会从原始训练目录移除这些文件，后续 prepare 真实数据时也需隔离保留图。

### 数量和分布

| 参数 | 默认值 | 含义 |
|---|---:|---|
| --count | 2000 | 总图数，含负样本 |
| --width | 2048 | 输出宽度，范围 320 到 4096，按场景改变高度 |
| --seed | 42 | 固定输入与环境下复现。不同批次使用不同种子以区分文件名 |
| --empty-ratio | 0.10 | 全部样张中的空带比例，设为 1 可单独生成空带 |
| --black-ratio | 0.50 | 全部样张中黑色孔带比例，其余分配给灰色旧带、金属面、浅米色带 |
| --clip-ratio | 0.25 | 有纸样张中添加上夹或下夹的比例 |
| --trim | 4 | 素材边缘内收像素数，按 2048 宽折算 |
| --previews | 24 | 预览数量上限，可设 1 到 100 |

先打乱素材再轮流分配，同一张大图只解码一次。保留纸张长宽比，随机选择超宽画面、偏移、接近满幅和常规布局，加入小角度旋转、光照不均、反光、阴影与成像噪声。夹具接触处从前景中扣除。空带由程序直接生成。比例按最接近的整数分配。

### 输出目录

```text
datasets/generated/synthetic-01/
  images/train/     8 位彩色 PNG，全画面
  labels/train/     同名分割多边形 TXT，空带为空文件
  masks/train/      单通道 PNG，背景 0、产品 255
  previews/         抽样小图
  overview.jpg      预览总图
  manifest.json     参数、排除项、来源、几何和场景记录
  summary.json      统计与校验数量
```

每张 TXT 都用项目的 reference 函数重新栅格化并与合成 Mask 对比。几何一致不代表原素材标注准确或模型效果提高。训练缓存另有 0、1、255 三种取值，不能将这里的二值 Mask 直接用作缓存。

生成的目录只包含训练样本，不进入现有 prepare 和 train。不要把合成图放入真实验证集。V2 的边界权重依赖原图像素尺寸，2048 宽图直接沿用 16K 的边界参数会放大容差范围。混合训练前要单独对齐尺度和真实数据采样比例。
