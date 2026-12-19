# 8K/16K 线扫印刷检测 — 阶段一 Python 工程设计 (方案 B: uv 包布局)

日期: 2026-12-10
状态: 已批准

## 1. 背景与范围

依据 `docs/8k_16k_cnn.md` (实施方案) 与 `agent.md` (工程红线), 本设计覆盖**阶段一**: 数据整理 + 半自动预标注 + YOLO 训练/导出/验证框架搭建。

**当前状态**: 有历史 8K/16K 原图, 无标注。Mac 写代码跑 smoke test, 4070 机器跑真训练。

**不在本阶段范围** (阶段二): C++ 核心库实现、TensorRT engine 生成、Qt 主软件接入。阶段二只冻结接口头文件 `cpp/include/roi_detector.h`。

## 2. 目录结构 (方案 B, 用户选定)

```text
PrintDetetion/
├── pyproject.toml            # uv 管理; deps: ultralytics, opencv-python, numpy, pyyaml, pytest
├── .gitignore                # models/, datasets/ 大文件, outputs/
├── configs/
│   ├── preannotate.json      # 预标注参数: 阈值方式/核大小/尺寸过滤
│   ├── train.yaml            # 训练超参: 模型档位, imgsz, epochs, batch
│   └── dataset.yaml          # ultralytics 数据集配置 (由 dataset.py 生成维护)
├── src/printdetetion/
│   ├── __init__.py
│   ├── cli.py                # argparse 子命令入口 (uv run printdetetion <cmd>)
│   ├── config.py             # 配置加载 (JSON/YAML, 缺文件明确报错)
│   ├── preannotate.py        # 半自动预标注
│   ├── dataset.py            # 划分 train/val (90/10), 生成 dataset.yaml
│   ├── train.py              # ultralytics 训练封装, device 自适应 cuda>mps>cpu
│   ├── export.py             # .pt → ONNX (静态 640)
│   └── verify.py             # Python 推理 + letterbox 反算原图框 → boxes.json
├── cpp/                      # 阶段二占位 (根级 src/ 已归 Python, 已批准调整)
│   ├── include/roi_detector.h    # 接口结构体, 阶段一冻结
│   ├── src/                  # .gitkeep
│   ├── app/                  # .gitkeep
│   └── CMakeLists.txt        # 阶段二填充
├── models/                   # .pt/.onnx/.engine (gitignore)
├── datasets/                 # 原图 + YOLO txt + 划分 (gitignore 大图)
├── outputs/                  # 预标注可视化图 / 验证输出 (gitignore)
└── tests/                    # 合成图 smoke test, 无 GPU 依赖
```

**与 agent.md 目录红线的偏差 (已获用户批准)**: 根级 `src/` 已被 uv 脚手架用作 Python 包, C++ 工程移至 `cpp/`。其余红线不变。

## 3. 模块设计

### 3.1 config.py — 配置加载
- `load_json(path)` / `load_yaml(path)`, 文件缺失时报错信息含路径与期望键。
- 所有阈值、边距、输入尺寸从 `configs/` 加载, 禁止硬编码 (红线 3.4)。

### 3.2 preannotate.py — 半自动预标注
- 输入: 原图目录 + `configs/preannotate.json`。
- 算法 (与阶段二 C++ 兜底同源): 灰度化 → 阈值分割 (固定值或 Otsu, 可配) → 形态学闭运算填洞 → 最大轮廓 → `cv::boundingRect` 轴对齐矩形 → YOLO 归一化 txt (`class cx cy w h`, class=0)。
- 输出: `datasets/labels/<stem>.txt` + `outputs/preannot/<stem>.jpg` 带框缩略图 (长边 1600, 供人工快筛)。
- 无轮廓 / 尺寸过滤淘汰的图 → skip 报告 `outputs/preannot/_skip_report.json` (原因 + 轮廓面积), 不写假标注。
- 汇总: 处理数 / 标注数 / 淘汰数打印。

### 3.3 dataset.py — 划分
- 90/10 划分 train/val (按文件名 hash 稳定分桶, 可复现)。
- 生成 `configs/dataset.yaml` (path, train, val, nc=1, names=["print"])。
- 样本数下限 assert (可配, 默认 val >= 2)。

### 3.4 train.py — 训练
- 读 `configs/train.yaml`: model (默认 yolov8n.pt), imgsz (默认 640), epochs, batch, device。
- device 自适应: `cuda` > `mps` > `cpu`, 显式打印所选设备。
- ultralytics 原生 Letterbox 前处理即训推一致的 Python 基准。

### 3.5 export.py — 导出
- `.pt` → ONNX, 静态输入 640×640, opset 由配置控制 (默认 12), `dynamic=False`。
- TensorRT engine 生成在 4070 机器执行 (`trtexec` 命令行记录在 spec, 不进代码)。

### 3.6 verify.py — 验证基准
- 输入: ONNX + 测试图目录。Python 端 Letterbox (等比缩放, 补边 114, 归一化 1/255) → 推理 → 反算原图坐标 → `outputs/verify/boxes.json` (每图: 文件名, 框 [x1,y1,x2,y2], 置信度)。
- **此模块即训推一致性基准**: 阶段二 C++ 与此 JSON 对齐, 误差 < 1px。

### 3.7 cli.py — 入口
- 子命令: `preannotate` / `split` / `train` / `export` / `verify`, 各自带 `--config` 与目录参数。
- `pyproject.toml` `[project.scripts]` 已有 `printdetetion` 入口, 指向 cli。

## 4. cpp/include/roi_detector.h — 阶段一冻结接口

```cpp
struct RoiDetectResult {
    bool success;
    bool is_fallback;
    std::string reason_code;   // OK/NO_BOX/LOW_CONF/SIZE_OUTLIER/MULTI_CONFLICT/FALLBACK_FAILED
    cv::Rect roi_box;          // 反算原图 + 安全边距 + clamp 后
    float confidence;
    cv::Mat mask;              // 可选 CV_8UC1 0/255
    TimingStats timing;        // preprocess_ms/infer_ms/postprocess_and_fallback_ms
};
```

仅结构体定义 + 注释, 不含实现 (无 OpenCV/TensorRT 依赖问题 — 阶段二再决定是否用前置声明替代 cv 类型)。

## 5. Smoke test (tests/)

- numpy/cv2 合成图: 深背景 + 亮矩形, 多尺寸含 8K 模拟。
- 断言: preannotate 输出框贴合合成矩形 (IoU > 0.98); 空图进 skip 报告; dataset 划分可复现。
- `uv run pytest`, 无 GPU / 无真实数据依赖。

## 6. 验收

1. `uv run pytest` 通过 (合成图全流程)。
2. `uv run printdetetion preannotate --images <dir> --config configs/preannotate.json` 对真实图目录可跑, 输出标注 + 可视化 + skip 报告。
3. 4070 机器: `train` → `export` → `verify` 全链路可跑通 (用户执行)。
4. 接口头文件 `cpp/include/roi_detector.h` 冻结。
