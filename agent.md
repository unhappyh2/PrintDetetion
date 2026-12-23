# AGENTS.md — 8K/16K 线扫印刷品 SegFormer 分割（Python 管线与 C++ 部署）

## 1. 当前阶段定位与边界（Important）

* **本阶段严禁修改原有 Qt 业务软件代码**：所有开发与调试均在独立的模型训练目录和独立的 C++ 测试工程（TestBench）中进行，产物以静态库/头文件形式对接。
* **技术方案**：SegFormer 语义分割产品前景，输出原图尺寸的 8-bit Mask（0/255），推理端按配置内缩（V1 默认每边 30 像素，V2 为 0 靠边界损失贴边）。YOLO 检测方案已废弃删除，历史资料仅存于 `docs/segformer/history/`。
* **输入与环境**：`8K/16K` 分辨率 `8-bit` 线扫图像（单张单品，不锈钢滚筒传送带背景，打光后背景偏白亮、产品灰度偏低）。部署端 C++ 使用 OpenCV + ONNX Runtime；TensorRT 与性能验收另行进行。

## 2. 项目目录结构（实际布局）

```text
PrintDetetion/
├── configs/segformer/       # segmentation.yaml (V1)、segmentation_v2.yaml (V2 微调)
├── cpp/                     # 纯 C++ 核心库: include/segformer、src/segformer、app/
├── src/segformer/           # Python: config、data、boundary、network、train、infer、export、verify
├── scripts/segformer/       # run.py 统一入口、compare.py 三端对比、运行测试.command
├── tests/segformer/         # pytest 用例 + C++ 单元测试
├── datasets/segformer/      # 批次数据 one/two/… + cache（不进 git）
├── models/segformer/        # best/last/history.jsonl/onnx（不进 git）
└── outputs/segformer/       # 推理与验收输出（不进 git）
```

数据按批次追加：每个批次目录内为 `images/{train,val}` 与 `labels/{train,val}`；`prepare` 扫描全部批次增量更新同一 cache，像素查重跳过重复并警告。

## 3. 编码与工程红线（Must Follow）

### 3.1 解耦与可移植性（为后续接入 Qt 铺路）
* `cpp/include` 与 `cpp/src` 下的核心库**严禁引入任何 Qt 头文件或 UI 依赖**，仅依赖 C++17 标准库、OpenCV 和 ONNX Runtime，确保可直接编译为静态库嵌入主软件。
* 对外接口为 `cpp/include/segformer/product_segmenter.h`：构造传入模型与 pipeline.json 路径，加载失败抛异常；`segment` 返回独立 Mask 与内缩后角点轮廓，`segmentMask` 提供轻量调用；实例可被多个建模线程共享，内部串行使用推理缓冲。

### 3.2 大图规范
* 处理 `8K/16K` 原图时减少不必要的 `cv::Mat::clone()` 全图拷贝；推理缓冲在初始化阶段预分配并复用，**严禁每帧重复申请释放**。
* 调试程序（`segformer_test`）按图输出耗时统计（预处理/推理/后处理），供端到端节拍评估；TensorRT 优化时沿用同一口径。

### 3.3 训推一致性（严格对齐）
* 预处理细节（等比 Letterbox 缩放、补边值 `114`、灰度复制三通道、`1/255` 缩放、ImageNet 标准化在模型内部）必须在 Python 导出端、ONNX 端与 C++ 端完全一致。
* 每次更新模型或修改预处理后，必须跑三端对比（`scripts/segformer/compare.py`）：同一测试图 torch / Python-ONNX / C++ 的状态、半开坐标与 Mask 像素逐项一致，任意差异非零退出。
* 反算回原图的坐标使用银行家舍入（`std::nearbyint`），与 Python `letterbox_params`/`restore_segment` 逐位对齐，误差须小于 1 像素（`tests/segformer/segmenter_test.cpp` 覆盖）。

### 3.4 边界安全与门禁
* 反算回原图的矩形必须裁剪到 `[0, width-1]`、`[0, height-1]`，并校验宽高为正，杜绝越界访问。
* 网络结果通过门禁（置信度、面积占比、长宽比、矩形度、冲突比、对比度）后给出 `roi`；门禁不过按亮产品/暗背景尝试 Otsu 兜底，无法确认则拒绝并给出 `fallback_reason`。运行时异常直接上报，不走兜底。
* 所有阈值、内缩量与门禁区间从 pipeline.json / YAML 配置加载，**禁止硬编码**。

## 4. 调试验证要求

AI 助手在生成或修改代码时，需确保验证能力持续可用：
1. **批量目录推理**：指定测试图目录批量处理，汇总 success_rate、fallback_rate 与耗时（`run.py infer` 与 C++ `segformer_test`）。
2. **Mask 与可视化落盘**：原始尺寸 0/255 PNG、绿色 ROI 缩略图、`report.json` 逐图记录（`raw_roi` 为内缩前坐标）。
3. **带标注验收**：传入 `--labels` 后检查 `fp`（背景误入必须为零才算 passed）、`inward_px`（四边内缩量）与 `passed`；网络置信度不能代替这项验收。
4. **边界用例覆盖**：正常单品、低对比度/反光、空传送带（无框才合格）、非标准长宽比线扫图。
5. **回归测试**：`uv run --locked pytest -q tests/segformer` 全绿；C++ 侧 `ctest --test-dir outputs/segformer/build-win -C Release`。
