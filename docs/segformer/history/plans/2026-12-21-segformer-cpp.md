# SegFormer C++ Implementation Plan

> **For agentic workers:** Use executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal** 以真实模板验证独立建模库和 Python 的一致性。

**Architecture** 将公开的 ProductSegmenter 与内部的预处理、推理和后处理隔离。测试程序独立读写文件，库不依赖 Qt。

**Tech Stack** C++17、OpenCV、ONNX Runtime、CMake、CTest、Python。

---

- [x] 使用 best/pipeline.json 执行 export 和 infer，记录真实图的 PyTorch、ONNX 基准。保留原始输入。
- [x] 在 tests/segformer/segmenter_test.cpp 覆盖拟合、兜底、边界、Mask 和错误处理。先验证缺失实现，再由 cpp/CMakeLists.txt 注册测试。
- [x] 在 cpp/include/segformer/product_segmenter.h 定义模型实例、结果和掩码合并入口。cpp/src/segformer 中实现配置校验、模型张量验证、推理和后处理。运行 ctest --test-dir outputs/segformer/build --output-on-failure。
- [x] 用 cpp/app/segformer_test.cpp 批量输出掩码、预览及报告。比较三端半开坐标、每个像素和兜底标志。用无效配置确认模型尺寸错误在初始化时拦截。
- [x] 在 docs/segformer/cpp.md 记录构建、运行、部署与 Qt 集成约定，复跑 Python 与 C++ 回归测试。
