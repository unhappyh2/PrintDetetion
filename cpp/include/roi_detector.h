// roi_detector.h — 8K/16K 印刷品粗定位核心库对外接口 (阶段一冻结)。
//
// 依赖: C++17。类型通过前置声明/POD 隔离, 保证本头文件不引入 Qt/OpenCV/TensorRT
// 头依赖, 便于下一阶段零成本嵌入 Qt 主工程 (agent.md 红线 3.1)。
//
// 阶段二实现时: cv::Rect/cv::Mat 由实现层封装为 POD (x/y/width/height, 裸指针+尺寸),
// 本文件只定义纯数据结构。
//
// 训推一致性红线 (agent.md 3.3, <1px): Letterbox 公式与 Python 基准
// src/printdetetion/verify.py 的 letterbox_params/box_to_original 逐位对齐 —
// 详见其 docstring (银行家舍入 std::nearbyint、double 全程、除以 r 勿乘 1/r、
// NMS std::stable_sort 且 iou >= thresh 抑制、conf 过滤含等号)。

#pragma once

#include <cstdint>
#include <string>

namespace roi {

// 各环节耗时统计 (毫秒)。
struct TimingStats {
    float preprocess_ms = 0.0f;             // Letterbox 缩放 + 归一化 + H2D 拷贝
    float infer_ms = 0.0f;                  // TensorRT 执行
    float postprocess_and_fallback_ms = 0.0f;  // 反算 + 门禁 + 传统兜底 + Mask
};

// 轴对齐矩形, 像素坐标。
struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// 单通道 8-bit 掩码 (0/255), 非拥有指针 — 指向实现层拥有的缓冲,
// 生命周期与对应 RoiDetectResult 一致 (阶段二实现决定存储方式)。
struct Mask8U {
    int width = 0;
    int height = 0;
    const uint8_t* data = nullptr;  // 行主序, step == width
};

// 检测结果。reason_code:
//   OK               — CNN 正常命中
//   NO_BOX            — 无候选框
//   LOW_CONF          — 置信度低于阈值
//   SIZE_OUTLIER      — 框面积/宽高比越界
//   MULTI_CONFLICT    — 多框冲突
//   FALLBACK_FAILED   — 传统兜底也失败
struct RoiDetectResult {
    bool success = false;       // 拿到有效矩形框 (CNN 命中或兜底成功)
    bool is_fallback = false;   // 触发传统方法兜底
    std::string reason_code;
    Rect roi_box;               // 反算原图 + 安全边距 + clamp 后
    float confidence = 0.0f;
    bool has_mask = false;
    Mask8U mask;                // has_mask 为 true 时有效
    TimingStats timing;
};

// 运行参数, 全部来自 config/ 文件 (agent.md 红线 3.4, 禁止硬编码)。
struct RoiDetectConfig {
    std::string engine_path;   // TensorRT engine
    int input_size = 640;      // Letterbox 目标边长 S
    float conf_thresh = 0.25f;
    float margin_ratio = 0.02f;    // 反算后安全外扩比例 (1%-3%)
    float min_area_ratio = 0.005f;  // 门禁: 框面积 / 图面积 下限
    float max_area_ratio = 0.95f;   // 门禁: 上限
    float max_aspect_ratio = 10.0f;  // 门禁: 宽高比上限
    bool generate_mask = false;
};

}  // namespace roi
