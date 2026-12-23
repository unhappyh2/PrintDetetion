#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace roi {
// 轴对齐矩形, 像素坐标。
struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// Input rect in unpadded segmentation map, half-open. Default rounding: ties to even.
inline std::optional<Rect> restore_segment(Rect box, int map_w, int map_h,
                                           int width, int height, int inset) {
    if (map_w <= 0 || map_h <= 0 || width <= 0 || height <= 0 || inset < 0 ||
        inset > std::min(width, height) / 2 ||
        box.x < 0 || box.y < 0 || box.width <= 0 || box.height <= 0 ||
        box.x > map_w - box.width || box.y > map_h - box.height) {
        return std::nullopt;
    }
    auto edge = [](int i, int n, int extent, int offset) {
        const double value = std::nearbyint(double(i) * extent / n) + offset;
        return static_cast<int>(std::clamp(value, 0.0, double(extent)));
    };
    int x = edge(box.x, map_w, width, inset);
    int y = edge(box.y, map_h, height, inset);
    int right = edge(box.x + box.width, map_w, width, -inset);
    int bottom = edge(box.y + box.height, map_h, height, -inset);
    if (right <= x || bottom <= y) return std::nullopt;
    return Rect{x, y, right - x, bottom - y};
}
}  // namespace roi
