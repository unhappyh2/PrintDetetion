#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace roi {
const char* statusName(SegmentStatus s) noexcept {
    switch (s) {
    case SegmentStatus::NotRun:
        return "NOT_RUN";
    case SegmentStatus::Ok:
        return "OK";
    case SegmentStatus::InvalidInput:
        return "INVALID_INPUT";
    case SegmentStatus::InferenceError:
        return "INFERENCE_ERROR";
    case SegmentStatus::NoBox:
        return "NO_BOX";
    case SegmentStatus::MultiConflict:
        return "MULTI_CONFLICT";
    case SegmentStatus::SizeOutlier:
        return "SIZE_OUTLIER";
    case SegmentStatus::NonRectangular:
        return "NON_RECTANGULAR";
    case SegmentStatus::LowConfidence:
        return "LOW_CONF";
    case SegmentStatus::LowContrast:
        return "LOW_CONTRAST";
    case SegmentStatus::InvalidInset:
        return "INVALID_INSET";
    case SegmentStatus::FallbackFailed:
        return "FALLBACK_FAILED";
    }
    return "UNKNOWN";
}

bool SegmentResult::applyTo(cv::Mat& base) const {
    if (!success || mask.empty() || base.size() != mask.size() || base.type() != CV_8UC1)
        return false;
    // Both masks are binary. A nonzero template pixel inside the rectangle
    // guarantees a nonempty intersection, without another 8K/16K buffer.
    if (roi.empty() || (roi & cv::Rect({}, base.size())) != roi || !cv::countNonZero(base(roi)))
        return false;
    cv::bitwise_and(base, mask, base);
    return true;
}

namespace detail {
Pipeline readPipeline(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream)
        throw std::runtime_error("Cannot open " + path.u8string());
    std::string json((std::istreambuf_iterator<char>(stream)), {});
    cv::FileStorage fs(json,
                       cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    auto number = [](const cv::FileNode& parent, const char* name) {
        auto n = parent[name];
        if (!(n.isInt() || n.isReal()) || !std::isfinite(n.real()))
            throw std::invalid_argument(std::string("Invalid pipeline field: ") + name);
        return n.real();
    };
    auto integer = [&](const cv::FileNode& parent, const char* name) {
        auto v = number(parent, name);
        if (v < 0 || v > std::numeric_limits<int>::max() || v != std::floor(v))
            throw std::invalid_argument(std::string("Expected nonnegative integer: ") + name);
        return int(v);
    };
    auto g = fs["gate"];
    Pipeline p{integer(fs.root(), "size"),      integer(fs.root(), "fill"),  integer(g, "inset_px"),
               number(g, "threshold"),          number(g, "min_confidence"), number(g, "min_area"),
               number(g, "max_area"),           number(g, "min_aspect"),     number(g, "max_aspect"),
               number(g, "min_rectangularity"), number(g, "conflict_ratio"), number(g, "min_contrast")};
    if (!p.size || p.size % 32 || p.size > std::sqrt(std::numeric_limits<int>::max()) || p.fill > 255 ||
        p.inset > integer(g, "max_loss_px") || p.minArea <= 0 || p.minArea > p.maxArea ||
        p.maxArea > 1 || p.minAspect <= 0 || p.minAspect > p.maxAspect || p.minContrast < 0 ||
        p.minContrast > 255)
        throw std::invalid_argument("Invalid pipeline dimensions or gate ranges");
    for (double v : {p.threshold, p.minConfidence, p.minRectangularity, p.conflictRatio})
        if (v <= 0 || v > 1)
            throw std::invalid_argument("Invalid probability/ratio");
    return p;
}

cv::Rect prepare(const cv::Mat& image, const Pipeline& cfg, cv::Mat& canvas) {
    if (image.empty() || image.dims != 2 || (image.type() != CV_8UC1 && image.type() != CV_8UC3))
        throw std::invalid_argument("Expected a nonempty 8-bit grayscale or BGR template");
    double r = std::min(double(cfg.size) / image.cols, double(cfg.size) / image.rows);
    int w = int(std::nearbyint(image.cols * r)), h = int(std::nearbyint(image.rows * r));
    if (!w || !h)
        throw std::invalid_argument("Extreme aspect ratio");
    cv::Rect area((cfg.size - w) / 2, (cfg.size - h) / 2, w, h);
    cv::Mat gray;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;
    canvas.create(cfg.size, cfg.size, CV_8UC1);
    canvas.setTo(cfg.fill);
    cv::resize(gray, canvas(area), area.size(), 0, 0, cv::INTER_LINEAR);
    return area;
}
} // namespace detail
} // namespace roi
