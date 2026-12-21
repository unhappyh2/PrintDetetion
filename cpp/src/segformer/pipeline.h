#pragma once
#include "segformer/product_segmenter.h"

namespace roi::detail {
struct Pipeline {
    int size, fill, inset;
    double threshold, minConfidence, minArea, maxArea, minAspect, maxAspect;
    double minRectangularity, conflictRatio, minContrast;
};
Pipeline readPipeline(const std::filesystem::path& path);
cv::Rect prepare(const cv::Mat& image, const Pipeline& cfg, cv::Mat& canvas);
SegmentResult locate(const cv::Mat& prob, const cv::Mat& gray, cv::Size original, const Pipeline& cfg);
} // namespace roi::detail
