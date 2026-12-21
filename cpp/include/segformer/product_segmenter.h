#pragma once

#include <filesystem>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace roi {
enum class SegmentStatus {
    NotRun,
    Ok,
    InvalidInput,
    InferenceError,
    NoBox,
    MultiConflict,
    SizeOutlier,
    NonRectangular,
    LowConfidence,
    LowContrast,
    InvalidInset,
    FallbackFailed
};
const char* statusName(SegmentStatus status) noexcept;

struct SegmentTiming {
    double preprocessMs = 0, inferMs = 0, postprocessAndFallbackMs = 0;
    double totalMs() const { return preprocessMs + inferMs + postprocessAndFallbackMs; }
};

struct SegmentResult {
    bool success = false, isFallback = false;
    SegmentStatus status = SegmentStatus::NotRun;
    SegmentStatus networkReason = SegmentStatus::NotRun;
    SegmentStatus fallbackReason = SegmentStatus::NotRun;
    std::optional<float> confidence; // unavailable for traditional fallback
    cv::Rect rawRoi, roi;            // half-open, in the input Mat
    cv::Mat mask;                    // CV_8UC1 0/255, owns storage, empty on error
    std::vector<cv::Point> contour;  // inclusive corners of the final rectangle
    SegmentTiming timing;
    std::string error;

    // Intersect with the caller's binary template mask. Reject empty intersections.
    // On failure, leave the caller's mask unchanged and do not build a template.
    bool applyTo(cv::Mat& templateMask) const;
};

class ProductSegmenter final {
  public:
    // Load once. Throws on missing files, invalid gates or incompatible ONNX tensors.
    ProductSegmenter(const std::filesystem::path& model, const std::filesystem::path& pipeline);
    ~ProductSegmenter();
    ProductSegmenter(const ProductSegmenter&) = delete;
    ProductSegmenter& operator=(const ProductSegmenter&) = delete;

    // Synchronous, serialized per instance. Input is borrowed, CV_8UC1 or BGR CV_8UC3.
    [[nodiscard]] SegmentResult segment(const cv::Mat& image);
    [[nodiscard]] bool segmentMask(const cv::Mat& image, cv::Mat& maskOut,
                                   std::vector<cv::Point>* polyOut = nullptr);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace roi
