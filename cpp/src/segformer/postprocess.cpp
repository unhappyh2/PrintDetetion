#include "pipeline.h"
#include "segformer/geometry.h"
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif
#include <algorithm>

namespace roi::detail {
namespace {
using Status = SegmentStatus;

Status fit(const cv::Mat& binary, const Pipeline& p, cv::Rect& box, const cv::Mat& prob,
           std::optional<float>& confidence) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return Status::NoBox;
    auto largest = contours.begin();
    double first = -1, second = -1;
    for (auto it = contours.begin(); it != contours.end(); ++it) {
        double a = cv::contourArea(*it);
        if (a > first) {
            second = first;
            first = a;
            largest = it;
        } else
            second = std::max(a, second);
    }
    if (second >= first * p.conflictRatio)
        return Status::MultiConflict;
    cv::Mat filled = cv::Mat::zeros(binary.size(), CV_8UC1);
    cv::drawContours(filled, contours, int(largest - contours.begin()), cv::Scalar(1), cv::FILLED);
    auto bounds = cv::boundingRect(*largest);
    // A clamp or tab should not shift the entire edge. Fill internal print holes first.
    cv::Mat cols, rows;
    cv::reduce(filled, cols, 0, cv::REDUCE_SUM, CV_32S);
    cv::reduce(filled, rows, 1, cv::REDUCE_SUM, CV_32S);
    auto xs = cv::boundingRect(cols > bounds.height / 2);
    auto ys = cv::boundingRect(rows > bounds.width / 2);
    if (xs.empty() || ys.empty())
        return Status::NonRectangular;
    box = {xs.x, ys.y, xs.width, ys.height};
    double area = box.area(), fraction = area / binary.total(), aspect = double(box.width) / box.height;
    if (fraction < p.minArea || fraction > p.maxArea || aspect < p.minAspect || aspect > p.maxAspect)
        return Status::SizeOutlier;
    double hits = cv::countNonZero(filled(box));
    if (hits / (area + cv::countNonZero(filled) - hits) < p.minRectangularity)
        return Status::NonRectangular;
    if (!prob.empty()) {
        confidence = float(cv::mean(prob(box))[0]);
        if (*confidence < p.minConfidence)
            return Status::LowConfidence;
    }
    return Status::Ok;
}
} // namespace

SegmentResult locate(const cv::Mat& prob, const cv::Mat& gray, cv::Size original, const Pipeline& p) {
    SegmentResult r;
    cv::Rect box;
    r.networkReason = fit(prob >= p.threshold, p, box, prob, r.confidence);
    r.isFallback = r.networkReason != Status::Ok;
    if (r.isFallback) {
        r.confidence.reset();
        cv::Mat fg;
        cv::threshold(gray, fg, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        const auto n = cv::countNonZero(fg);
        r.fallbackReason = Status::LowContrast;
        if (n > 0 && size_t(n) < fg.total() &&
            cv::mean(gray, fg)[0] - cv::mean(gray, ~fg)[0] >= p.minContrast)
            r.fallbackReason = fit(fg, p, box, {}, r.confidence);
        if (r.fallbackReason != Status::Ok) {
            r.status = Status::FallbackFailed;
            return r;
        }
    }
    auto restore = [&](int inset) {
        auto rect = restore_segment({box.x, box.y, box.width, box.height}, gray.cols, gray.rows,
                                    original.width, original.height, inset);
        return rect ? cv::Rect(rect->x, rect->y, rect->width, rect->height) : cv::Rect{};
    };
    r.rawRoi = restore(0);
    r.roi = restore(p.inset);
    if (r.roi.empty()) {
        r.status = Status::InvalidInset;
        return r;
    }
    r.mask = cv::Mat::zeros(original, CV_8UC1);
    r.mask(r.roi).setTo(255);
    const auto a = r.roi.tl(), b = r.roi.br() - cv::Point(1, 1);
    r.contour = {a, {b.x, a.y}, b, {a.x, b.y}};
    r.success = true;
    r.status = Status::Ok;
    return r;
}
} // namespace roi::detail
