#include "pipeline.h"
#include "segformer/product_segmenter.h"
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#define CHECK(expr)                                                                                     \
    do {                                                                                                \
        if (!(expr))                                                                                    \
            throw std::runtime_error(#expr);                                                            \
    } while (0)
using namespace roi;

int main(int argc, char** argv) {
    CHECK(argc == 2);
    auto cfg = detail::readPipeline(argv[1]);
    cfg.inset = 2;
    cv::Mat bg = cv::Mat::zeros(100, 160, CV_8UC1);
    cv::Mat gray = bg.clone();
    gray(cv::Rect(4, 5, 152, 90)).setTo(220);
    gray(cv::Rect(75, 0, 9, 5)).setTo(220);  // clamp
    gray(cv::Rect(45, 40, 25, 10)).setTo(0); // dark print
    cv::Mat prob;
    gray.convertTo(prob, CV_32F, 1. / 255);
    auto a = detail::locate(prob, gray, {1600, 1000}, cfg);
    CHECK(a.success && !a.isFallback && a.confidence.has_value());
    CHECK(a.rawRoi == cv::Rect(40, 50, 1520, 900));
    CHECK(a.roi == cv::Rect(42, 52, 1516, 896));
    CHECK(a.mask.type() == CV_8UC1 && a.mask.size() == cv::Size(1600, 1000));
    CHECK(cv::countNonZero(a.mask) == a.roi.area());
    cv::Mat drawn = cv::Mat::zeros(a.mask.size(), CV_8UC1);
    cv::fillPoly(drawn, std::vector<std::vector<cv::Point>>{a.contour}, cv::Scalar(255));
    CHECK(cv::countNonZero(drawn != a.mask) == 0);
    cv::Mat base(a.mask.size(), CV_8UC1, cv::Scalar(255));
    base.row(88).setTo(0);
    CHECK(a.applyTo(base) && cv::countNonZero(base) == a.roi.area() - a.roi.width);
    CHECK(!a.applyTo(bg));
    base.setTo(0);
    CHECK(!a.applyTo(base));
    prob.setTo(0);
    auto b = detail::locate(prob, gray, gray.size(), cfg);
    CHECK(b.success && b.isFallback && b.networkReason == SegmentStatus::NoBox);
    CHECK(!b.confidence && b.roi == cv::Rect(6, 7, 148, 86));
    auto c = detail::locate(prob, bg, bg.size(), cfg);
    CHECK(!c.success && c.status == SegmentStatus::FallbackFailed && c.mask.empty());
    CHECK(!c.applyTo(base) && c.fallbackReason == SegmentStatus::LowContrast);
    prob.colRange(0, 70).setTo(1);
    prob.colRange(90, 160).setTo(1);
    CHECK(detail::locate(prob, bg, bg.size(), cfg).networkReason == SegmentStatus::MultiConflict);
    prob.setTo(0.6);
    CHECK(detail::locate(prob, bg, bg.size(), cfg).networkReason == SegmentStatus::LowConfidence);
    prob.setTo(1);
    CHECK(detail::locate(prob, bg, {4, 4}, cfg).status == SegmentStatus::InvalidInset);
    cfg.size = 64;
    cv::Mat color;
    cv::cvtColor(gray, color, cv::COLOR_GRAY2BGR);
    cv::Mat canvas;
    auto area = detail::prepare(color.colRange(1, 159), cfg, canvas);
    CHECK(area == cv::Rect(0, 11, 64, 41) && canvas.at<uchar>(0, 0) == cfg.fill);
    cv::Mat ref;
    cv::resize(gray.colRange(1, 159), ref, area.size());
    CHECK(cv::countNonZero(ref != canvas(area)) == 0);
    std::cout << "OK\n";
}
