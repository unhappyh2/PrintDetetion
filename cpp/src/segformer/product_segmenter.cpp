#include "pipeline.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <mutex>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>

namespace roi {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void validateTensor(Ort::Session& session, bool input, int size) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto name = input ? session.GetInputNameAllocated(0, allocator)
                      : session.GetOutputNameAllocated(0, allocator);
    auto info = input ? session.GetInputTypeInfo(0) : session.GetOutputTypeInfo(0);
    auto tensor = info.GetTensorTypeAndShapeInfo();
    const std::vector<int64_t> expected{1, input ? 3 : 2, size, size};
    if (std::string(name.get()) != (input ? "image" : "logits") ||
        tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || tensor.GetShape() != expected)
        throw std::invalid_argument("ONNX tensor name, type or size does not match pipeline.json");
}
} // namespace

struct ProductSegmenter::Impl {
    detail::Pipeline cfg;
    std::mutex lock;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "product_segmenter"};
    Ort::Session session{nullptr};
    cv::Mat canvas, prob;
    std::vector<float> input, output;
    Ort::Value image{nullptr}, logits{nullptr};

    Impl(const std::filesystem::path& model, const std::filesystem::path& pipeline)
        : cfg(detail::readPipeline(pipeline)) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        session = Ort::Session(env, model.c_str(), options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::invalid_argument("Expected one image input and one logits output");
        validateTensor(session, true, cfg.size);
        validateTensor(session, false, cfg.size);
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = [&](std::vector<float>& buffer, int channels) {
            std::array<int64_t, 4> dims{1, channels, cfg.size, cfg.size};
            buffer.resize(size_t(channels) * cfg.size * cfg.size);
            return Ort::Value::CreateTensor<float>(mem, buffer.data(), buffer.size(), dims.data(),
                                                   dims.size());
        };
        image = tensor(input, 3);
        logits = tensor(output, 2);
        prob.create(cfg.size, cfg.size, CV_32F);
    }

    SegmentResult run(const cv::Mat& src) {
        const auto start = Clock::now();
        auto area = detail::prepare(src, cfg, canvas);
        const size_t n = canvas.total();
        const auto* gray = canvas.ptr<unsigned char>();
        for (size_t i = 0; i < n; ++i)
            input[i] = input[n + i] = input[2 * n + i] = gray[i] / 255.0f;
        const char* inputs[] = {"image"};
        const char* outputs[] = {"logits"};
        const auto ready = Clock::now();
        session.Run(Ort::RunOptions{nullptr}, inputs, &image, 1, outputs, &logits, 1);
        const auto done = Clock::now();
        float* p = prob.ptr<float>();
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(output[i]) || !std::isfinite(output[i + n]))
                throw std::runtime_error("Non-finite segmentation logits");
            const float diff = std::clamp(output[i] - output[i + n], -80.f, 80.f);
            p[i] = 1.f / (1.f + std::exp(diff));
        }
        auto r = detail::locate(prob(area), canvas(area), src.size(), cfg);
        r.timing = {elapsed(start, ready), elapsed(ready, done), elapsed(done, Clock::now())};
        return r;
    }
};

ProductSegmenter::ProductSegmenter(const std::filesystem::path& model,
                                   const std::filesystem::path& pipeline)
    : impl_(std::make_unique<Impl>(model, pipeline)) {}
ProductSegmenter::~ProductSegmenter() = default;

SegmentResult ProductSegmenter::segment(const cv::Mat& image) {
    std::lock_guard<std::mutex> guard(impl_->lock);
    SegmentResult r;
    try {
        return impl_->run(image);
    } catch (const std::invalid_argument& ex) {
        r.status = SegmentStatus::InvalidInput;
        r.error = ex.what();
    } catch (const std::exception& ex) {
        r.status = SegmentStatus::InferenceError;
        r.error = ex.what();
    }
    return r;
}

bool ProductSegmenter::segmentMask(const cv::Mat& image, cv::Mat& maskOut,
                                   std::vector<cv::Point>* polyOut) {
    auto result = segment(image);
    maskOut = std::move(result.mask);
    if (polyOut)
        *polyOut = std::move(result.contour);
    return result.success;
}
} // namespace roi
