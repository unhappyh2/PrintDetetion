#include "segformer/product_segmenter.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace roi;

static std::string quote(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\')
            out << '\\' << c;
        else if (c < 32)
            out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c);
        else
            out << c;
    }
    return out.str() + '"';
}

static cv::Mat readImage(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<unsigned char> data(fs::file_size(path));
    f.read(reinterpret_cast<char*>(data.data()), data.size());
    return cv::imdecode(data, cv::IMREAD_UNCHANGED);
}

static void save(const fs::path& path, const cv::Mat& image) {
    std::vector<unsigned char> data;
    if (!cv::imencode(path.extension().string(), image, data))
        throw std::runtime_error("Image encoding failed");
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    f.close();
}

static std::string box(cv::Rect r) {
    if (r.empty())
        return "null";
    std::ostringstream out;
    out << '[' << r.x << ',' << r.y << ',' << r.br().x << ',' << r.br().y << ']';
    return out.str();
}

static void preview(const fs::path& path, const cv::Mat& src, const SegmentResult& result) {
    double scale = std::min(1., 1600. / std::max(src.cols, src.rows));
    cv::Mat view;
    cv::resize(src, view,
               {std::max(1, cvRound(src.cols * scale)), std::max(1, cvRound(src.rows * scale))}, 0, 0,
               cv::INTER_AREA);
    if (view.channels() == 1)
        cv::cvtColor(view, view, cv::COLOR_GRAY2BGR);
    if (result.success) {
        auto r = result.roi;
        cv::rectangle(view, r.tl() * scale, (r.br() - cv::Point(1, 1)) * scale,
                      result.isFallback ? cv::Scalar(0, 165, 255) : cv::Scalar(0, 225, 0), 2);
    } else {
        cv::putText(view, statusName(result.status), {5, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    {0, 0, 255}, 2);
    }
    save(path, view);
}

static int run(fs::path model, fs::path config, fs::path folder, fs::path dest) {
    std::vector<fs::path> files;
    std::set<std::string> stems;
    const std::set<std::string> exts = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"};
    for (auto& entry : fs::directory_iterator(folder)) {
        auto path = entry.path();
        auto ext = path.extension().u8string();
        for (char& c : ext)
            c = char(std::tolower(static_cast<unsigned char>(c)));
        if (!entry.is_regular_file() || !exts.count(ext))
            continue;
        if (!stems.insert(path.stem().u8string()).second)
            throw std::runtime_error("Duplicate image stem");
        files.push_back(path);
    }
    if (files.empty())
        throw std::runtime_error("No test images");
    std::sort(files.begin(), files.end());
    ProductSegmenter detector(model, config);
    if (!fs::create_directories(dest))
        throw std::runtime_error("Use a new output directory");
    fs::create_directory(dest / "masks");
    fs::create_directory(dest / "vis");
    std::ofstream report(dest / "report.json");
    report.exceptions(std::ios::failbit | std::ios::badbit);
    report << std::boolalpha << std::setprecision(10) << "{\"model\":" << quote(model.u8string())
           << ",\"pipeline\":" << quote(config.u8string()) << ",\"rows\":[\n";
    size_t count = 0, ok = 0, fallback = 0;
    bool error = false;
    double sum = 0, peak = 0;
    for (const auto& file : files) {
        auto src = readImage(file);
        auto r = detector.segment(src);
        if (r.status == SegmentStatus::InvalidInput || r.status == SegmentStatus::InferenceError)
            error = true;
        if (!src.empty() && (src.type() == CV_8UC1 || src.type() == CV_8UC3)) {
            if (!r.success)
                r.mask = cv::Mat::zeros(src.size(), CV_8UC1);
            save(dest / "masks" / fs::u8path(file.stem().u8string() + ".png"), r.mask);
            preview(dest / "vis" / fs::u8path(file.stem().u8string() + ".jpg"), src, r);
        }
        auto t = r.timing;
        ok += r.success;
        fallback += r.isFallback;
        sum += t.totalMs();
        peak = std::max(peak, t.totalMs());
        std::cout << file.filename().u8string() << " " << statusName(r.status) << " roi=" << box(r.roi)
                  << " preprocess=" << t.preprocessMs << " infer=" << t.inferMs
                  << " post=" << t.postprocessAndFallbackMs << " ms " << r.error << '\n';
        if (count++)
            report << ",\n";
        report << "{\"file\":" << quote(file.filename().u8string()) << ",\"success\":" << r.success
               << ",\"roi\":" << box(r.roi) << ",\"raw_roi\":" << box(r.rawRoi)
               << ",\"is_fallback\":" << r.isFallback << ",\"confidence\":";
        if (r.confidence)
            report << *r.confidence;
        else
            report << "null";
        const auto reason = r.success ? r.networkReason : r.status;
        report << ",\"status\":" << quote(statusName(r.status))
               << ",\"reason_code\":" << quote(statusName(reason))
               << ",\"network_reason\":" << quote(statusName(r.networkReason)) << ",\"fallback_reason\":"
               << (r.isFallback ? quote(statusName(r.fallbackReason)) : "null")
               << ",\"error\":" << quote(r.error) << ",\"preprocess_ms\":" << t.preprocessMs
               << ",\"infer_ms\":" << t.inferMs
               << ",\"postprocess_and_fallback_ms\":" << t.postprocessAndFallbackMs
               << ",\"total_ms\":" << t.totalMs() << '}';
    }
    report << "\n],\"summary\":{\"total\":" << count << ",\"success_rate\":" << double(ok) / count
           << ",\"fallback_rate\":" << double(fallback) / count << ",\"mean_ms\":" << sum / count
           << ",\"max_ms\":" << peak << "}}\n";
    report.close();
    std::cout << "success=" << ok << "/" << count << " fallback=" << fallback << "/" << count
              << " mean=" << sum / count << " max=" << peak << " ms\n";
    return error ? 2 : 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    if (argc != 5) {
        std::cerr << "Usage: segformer_test model.onnx pipeline.json images_dir new_output_dir\n";
        return 1;
    }
    try {
        return run(argv[1], argv[2], argv[3], argv[4]);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
