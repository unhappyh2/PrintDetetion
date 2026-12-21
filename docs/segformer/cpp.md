# SegFormer 模板定位库和独立测试程序

本阶段使用 ONNX Runtime CPU 验证建模输出。原 Qt 工程无需改动。程序仅在需要生成产品区域时调用，不接管 VisionPrint 的实时缺陷检测。Windows RTX 5070 上的 TensorRT 和性能验收另行进行。

## Mac 双击运行

把图片放进 `datasets/test`，在 Finder 里双击 `scripts/segformer/运行测试.command`。脚本使用 `models/segformer/b2-05/onnx` 中的模型和配置，运行已编译的 Release 程序。单张图片完成后自动打开预览，多张图片会打开预览目录。每次输出独立保存在 `outputs/segformer/b2-05/runs/` 下。缺少可执行文件时，脚本会用本机的 CMake、OpenCV 和 ONNX Runtime 重新构建。

## 1. Windows CMD 构建

在 PrintDetetion 根目录执行。增量包按原目录解压，包含模型、匹配的配置和 C++ 源码，不含原图和第三方 SDK。准备 VS2022 x64 C++、CMake 3.20+、本地 ONNX Runtime C++ x64 SDK。ORT_ROOT 目录下需要 include 和 lib，后者应包含 onnxruntime.lib 和 onnxruntime.dll。仅安装 Python 包无法满足 C++ 头文件需求。

下面使用旧 XFVision 工程自带的 OpenCV 4.13 头文件和 LIB 目录。请按实际路径设置三个根目录。编译期间无需联网。

```cmd
cd /d "D:\PrintDetetion"
set "ORT_ROOT=D:\SDK\onnxruntime-win-x64"
set "XFVISION_ROOT=D:\xfvisionwang"
set "PATH=%ORT_ROOT%\lib;%XFVISION_ROOT%\LIB;%PATH%"
cmake -S cpp -B outputs\segformer\build-win -G "Visual Studio 17 2022" -A x64 -DORT_ROOT="%ORT_ROOT%" -DXFVISION_ROOT="%XFVISION_ROOT%"
cmake --build outputs\segformer\build-win --config Release --parallel
ctest --test-dir outputs\segformer\build-win -C Release --output-on-failure
```

如有独立 OpenCV SDK，去掉 XFVISION_ROOT 参数，改用 -DOpenCV_DIR 指向包含 OpenCVConfig.cmake 的目录，并把对应的 DLL 目录加入 PATH。切换 SDK 请使用新构建目录。Mac 可用同一份 CMakeLists.txt 自动查找 OpenCV 和 ONNX Runtime。

## 2. 在测试图上运行

将 8 位灰度或 BGR 图片放进 datasets/test。批量程序读取目录顶层，支持 PNG、BMP、JPG、JPEG、TIF、TIFF。文件主名需唯一。每次使用新的输出目录，模型和 pipeline.json 成对更换。b2-05 的输入是 1536，配套管线不需要修改项目默认 YAML。

```cmd
set "MODEL=models\segformer\b2-05\onnx"
set "RESULT=outputs\segformer\b2-05"
set "SEGFORMER_TEST_EXE=outputs\segformer\build-win\Release\segformer_test.exe"
"%SEGFORMER_TEST_EXE%" "%MODEL%\product.onnx" "%MODEL%\pipeline.json" "datasets\test" "%RESULT%\cpp-win"
```

- masks 目录保存输入尺寸的二值 PNG。定位失败时调试程序为有效输入写入全黑图，库返回空 Mat。
- vis 目录保存彩色缩略图。绿色为网络定位，橙色为传统兜底，失败时显示状态。
- report.json 中 raw_roi 为内缩前坐标，roi 为内缩后坐标，格式为 [left, top, right, bottom]，不包含右端和下端。status 是最终状态，network_reason 和 fallback_reason 分别对应两次判断。与 Python 一致，兜底成功时 reason_code 记录网络失败原因。
- success_rate 统计得到有效矩形的比例，fallback_rate 包含兜底失败。计时不含模型加载、图像文件读写、预览绘制和等待实例锁的时间。
- 返回码 0 表示批处理完成，仍应逐图检查 success。参数、配置或文件错误返回 1，出现无效输入类型或推理异常返回 2。

## 3. 复现导出和三端比较

使用已有 ONNX 时只需设置下面三个路径变量，可跳过导出和复制。以下命令依赖原 Python 项目、训练权重和已同步的虚拟环境。仅当目标 ONNX 不存在时执行导出，使用同一 best 目录的 pipeline.json。

```cmd
set "W=models\segformer\b2-05\best"
set "MODEL=models\segformer\b2-05\onnx"
set "RESULT=outputs\segformer\b2-05"
".venv\Scripts\python.exe" scripts\segformer\run.py export --weights "%W%" --config "%W%\pipeline.json" --out "%MODEL%\product.onnx"
copy /-Y "%W%\pipeline.json" "%MODEL%\pipeline.json"
```

对完全相同的测试图片执行以下命令，输出目录须未使用。比较脚本对照图片名、成功状态、半开坐标、兜底路径和每个 Mask 像素。任意差异返回非零退出码。

```cmd
".venv\Scripts\python.exe" scripts\segformer\run.py infer --weights "%W%" --config "%MODEL%\pipeline.json" --images datasets\test --out "%RESULT%\torch-win"
".venv\Scripts\python.exe" scripts\segformer\run.py infer --weights "%MODEL%\product.onnx" --config "%MODEL%\pipeline.json" --images datasets\test --out "%RESULT%\python-win"
".venv\Scripts\python.exe" scripts\segformer\compare.py "%RESULT%\torch-win" "%RESULT%\python-win" "%RESULT%\cpp-win"
```

没有标注只能确认各端一致。检查漏背景和每边内缩量时，请给 infer 追加 --labels 并传入对应 YOLO 多边形目录，检查 fp、inward_px、passed。网络置信度不能代替这项验收。

## 4. Qt 集成约定

对外头文件为 cpp/include/segformer/product_segmenter.h。构造时传模型和管线路径，加载失败抛出异常，由上层记录并停止自动建模。一个实例可由多个相机的异步建模线程共享，内部串行使用推理缓冲。通过 segment 返回的结果持有独立 Mask，不借用后续帧内存。

```cpp
#include "segformer/product_segmenter.h"

bool prepareCandidate(roi::ProductSegmenter& engine, const cv::Mat& image,
                      cv::Mat& candidateMask, std::vector<cv::Point>& contour) {
    auto result = engine.segment(image);
    if (!result.success || !result.applyTo(candidateMask)) {
        contour.clear();
        return false;
    }
    contour = std::move(result.contour);
    return true;
}
```

- image 是当前建模整帧，CV_8UC3 BGR 或 CV_8UC1。不得先裁剪、翻转或重复缩小。以传入模板的像素为单位内缩，b2-05 为每边 30 像素。
- candidateMask 是 buildTemplateMask 生成的候选掩码，必须与模板同尺寸、CV_8UC1、仅含 0 和 255。applyTo 原地取交集，保留手动范围及不检测区域，拒绝空交集。请勿直接修改当前生效的模板。
- contour 是内缩后矩形的四个有效像素角点，供原界面绘图。Mask 是拟合矩形，未输出网络的自由轮廓。
- 在 DefectUnit 释放旧句柄前完成候选检查。失败时终止本次建模，勿向 PrintDetector 传入空掩码，其旧逻辑会回退到全白。结合旧句柄生命周期处理 SDK 建模失败。
- 现有 HSV 方案保留在旧工程。此库采用 Python 同款 Otsu 兜底，置信度仅在网络成功时有值。运行时异常直接上报，不走传统兜底。只需要掩码和轮廓时可调用 segmentMask，务必检查布尔返回值。

## 5. 重新生成 C++ 测试包

在项目根目录用 Windows CMD 执行以下命令。压缩包只包含源码、配套文档、测试文件、脚本以及本次导出的 ONNX 和配置。解压后仍需准备 C++ 依赖和测试图片。无需长期保留压缩包，需要时从当前文件重新打包。如需保留已有同名包，请先改名。

```cmd
if not exist "outputs\packages" mkdir "outputs\packages"
tar -a -cf "outputs\packages\segformer-cpp-b2-05.zip" cpp docs/segformer/cpp.md tests/segformer/segmenter_test.cpp tests/segformer/pipeline.json tests/segformer/test_cpp.py scripts/segformer/compare.py scripts/segformer/运行测试.command models/segformer/b2-05/onnx/product.onnx models/segformer/b2-05/onnx/pipeline.json
```
