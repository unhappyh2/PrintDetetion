#!/bin/zsh
set -eu
cd "${0:A:h:h:h}"

build=outputs/segformer/build-mac
model=models/segformer/b2-05/onnx
images=datasets/test
out="outputs/segformer/b2-05/runs/$(date +%Y%m%d-%H%M%S)-$$"

if [[ ! -f "$model/product.onnx" || ! -f "$model/pipeline.json" ]]; then
    print -u2 "缺少模型，请检查 $model 下的 product.onnx 和 pipeline.json。"
    exit 1
fi
if [[ ! -d "$images" ]]; then
    print -u2 "找不到图片目录 $PWD/$images"
    exit 1
fi
if [[ ! -x "$build/segformer_test" ]]; then
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    cmake -S cpp -B "$build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$build" --target segformer_test --parallel 4
fi

print "SegFormer B2  ·  1536  ·  Mac CPU"
print "输入目录  $PWD/$images"
print "输出目录  $PWD/$out"
print "正在定位产品，每张大图约需一分钟，请保持窗口打开。"
"$build/segformer_test" "$model/product.onnx" "$model/pipeline.json" "$images" "$out"

print "运行结束。绿色框表示网络定位，橙色框表示传统算法兜底。"
print "预览在 vis，原尺寸掩码在 masks，详细结果在 report.json。"
if [[ "${1:-}" != --no-open ]]; then
    previews=("$out"/vis/*.jpg(N))
    if (( ${#previews} == 1 )); then
        open "${previews[1]}"
    else
        open "$out/vis"
    fi
fi
