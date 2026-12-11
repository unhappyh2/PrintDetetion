# 阶段二填充: OpenCV + TensorRT/CUDA 核心库 + TestBench。
cmake_minimum_required(VERSION 3.20)
project(roi_detector LANGUAGES CXX)

# 阶段一仅冻结接口头文件, 无可构建目标。
