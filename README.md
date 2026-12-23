# PrintDetetion · 8K / 16K 线扫印刷品定位

SegFormer 语义分割项目：从 8K/16K 8-bit 线扫图像中分割印刷品前景，输出原图尺寸的 0/255 Mask，并由 C++ 库拟合内缩矩形供下游缺陷检测使用。原 YOLO 检测方案已废弃删除。

- 单品拍摄于不锈钢滚筒传送带，打光后背景偏白亮、产品灰度偏低
- 推理端默认按配置内缩（V1 每边 30 像素 / V2 靠边界损失贴边），下游要求 ROI 不含背景
- Python 端完成数据准备（批次化增量缓存）、训练、导出与验收；C++ 端基于 OpenCV + ONNX Runtime 部署同一 ONNX 模型，训练端与部署端逐像素对齐
- 数据按批次目录追加（one、two、…），prepare 增量更新缓存并做像素查重

| 内容 | 位置 |
|---|---|
| 运行指南（环境/训练/验收） | [docs/segformer/README.md](docs/segformer/README.md) |
| C++ 库与 Windows/Mac 构建 | [docs/segformer/cpp.md](docs/segformer/cpp.md) |
| 工程约定 | [agent.md](agent.md) |
| Python 源码 / C++ 源码 | [src/segformer](src/segformer/) · [cpp](cpp/) |
| 配置 | [configs/segformer](configs/segformer/) |
| 测试 | [tests/segformer](tests/segformer/) |

权重、数据与输出不随 Git 分发；历史资料在 [docs/segformer/history](docs/segformer/history/)。
