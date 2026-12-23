# 批次化数据集 + 增量 cache 设计

日期: 2026-12-23
状态: 已确认 (用户批准)

## 背景与目标

数据集持续追加, 现按批次目录组织 (`one/`, `two/`, `three/` …)。现有
`prepare_dataset` 只认单一 `images/{train,val}` + `labels/{train,val}`,
全量重建且 cache 已存在即报错。目标:

1. prepare 扫描全部批次目录
2. cache 单一合并, 增量更新 — 只处理新增或变更过的图
3. 像素级查重: 重复图跳过并警告, 不报错

## 目录约定

```
datasets/segformer/          ← --root
├── one/
│   ├── images/{train,val}/  ← 图片 + 同名 .txt 标注分目录
│   └── labels/{train,val}/
├── two/ … three/ …          ← 随时新增
└── cache/                   ← 默认输出
```

- root 下每个子目录 (除 `cache/`) 是一个批次, 批次名 = 目录名
- 批次不要求 train/val 都非空
- 校验规则不变: 图缺标注报错、标注无对应图报错、多边形格式校验照旧;
  逐批扫描后汇总一次性报出

## cache 结构 (schema v2)

```
cache/{train,val}/{images,masks,previews}/ + index.json
```

index.json 每行:

```json
{"name": "one_Template_xxx.png", "source": "Template_xxx.png",
 "batch": "one", "mtime_ns": 1700000000000000000, "bytes": 123,
 "label_mtime_ns": 1700000000000000000, "label_bytes": 45,
 "sha256": "…", "shape": [8000, 14352], "foreground": 0.52}
```

- cache 文件名 = `{batch}_{stem}.png` (preview 同前缀 `.jpg`), 防跨批次同名
- 顶层 `size`/`fill` 与现有 config 不一致 → 报错, 提示换新 cache 目录
- 旧 schema (无 batch 字段) cache 不兼容 → 视同不存在, 报错提示重建

## 增量流程

每次 `prepare --root … --out cache`:

1. 扫全部批次 → 源清单 `(batch, split, img_path, label_path, img_mtime_ns,
   img_bytes, label_mtime_ns, label_bytes)`
2. 读现有 index.json (无 → 全新构建; 旧 schema → 报错, 提示换新 --out 或手动删除重建)
3. 逐源判定:
   - index 有记录且 img mtime_ns+bytes、label mtime_ns+bytes 全部一致 → **跳过**
   - 否则解码图片 → sha256 与已库 hash 集合比对:
     - 已存在 (跨批次/跨 split 均算) → **跳过该图, 打印警告** (两个来源路径), 不报错
     - 新 hash → letterbox、写 images/masks/previews、追加行
4. 源已消失的旧条目 (批次删了/文件删了) → 行删除, 对应 cache 文件删除
5. 重写 index.json; 全局 no-positive 检查照旧 (train、val 各自至少一个正样本)

成本: 仅解码 mtime 或大小变化过的图。跳过判定与查重 hash 都复用同一行记录。
sha256 对象 = 解码后灰度像素 (延续现有 `_convert` 逻辑), 同像素不同文件编码也算重复。

## train 端

`Pairs` 零改动 — 仍读 `cache/train/index.json` 的 rows, 新字段无害。

## CLI

`prepare --root` 语义升级为批次根目录; `--images/--labels` 单组模式保留
(测试与临时用途); `--out` 缺省仍为 `root/cache`。cache 目录存在不再是错误,
而是增量更新入口。

## 错误处理汇总

| 情形 | 行为 |
|---|---|
| 图缺标注 / 标注缺图 | 报错 (汇总列出) |
| 像素重复 | 跳过新图 + 警告, 不报错 |
| 跨批次同名 stem | cache 名带批次前缀, 不冲突 |
| size/fill 不匹配 | 报错, 提示新 cache 目录 |
| 旧 schema cache | 报错, 提示重建 |
| 批次被删 | 条目与 cache 文件清理 |
| 全空 (无正样本) | 报错 (train/val 分别查) |

## 测试计划

tests/segformer/test_segmentation.py 新增:

1. 双批次扫描合并 (train/val 来自不同批次)
2. mtime+bytes 未变 → 跳过 (不重写 png)
3. 改 txt 内容 → 该图重处理
4. 跨批次像素重复 → 新图跳过 + 警告输出
5. 跨批次同名 stem → 两个 cache 条目共存
6. 删除批次/文件 → 条目与 cache 文件清理
7. 旧 schema cache → 报错
8. size/fill 不匹配 → 报错
