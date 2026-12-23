# 批次化数据集 + 增量 cache 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** prepare 支持多批次数据目录 (`one/two/three/…`), cache 单一合并、按 mtime+bytes 增量更新、像素查重跳过并警告。

**Architecture:** `data.py` 内重写 `prepare_dataset`: 扫描全部批次 → 预校验 (标注文本) → 读旧 index → 只解码变更源 → 原地写 cache → 清孤儿 → 重写 index/summary。单组模式 `prepare()` 与 train 端 `Pairs` 不动。

**Tech Stack:** Python 3.12, OpenCV, pytest。运行命令一律 `uv run --locked pytest …`。

**Spec:** `docs/superpowers/specs/2026-12-23-batch-dataset-cache-design.md`

---

### Task 1: `reference()` 支持无 shape 校验模式 (标注预校验复用)

**Files:**
- Modify: `src/segformer/data.py:42-64` (`reference`)
- Test: `tests/segformer/test_prepare.py`

`shape=None` 时只做文本格式+归一化面积校验, 不生成 mask。扫描阶段用它预校验, 处理阶段用法不变。零面积判定: 校验模式用归一化坐标算 contourArea (尺度不变), 处理模式用取整后像素坐标, 与现状一致。

- [ ] **Step 1: 写失败测试**

`tests/segformer/test_prepare.py` 末尾追加:

```python
def test_reference_validates_without_shape(tmp_path):
    p = tmp_path/"a.txt"
    p.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    assert data.reference(p, None) is None
    p.write_text("0 0.4 0.4 0.2 0.2")
    with pytest.raises(ValueError, match="检测框"):
        data.reference(p, None)
    p.write_text("0 0.5 0.5 0.6 0.5 0.6 0.6")
    with pytest.raises(ValueError, match="面积为零"):
        data.reference(p, None)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run --locked pytest tests/segformer/test_prepare.py::test_reference_validates_without_shape -v`
Expected: FAIL — 空结果断言失败 (当前签名必须给 shape, 正常标注也返回 mask 而非 None)

- [ ] **Step 3: 实现 (唯一版本)**

`src/segformer/data.py` 的 `reference` 整体替换为:

```python
def reference(path, shape):
    """A deliberately empty file means empty belt. Missing files are errors.

    shape=None 只校验标注文本 (扫描期预校验), 不生成 mask。
    """
    mask = np.zeros(shape, np.uint8) if shape is not None else None
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) == 5:
            raise ValueError(f"{path}:{i} 是检测框，需要分割多边形")
        if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
            raise ValueError(f"{path}:{i} 需要类别 0 和至少三个坐标对")
        try:
            xy = np.asarray(fields[1:], np.float64).reshape(-1, 2)
        except ValueError as exc:
            raise ValueError(f"{path}:{i} 坐标格式错误") from exc
        if not np.all((xy >= 0) & (xy <= 1)):
            raise ValueError(f"{path}:{i} 坐标必须在 [0,1]")
        if shape is None:
            area_pts = xy.astype(np.float32)
        else:
            h, w = shape
            area_pts = np.minimum(np.rint(xy * [w, h]), [w-1, h-1]).astype(np.int32)
        if cv.contourArea(area_pts) == 0:
            raise ValueError(f"{path}:{i} 多边形面积为零")
        if shape is not None:
            cv.fillPoly(mask, [area_pts], 1)
    return mask
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run --locked pytest tests/segformer/test_prepare.py tests/segformer/test_segmentation.py::test_bad_polygon -v`
Expected: 全 PASS (含原有 `test_bad_polygon` 参数化用例)

- [ ] **Step 5: Commit**

```bash
git add src/segformer/data.py tests/segformer/test_prepare.py
git commit -m "refactor: reference() validates label text without decoding image"
```

---

### Task 2: 抽出 `_process_one`, `_convert` 复用 (行为不变)

**Files:**
- Modify: `src/segformer/data.py:104-138` (`_convert`, `prepare`)
- Test: `tests/segformer/test_prepare.py` + `test_segmentation.py::test_convert_polygons` (回归)

- [ ] **Step 1: 重构 (既有测试即回归测试)**

`src/segformer/data.py` 中, 在 `letterbox` 之后新增:

```python
def _process_one(img_path, label_path, out, cfg, cache_name, extra, img=None, digest=None):
    """Decode, validate, letterbox and cache one pair. Returns its index row."""
    if img is None:
        img = read(img_path)
    if digest is None:
        digest = hashlib.sha256(img).hexdigest()
    mask = reference(label_path, img.shape)
    canvas, area, target = letterbox(img, cfg, mask)
    shape = img.shape
    del img
    name = cache_name + ".png"
    write(out / "images" / name, canvas)
    write(out / "masks" / name, target)
    write(out / "previews" / (cache_name + ".jpg"), _preview(canvas, target, area))
    ratio = cv.countNonZero(target[area]) / target[area].size
    if not ratio and cv.countNonZero(mask):
        raise ValueError(f"{img_path}: 缩放后标注消失")
    return {"name": name, "source": img_path.name, "shape": list(shape),
            "foreground": ratio, "sha256": digest, **extra}
```

`_convert` 改为 (删除 `train_pixels` 参数与去重逻辑, 查重职责移入 Task 5 的 `prepare_dataset`):

```python
def _convert(paths, labels, out, cfg, *, split=None):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, path in enumerate(paths, 1):
        if split and (i == 1 or i % 10 == 0 or i == len(paths)):
            print(f"{split} [{i}/{len(paths)}] {path.name}", flush=True)
        rows.append(_process_one(path, labels / (path.stem + ".txt"), out, cfg,
                                 path.stem, {}))
    if not any(r["foreground"] for r in rows):
        raise ValueError("没有正样本")
    meta = {"size": cfg["size"], "fill": cfg["fill"], "rows": rows}
    (out / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"images": len(rows), "empty": sum(r["foreground"] == 0 for r in rows)}
```

`prepare_dataset` 内的 interim 改动 (Task 5 整体替换, 此处只求可跑): 删除 `train_pixels = {}` 行, `_convert` 调用去掉 `train_pixels=train_pixels` 参数。

- [ ] **Step 2: 回归验证**

Run: `uv run --locked pytest tests/segformer/test_prepare.py tests/segformer/test_segmentation.py -v --tb=line`
Expected: 除 `像素相同` 参数化用例 (查重已移除, Task 5 处理) 外全 PASS。其它失败必须先修。

- [ ] **Step 3: Commit**

```bash
git add src/segformer/data.py
git commit -m "refactor: extract _process_one; dedup moves out of _convert"
```

---

### Task 3: 批次扫描 `_scan` + 校验聚合

**Files:**
- Modify: `src/segformer/data.py` (新增函数, 置于 `prepare` 与 `prepare_dataset` 之间)
- Test: `tests/segformer/test_prepare.py`

- [ ] **Step 1: 写失败测试**

`tests/segformer/test_prepare.py` 追加 (helper + 用例; `_batch` 供后续任务复用):

```python
def _batch(root, name, train, val):
    """train/val: (文件名, 灰度值) 列表; None 跳过该 split。"""
    for split, items in (("train", train), ("val", val)):
        if items is None:
            continue
        for fn, level in items:
            data.write(root/name/"images"/split/(fn+".png"),
                       np.full((50, 100), level, np.uint8))
            (root/name/"labels"/split/(fn+".txt")).write_text(
                "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")


def test_scan_batches_collects_and_validates(tmp_path):
    root = tmp_path/"数据"
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    _batch(root, "two", [("丙", 50)], None)
    src = data._scan(root, tmp_path/"cache")
    assert {(s["batch"], s["split"], s["img"].stem) for s in src} == {
        ("one", "train", "甲"), ("one", "val", "乙"), ("two", "train", "丙")}
    assert all(s["img_sig"][1] > 0 and s["label_sig"][1] > 0 for s in src)
    (root/"two/labels/train/丙.txt").unlink()
    with pytest.raises(ValueError, match="缺少标注"):
        data._scan(root, tmp_path/"cache")
    (root/"two/labels/train/丙.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    (root/"one/labels/val/多余.txt").touch()
    with pytest.raises(ValueError, match="缺少对应图片"):
        data._scan(root, tmp_path/"cache")
    (root/"one/labels/val/多余.txt").unlink()
    data.write(root/"two/images/val/甲.png", np.full((50, 100), 40, np.uint8))
    (root/"two/labels/val/甲.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    with pytest.raises(ValueError, match="同名"):
        data._scan(root, tmp_path/"cache")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run --locked pytest tests/segformer/test_prepare.py::test_scan_batches_collects_and_validates -v`
Expected: FAIL — `AttributeError: module 'segformer.data' has no attribute '_scan'`

- [ ] **Step 3: 实现**

```python
def _scan(root, out):
    """Collect every batch source with stat signatures. Aggregated errors only."""
    issues, sources, seen = [], [], {}
    batches = sorted(p for p in Path(root).iterdir() if p.is_dir()
                     and not p.name.startswith(".")
                     and p.resolve() != Path(out).resolve())
    for batch in batches:
        for split in ("train", "val"):
            img_dir, lab_dir = batch / "images" / split, batch / "labels" / split
            if not img_dir.is_dir():
                continue
            paths = images(img_dir)
            stems = {p.stem.casefold() for p in paths}
            if lab_dir.is_dir():
                for label in lab_dir.glob("*.txt"):
                    if label.stem.casefold() not in stems and label.name.lower() != "classes.txt":
                        issues.append(f"缺少对应图片 {label}")
            for path in paths:
                label = lab_dir / (path.stem + ".txt")
                if not label.is_file():
                    issues.append(f"缺少标注 {label}")
                    continue
                key = (split, path.stem.casefold())
                if key in seen:
                    issues.append(f"训练与验证集同名: {path.stem} 在 {seen[key]} 和 {batch.name}")
                seen[key] = batch.name
                try:
                    reference(label, None)
                except ValueError as exc:
                    issues.append(str(exc))
                    continue
                st, lst = path.stat(), label.stat()
                sources.append({"batch": batch.name, "split": split, "img": path,
                                "label": label, "img_sig": (st.st_mtime_ns, st.st_size),
                                "label_sig": (lst.st_mtime_ns, lst.st_size)})
    if issues:
        raise ValueError("\n".join(issues))
    return sources
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run --locked pytest tests/segformer/test_prepare.py::test_scan_batches_collects_and_validates -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/segformer/data.py tests/segformer/test_prepare.py
git commit -m "feat: scan batched dataset roots with aggregated validation"
```

---

### Task 4: index v2 读写 `_cache_index`

**Files:**
- Modify: `src/segformer/data.py` (置于 `_scan` 之后)
- Test: `tests/segformer/test_prepare.py`

- [ ] **Step 1: 写失败测试**

```python
def _write_index(out, split, rows, size=128, fill=114):
    d = out/split
    d.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r.setdefault("batch", "one")
    (d/"index.json").write_text(json.dumps(dict(size=size, fill=fill, rows=rows), indent=2))


def test_cache_index_schema_guard(tmp_path):
    out = tmp_path/"cache"
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    _write_index(out, "train", [{"name": "a.png", "source": "a.png"}], batched=False)
    with pytest.raises(ValueError, match="旧版"):
        data._cache_index(out, cfg)
    _write_index(out, "train", [{"name": "a.png"}], size=64)
    with pytest.raises(ValueError, match="不一致"):
        data._cache_index(out, cfg)
    _write_index(out, "train", [{"name": "a.png"}])
    assert data._cache_index(out, cfg)["rows"][0]["name"] == "a.png"
    assert data._cache_index(tmp_path/"空", cfg) is None
```

`_write_index` 相应支持无批次行 (旧 schema 模拟):

```python
def _write_index(out, split, rows, size=128, fill=114, batched=True):
    d = out/split
    d.mkdir(parents=True, exist_ok=True)
    if batched:
        for r in rows:
            r.setdefault("batch", "one")
    (d/"index.json").write_text(json.dumps(dict(size=size, fill=fill, rows=rows), indent=2))
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run --locked pytest tests/segformer/test_prepare.py::test_cache_index_schema_guard -v`
Expected: FAIL — 无 `_cache_index`

- [ ] **Step 3: 实现**

```python
def _cache_index(out, cfg):
    """Load existing v2 index.json, or None when absent. Guarded mismatches."""
    path = Path(out) / "train" / "index.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if any("batch" not in r for r in meta.get("rows", [])):
        raise ValueError(f"{out}: 旧版 cache 缺少批次信息，请换新 --out 或删除后重建")
    if any(meta[k] != cfg[k] for k in ("size", "fill")):
        raise ValueError(f"{out}: size/fill 与当前配置不一致，请换新 --out")
    return meta
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run --locked pytest tests/segformer/test_prepare.py::test_cache_index_schema_guard -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/segformer/data.py tests/segformer/test_prepare.py
git commit -m "feat: v2 cache index loader with schema and param guards"
```

---

### Task 5: `prepare_dataset` 增量重写 + fixture 迁移 + 行为测试

**Files:**
- Modify: `src/segformer/data.py` (`prepare_dataset` 整体替换, 删 TemporaryDirectory staging)
- Modify: `tests/segformer/test_prepare.py` (fixture 改批次结构; 改 2 旧用例; 新增 5 用例)
- Modify: `src/segformer/cli.py:17` (help 文本)

- [ ] **Step 1: fixture 改批次结构**

现有 `dataset` fixture 建扁平 `root/images/{train,val}` — `_scan` 不认。替换为:

```python
@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "原始数据"
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    (root/"cfg.yaml").write_text(yaml.safe_dump(cfg))
    return root, cfg
```

`test_root_without_test_split` 中 cache 断言路径加批次前缀: `out/split/"masks"/("one_"+name+".png")`, preview 同理; 末尾 FileExistsError 块替换为:

```python
    before = (out/"train/index.json").read_text()
    main(args)
    assert (out/"train/index.json").read_text() == before  # 无变化 → 全跳过
```

(`test_root_without_test_split` 里 empty.png 写到 `root/one/images/train/`, 标注 `root/one/labels/train/`。)

`test_invalid_split_never_publishes_cache`: 参数化去掉 `"像素相同"`; 用例内路径 `root/images/val/乙.png` → `root/one/images/val/乙.png`, label 同理。

`test_single_split_cli`: `--images` 参数改 `str(root/"one/images/train")`, labels 同理。

- [ ] **Step 2: 新增行为测试 (独立 root, 不用 fixture)**

```python
def _cfg128():
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    return cfg


def test_incremental_skip_reprocess_and_heal(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    out = root/"cache"
    data.prepare_dataset(root, out, cfg)
    row = json.loads((out/"train/index.json").read_text())["rows"][0]
    assert row["batch"] == "one" and row["name"] == "one_甲.png" and row["sha256"]
    png = out/"train/images/one_甲.png"
    assert (out/"train/masks/one_甲.png").is_file()
    stamp0 = png.stat().st_mtime_ns
    mask0 = data.read(out/"train/masks/one_甲.png")

    data.prepare_dataset(root, out, cfg)          # 无变化
    assert png.stat().st_mtime_ns == stamp0

    (root/"one/labels/train/甲.txt").write_text("0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8")
    data.prepare_dataset(root, out, cfg)          # 标注变更 → 重处理
    assert png.stat().st_mtime_ns != stamp0
    mask = data.read(out/"train/masks/one_甲.png")
    assert mask[64, 64] == 1                       # 中心仍在前景
    assert mask[51, 19] == 0 and mask0[51, 19] == 1  # 旧多边形角点被收缩掉

    (out/"train/masks/one_甲.png").unlink()        # heal: cache 文件缺失 → 补
    data.prepare_dataset(root, out, cfg)
    assert (out/"train/masks/one_甲.png").is_file()


def test_duplicate_pixels_skipped_with_warning(tmp_path, capsys):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], None)
    _batch(root, "two", [("丙", 50)], None)
    data.write(root/"two/images/train/丁.png", np.full((50, 100), 40, np.uint8))
    (root/"two/labels/train/丁.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    out = root/"cache"
    r = data.prepare_dataset(root, out, cfg)
    names = {row["name"] for row in json.loads((out/"train/index.json").read_text())["rows"]}
    assert names == {"one_甲.png", "two_丙.png"}     # 丁 与 甲 像素相同 → 跳过
    assert "跳过重复" in capsys.readouterr().out
    assert r["train"]["images"] == 2


def test_same_stem_across_batches_coexists(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], None)
    _batch(root, "two", [("甲", 200)], None)        # 同名不同像素
    out = root/"cache"
    r = data.prepare_dataset(root, out, cfg)
    names = {row["name"] for row in json.loads((out/"train/index.json").read_text())["rows"]}
    assert names == {"one_甲.png", "two_甲.png"}
    assert r["train"]["images"] == 2


def test_batch_removal_cleans_cache(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    _batch(root, "two", [("丙", 50)], None)
    out = root/"cache"
    data.prepare_dataset(root, out, cfg)
    assert (out/"train/images/two_丙.png").is_file()
    shutil.rmtree(root/"two")
    data.prepare_dataset(root, out, cfg)
    assert not (out/"train/images/two_丙.png").exists()
    rows = json.loads((out/"train/index.json").read_text())["rows"]
    assert {r["batch"] for r in rows} == {"one"}


def test_invalid_scan_never_creates_cache(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    (root/"one/labels/train/甲.txt").write_text("0 0.5 0.5 1 1")  # 检测框
    with pytest.raises(ValueError, match="检测框"):
        data.prepare_dataset(root, root/"cache", cfg)
    assert not (root/"cache").exists()
```

文件顶部 import 区确认有 `shutil`。

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run --locked pytest tests/segformer/test_prepare.py -v --tb=line`
Expected: 新增 5 用例 + 改过的旧用例 FAIL (旧 `prepare_dataset` 行为)

- [ ] **Step 4: 实现 `prepare_dataset` (唯一版本, 整体替换)**

```python
def _cache_files(out, row):
    return [out / row["split"] / sub / row["name"]
            for sub in ("images", "masks", "previews")]


def prepare_dataset(root, out, cfg):
    """Scan all batches, incrementally refresh the merged cache."""
    out = Path(out)
    sources = _scan(root, out)          # 校验失败在此抛出, 不产生任何写入
    meta = _cache_index(out, cfg)
    rows = meta["rows"] if meta else []
    by_key = {(r["batch"], r["split"], r["source"]): r for r in rows}
    hashes = {r["sha256"]: r for r in rows if r.get("sha256")}
    live, parts, processed, skipped_dup = {}, {s: [] for s in ("train", "val")}, 0, 0
    for src in sources:
        key = (src["batch"], src["split"], src["img"].name)
        row = by_key.get(key)
        if (row and row.get("sha256") and row["img_sig"] == list(src["img_sig"])
                and row["label_sig"] == list(src["label_sig"])
                and all(f.is_file() for f in _cache_files(out, row))):
            live[key] = row
            parts[src["split"]].append(row)
            continue
        img = read(src["img"])
        digest = hashlib.sha256(img).hexdigest()
        if digest in hashes:
            del img
            prev = hashes[digest]
            print(f"跳过重复: {src['img']} 与 {prev['batch']}/{prev['source']} 像素相同",
                  flush=True)
            skipped_dup += 1
            continue
        row = _process_one(src["img"], src["label"], out / src["split"], cfg,
                           f"{src['batch']}_{src['img'].stem}",
                           {"batch": src["batch"], "split": src["split"],
                            "img_sig": list(src["img_sig"]),
                            "label_sig": list(src["label_sig"])},
                           img=img, digest=digest)
        del img
        hashes[digest] = row
        live[key] = row
        parts[src["split"]].append(row)
        processed += 1
    for key, row in by_key.items():           # 孤儿清理
        if key not in live:
            for f in _cache_files(out, row):
                f.unlink(missing_ok=True)
    summary = {}
    for split in ("train", "val"):            # 先全部检查, 再写盘
        part = parts[split]
        if not any(r["foreground"] for r in part):
            raise ValueError(f"{split} 没有正样本")
        summary[split] = {"images": len(part),
                          "empty": sum(r["foreground"] == 0 for r in part)}
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        meta_split = {"size": cfg["size"], "fill": cfg["fill"], "rows": parts[split]}
        (out / split / "index.json").write_text(
            json.dumps(meta_split, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if processed or skipped_dup:
        print(f"处理 {processed}，跳过重复 {skipped_dup}", flush=True)
    return {"out": str(out), **summary}
```

实现要点:
- `_scan` 抛错发生在任何写入前 → 首建失败时 cache 目录不存在 (与 `test_invalid_scan_never_creates_cache` 对应)。
- 每张新图只解码一次: `img` 传入 `_process_one` 复用, digest 传入避免重复哈希。
- 空 split (如无 val 图) → `part` 空 → `any()` 为 False → 报 "没有正样本"; 若确需允许空 val, 后续再议, 本版从严。
- 删除旧版全部: `TemporaryDirectory` staging、`FileExistsError`、"训练与验证集像素相同" 检查。顶部 `TemporaryDirectory` import 一并删除。
- 单组模式 `prepare()`/`_convert` 不动。

`src/segformer/cli.py:17` help 文本替换:

```python
            source.add_argument("--root", type=Path,
                                help="批次根目录: 每个子目录 (批次) 含 images/{train,val} 与 labels/{train,val}；cache 默认放根目录 cache/，已存在则增量更新")
```

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run --locked pytest tests/segformer/test_prepare.py tests/segformer/test_segmentation.py tests/segformer/test_boundary.py -v --tb=short`
Expected: 全 PASS

- [ ] **Step 6: Commit**

```bash
git add src/segformer/data.py src/segformer/cli.py tests/segformer/test_prepare.py
git commit -m "feat: incremental batched prepare with pixel dedup skip"
```

---

### Task 6: 文档同步

**Files:**
- Modify: `docs/segformer/README.md` (§2 数据准备段)

- [ ] **Step 1: 更新目录树与增量说明**

§2 目录树改为:

```text
datasets/segformer/
├── one/                     批次一
│   ├── images/
│   │   ├── train/   001.png, ...
│   │   └── val/     201.png, ...
│   └── labels/
│       ├── train/   001.txt, ...
│       └── val/     201.txt, ...
├── two/                     批次二, 结构同上
└── cache/                   prepare 输出
```

目录树下方补一段:

```markdown
数据按批次追加: 根目录下每个子目录 (one、two、three…) 是一个批次, 内部同样是
images/{train,val} 与 labels/{train,val}。prepare 扫描全部批次合并进同一 cache。
重复运行即增量更新: 图和标注的修改时间与大小都没变的样本直接跳过, 新样本或改
过的样本重新处理; 与已有样本像素完全相同的新图会跳过并提示。删除批次或图片后
重跑, 对应 cache 条目自动清理。size 或 fill 改动后旧 cache 不能复用, 请换新
--out。
```

原有 "沿用现有的训练集和验证集" 一句与批次说明冲突处一并顺平。

- [ ] **Step 2: Commit**

```bash
git add docs/segformer/README.md
git commit -m "docs: batched dataset layout and incremental prepare"
```

---

### Task 7: 全量回归 + 现场冒烟

- [ ] **Step 1: 全测试**

Run: `uv run --locked pytest -q tests/segformer`
Expected: 全 PASS, 数量 ≥ 42 (37 现有 − 1 移除参数化用例分解 + 新增)

- [ ] **Step 2: 现场数据冒烟**

`datasets/segformer/one/` 目前只有旧 index.json 无 images/labels。现场数据就位后:

Run: `uv run --locked python -c "from segformer.config import load_yaml,check; from segformer.data import _scan; from pathlib import Path; cfg=load_yaml('configs/segformer/segmentation.yaml'); check(cfg); print(len(_scan(Path('datasets/segformer'), Path('datasets/segformer/cache'))))"`
Expected: 打印源数量, 无异常。现场数据未就绪则跳过并注明。

- [ ] **Step 3: Commit (如有冒烟修复)**

```bash
git add -A && git commit -m "fix: smoke-test adjustments for batched prepare"
```
