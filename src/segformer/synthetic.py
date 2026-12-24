"""Deterministic line-scan backgrounds. Units are relative to a 2048 px scan."""
import cv2 as cv
import numpy as np


def _stains(width, height, rng, strength):
    """Signed intensity from scuffs, scratches and irregular deposits."""
    loss = np.zeros((height, width), np.float32)
    scale = width / 2048
    # Fine scoring in the direction of travel.
    for _ in range(rng.integers(12, 46)):
        x = int(rng.integers(width))
        y = int(rng.integers(-height // 2, height))
        end = (x + round(scale * rng.normal(0, 1.6)),
               y + round(height * rng.uniform(.05, .95)))
        cv.line(loss, (x, y), end, float(rng.normal(0, 6)), max(1, round(scale)))
    # Debris left by repeated passes. Each cluster has a wet core, with a few satellites.
    for _ in range(rng.integers(12, 34)):
        x, y = rng.random(2) * (width, height)
        radius = scale * rng.uniform(1, 9)
        value = rng.uniform(8, 38)
        for _ in range(rng.integers(4, 23)):
            pos = round(x + rng.normal() * radius), round(y + rng.normal() * radius * .72)
            axes = max(1, round(radius * rng.random() * .55)), max(1, round(radius * rng.random() * .32))
            cv.ellipse(loss, pos, axes, rng.uniform(-25, 25), 0, 360, value * rng.uniform(.4, 1), -1)
    return cv.GaussianBlur(loss, (0, 0), max(.48, .72 * scale)) * strength


def _perforations(gray, width, height, rng):
    """Small recessed holes with a dark core and a directional specular lip."""
    pitch = width * rng.uniform(.0091, .0116)
    step = pitch * rng.uniform(.94, 1.31)
    rx = pitch * rng.uniform(.117, .155)
    ry = rx * rng.uniform(.76, 1.07)
    x = np.arange(width, dtype=np.float32)[None, :]
    y = np.arange(height, dtype=np.float32)[:, None]
    # A fraction of a degree of skew across the belt.
    dx = ((x + rng.uniform(0, pitch)) % pitch - pitch * .5) / rx
    dy = ((y + rng.uniform(0, step) + x * rng.uniform(-.003, .003)) % step - step * .5) / ry
    radius = np.sqrt(dx * dx + dy * dy)
    # Lighting varies slowly across the machine and slightly between rows.
    brightness = cv.resize(rng.uniform(8, 62, (4, 9)).astype(np.float32),
                           (width, height), interpolation=cv.INTER_CUBIC)
    rim = np.maximum(0, 1 - 2.9 * np.abs(radius - 1.01))
    rim *= np.maximum(0, .25 + .71 * dy + .24 * dx)
    gray *= np.clip((radius - .51) * 2.2, .14, 1)
    gray += rim * brightness
    return cv.GaussianBlur(gray, (0, 0), max(.45, width / 3500))


def belt(width, height, kind, seed):
    """Return a uint8 BGR conveyor surface of shape (height, width, 3)."""
    levels = {"black": (13, 2.6, .28), "gray": (151, 5.6, 1.15),
              "steel": (116, 6.8, 1.), "sand": (206, 3.9, .58)}
    if kind not in levels or width < 1 or height < 1:
        raise ValueError("Expected positive dimensions and black, gray, steel or sand")
    rng = np.random.default_rng(seed)
    base, grain, strength = levels[kind]
    x = np.arange(width, dtype=np.float32)[None, :] / width
    y = np.arange(height, dtype=np.float32)[:, None] / height

    def field(rows, cols):
        z = rng.standard_normal((rows, cols), dtype=np.float32)
        return cv.resize(z, (width, height), interpolation=cv.INTER_CUBIC)

    def stripe(center, spread):
        return np.exp(-.5 * ((x - center) / spread) ** 2)

    # Column gains, broad lighting nonuniformity and low-frequency substrate texture.
    gray = base + grain * (field(3, 9) + .42 * field(35, 65) + .26 * field(118, 287))
    gray += grain * rng.standard_normal((1, width), dtype=np.float32) * .34
    gray += grain * rng.standard_normal((height, 1), dtype=np.float32) * .14
    gray -= _stains(width, height, rng, strength)

    bands = []
    if kind == "black":
        gray = _perforations(gray, width, height, rng)
        tint = (-2, 1, -2)
        # Dark side rails, fine blue reflections and intermittent sensor stripes.
        left, right = rng.uniform(.025, .078), rng.uniform(.926, .993)
        gray += (x < left) * rng.uniform(-7, 5) + (x > right) * rng.uniform(-5, 4)
        bands.append((stripe(right + .035, .045), (0, 8, 0)))
        for _ in range(7):
            c = left * rng.uniform(.02, .97)
            bands.append((stripe(c, rng.uniform(.00034, .00125)),
                          (rng.uniform(7, 33), rng.uniform(-3, 6), rng.uniform(-6, 8))))
        for c in (left, right):
            gray -= stripe(c, .0013) * 9
            gray += stripe(c + .0017, .00052) * 8
    elif kind == "gray":
        tint = (-3, -1, 3)
        for _ in range(rng.integers(3, 9)):
            c = rng.random()
            span = rng.uniform(.001, .017)
            gray += stripe(c, span) * rng.uniform(-17, 21)
            gray += stripe(c - span, .00088) * rng.uniform(5, 16)
            bands.append((stripe(c, span * 1.5), (-9, 0, 4)))
        pos = rng.uniform(.06, .94)
        gray += np.exp(-((y - pos - x * .005) / .0026) ** 2) * rng.uniform(-14, 10)
    elif kind == "steel":
        tint = (7, 2, -4)
        # Brushed steel streaks and wide specular responses to the illuminator.
        gray += field(28, width) * 5
        for c in rng.uniform(-.12, 1.12, 8):
            gray += stripe(c, rng.uniform(.015, .105)) * rng.uniform(-47, 64)
        for c in rng.uniform(0, 1, 6):
            gray += stripe(c, rng.uniform(.0007, .005)) * rng.uniform(9, 36)
        seam = rng.uniform(.05, .95)
        gray -= stripe(seam, .0014) * 79
        gray += stripe(seam - .0025, .0007) * 43
    else:
        tint = (-12, 1, 5)
        gray += np.sin(2 * np.pi * (x + y * .065) * rng.uniform(371, 557)) * 1.8
        gray += field(9, 183) * 1.7
        gray -= stripe(rng.random(), rng.uniform(.04, .19)) * rng.uniform(8, 29)

    gray += rng.standard_normal((height, width), dtype=np.float32) * grain * .63
    result = np.empty((height, width, 3), np.uint8)
    for channel, offset in enumerate(tint):
        layer = gray + offset + rng.standard_normal((height, width), dtype=np.float32) * 1.4
        for intensity, color in bands:
            layer += intensity * color[channel]
        result[..., channel] = np.clip(np.rint(layer), 0, 255)
    return result


def load_product(path, label, width, trim):
    """Resize before rasterizing to bound working memory for full 16K scans."""
    from . import data

    image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"{path} 需要 8-bit 原图")
    h, w = image.shape[:2]
    if w > width:
        image = cv.resize(image, (width, max(1, round(h * width / w))), interpolation=cv.INTER_AREA)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv.cvtColor(image, cv.COLOR_BGRA2BGR)
    mask = data.reference(label, image.shape[:2]) * 255
    # The inset applies only to the source texture, never to the new output labels.
    pad = round(trim * image.shape[1] / 2048)
    if pad:
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (2 * pad + 1, 2 * pad + 1))
        mask = cv.erode(mask, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
    x, y, a, b = cv.boundingRect(mask)
    if min(a, b) < 12:
        raise ValueError(f"{path} 裁片过小，请检查标注或减小 --trim")
    sl = np.s_[y:y+b, x:x+a]
    crop, matte = image[sl].copy(), mask[sl].copy()
    # Avoid blending pixels from the old background into slanted paper edges.
    if not matte.all():
        outside = cv.dilate(matte, np.ones((5, 5), np.uint8)) - matte
        crop = cv.inpaint(crop, outside, 2, cv.INPAINT_TELEA)
    info = dict(original_hw=[h,w], resized_hw=list(mask.shape), crop_xywh=[x,y,a,b])
    return crop, matte, info


def placement(paper_ratio, width, layout, rng):
    # Preserve print proportions. A very wide scan limits the attainable coverage.
    if layout == "wide":
        aspect = rng.uniform(1.98, 2.48)
        scale = rng.uniform(.91, .995)
    elif layout == "full":
        aspect = np.clip(paper_ratio * rng.uniform(.97, 1.03), 1.18, 2.5)
        scale = rng.uniform(.946, .995)
    elif layout == "offset":
        aspect = rng.uniform(1.45, 2.19)
        scale = rng.uniform(.80, .987)
    else:
        aspect = rng.uniform(1.23, 1.86)
        scale = rng.uniform(.68, .96)
    height = round(width / aspect)
    max_w = min(width, height * paper_ratio)
    # Avoid very small targets that would be rejected by the normal area gate.
    floor = np.sqrt(.42 * width * height * paper_ratio) / max_w
    pw = round(max_w * min(.995, max(scale, floor)))
    ph = round(pw / paper_ratio)
    tx, ty = rng.uniform(.06, .94, 2)
    if layout in ("wide", "offset"):
        tx = rng.choice([.025, .975]) if layout == "offset" else rng.uniform(.1, .9)
        ty = rng.choice([.055, .945])
    if min(pw,ph) < 8:
        raise ValueError("产品长宽比异常")
    angle = rng.uniform(-.65, .65) if rng.random() < .55 else 0.
    # Bound the rotated rectangle before positioning it near a frame edge.
    angle_limit = min((width-pw-2)/ph, (height-ph-2)/pw)
    angle = float(np.clip(angle, -1, 1) * min(1., max(0., angle_limit * 75)))
    rot = cv.getRotationMatrix2D((0., 0.), angle, 1.)
    points = cv.transform(np.float32([[[0,0],[pw-1,0],[pw-1,ph-1],[0,ph-1]]]), rot)[0]
    points = np.rint(points - points.min(axis=0)).astype(np.int32)
    free = np.array([width-1,height-1]) - points.max(axis=0)
    if (free < 0).any():
        raise ValueError("纸张超出图像范围")
    points += np.rint(free * [tx,ty]).astype(np.int32)
    return height, points, angle


def add_clips(frame, mask, side, rng):
    """Opaque jaws at the visible edge. Only the contact area is removed from the mask."""
    h,w = mask.shape
    x, _, pw, _ = cv.boundingRect(mask)
    clips = []
    for center in np.linspace(.09, .91, int(rng.integers(4, 9))):
        cw = max(7, round(w * rng.uniform(.012, .021)))
        left = max(0, min(w-cw, round(x+pw*(center+rng.uniform(-.02,.02))-cw/2)))
        ys = np.flatnonzero(mask[:,left:left+cw].any(axis=1))
        if not ys.size:
            continue
        bite = max(1, round(rng.uniform(.0015,.003)*w))
        top = side == "top"
        y0, y1 = (0, int(ys[0])+bite) if top else (int(ys[-1])+1-bite, h)
        y0, y1 = max(0,y0), min(h,y1)
        ch = y1-y0
        u = np.linspace(0,1,cw,dtype=np.float32)[None,:]
        v = np.linspace(0,1,ch,dtype=np.float32)[:,None]
        gray = 27 + 13*np.cos(6.28*u) + 35*np.exp(-((u-.19)/.045)**2)
        surface = gray + 26*np.exp(-((v-.7)/.05)**2) + rng.normal(0,3,(ch,cw))
        jaw = np.clip(surface,0,255).astype('uint8')
        if ch >= 10:
            c = (cw//2,round(ch*.35))
            radius = min(cw//4,ch//5)
            cv.circle(jaw,c,radius,110,-1,cv.LINE_AA)
            cv.circle(jaw,c,radius-1,38,-1,cv.LINE_AA)
            cv.line(jaw,(c[0]-radius//2,c[1]),(c[0]+radius//2,c[1]),9,1)
        area = np.s_[y0:y1,left:left+cw]
        frame[area] = (jaw if top else jaw[::-1])[:,:,None]
        mask[area] = 0
        clips.append([left,y0,cw,ch])
    return clips


def scan(frame, light, rng):
    h,w = frame.shape[:2]
    x = np.linspace(0,1,w,dtype=np.float32)[None,:]
    gain = rng.uniform(.93,1.04) - .1*(x-.5)**2
    gain += rng.normal(0,.006,(1,w)).astype(np.float32)
    flare = np.zeros_like(x)
    if light == "bands":
        for _ in range(5):
            gain += rng.uniform(-.15,.13)*np.exp(-((x-rng.random())/rng.uniform(.02,.08))**2)
    elif light == "glare":
        flare = rng.uniform(20,60)*np.exp(-((x-rng.random())/rng.uniform(.02,.09))**2)
    elif light == "dim":
        gain *= rng.uniform(.73,.89)
    noise = 1.7*rng.standard_normal((h,w),dtype=np.float32)
    for i in range(3):
        frame[:,:,i] = np.clip(frame[:,:,i]*gain + flare + noise + .5,0,255)
    return cv.GaussianBlur(frame,(5,5),rng.uniform(.46,.8))


def render(job, product, width):
    rng = np.random.default_rng(job["seed"])
    details = dict(clips=[], angle=0.)
    if product is None:
        height = round(width / rng.uniform(1.25,2.49))
    else:
        image, matte, info = product
        h,w = matte.shape
        height, points, angle = placement(w/h, width, job["layout"], rng)
        details.update(info, angle=angle, corners=points.tolist())
    bg = belt(width, height, job["background"], job["seed"])
    mask = np.zeros((height,width), np.uint8)
    if product is not None:
        src = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        matrix = cv.getPerspectiveTransform(src, points.astype(np.float32))
        projected = cv.warpPerspective(image, matrix, (width,height), borderMode=cv.BORDER_REPLICATE)
        if matte.all():
            cv.fillPoly(mask,[points],255)
        else:
            mask = cv.warpPerspective(matte, matrix, (width,height), flags=cv.INTER_NEAREST)
        shadow = cv.GaussianBlur(mask,(0,0),max(1.,width/650))
        shadow = cv.warpAffine(shadow,np.float32([[1,0,1],[0,1,3]]),(width,height))
        factor = 1. - shadow.astype(np.float32)*(rng.uniform(.08,.25)/255)
        for i in range(3):
            bg[:,:,i] = bg[:,:,i]*factor
        cv.copyTo(projected,mask,bg)
        if job["clip"]:
            details["clips"] = add_clips(bg,mask,job["clip"],rng)
        if not mask.any():
            raise ValueError("合成后产品消失")
    return scan(bg, job["lighting"], rng), mask, details


def polygon_label(mask):
    h,w = mask.shape
    outlines, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    lines = []
    for i, outline in enumerate(outlines):
        if hierarchy[0,i,3] >= 0 or cv.contourArea(outline) == 0:
            raise ValueError("轮廓含孔或退化，无法精确写入分割 TXT")
        xy = outline.reshape(-1,2) / [w,h]
        lines.append("0 " + " ".join(f"{v:.9f}" for v in xy.flat) + "\n")
    return "".join(lines)
