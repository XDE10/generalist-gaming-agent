import math as _math

import numpy as _np

if __package__:
    from .sandbox import ScreenPoint, _score_bounds
else:
    from sandbox import ScreenPoint, _score_bounds

CTL_CELL = 4
CTL_TOL = 30
CTL_SHIFT_MIN = 0.12


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _pixel_index(q, size):
    return round(_clamp(q, 0, 999) * (size - 1) / 999)


def _screen_coord(i, size):
    return round(float(i) * 999 / max(1, size - 1))


class Blob:
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static', 'fill', 'vx', 'vy', 'area')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False, fill=None, vx=0.0, vy=0.0, area=None):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b
        self.static = static
        self.fill, self.area = fill, area
        self.vx, self.vy = vx, vy

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        size = '' if self.area is None else f' n={self.n}px area={self.area:.4g}'
        return f'({self.x},{self.y} {self.w}x{self.h}{size}{" static" if self.static else ""})'

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k] if isinstance(k,slice) or k>=0 else (self.x,self.y)[k]

    def __iter__(self):
        return iter((self.x, self.y))

    def __len__(self):
        return 2


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None, cell=CTL_CELL, labeler=None):
    h, w = mask.shape
    C = cell

    yb, xb = _np.nonzero(mask)
    if not len(yb):
        return []
    cm = _np.zeros((-(-h // C), -(-w // C)), bool)
    rows, cols = yb // C, xb // C
    cm[rows,cols] = True
    if labeler is not None:
        count, lab = labeler(cm.view(_np.uint8))
        n = count-1
    else:
        ys,xs = _np.nonzero(cm)
        on = set(zip(ys.tolist(), xs.tolist()))
        lab = _np.zeros(cm.shape, _np.int32)
        n = 0
        for cell in list(on):
            if cell not in on:
                continue
            n += 1
            on.discard(cell)
            stack = [cell]
            while stack:
                cy, cx = stack.pop()
                lab[cy, cx] = n
                for nb in ((cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1), (cy, cx - 1), (cy, cx + 1),
                           (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1)):
                    if nb in on:
                        on.discard(nb)
                        stack.append(nb)
    lb = lab[rows,cols]
    cnt = _np.bincount(lb, minlength=n + 1)
    order = _blob_order(cnt,cm,lab,limit,min_n,labeler is not None)
    return _blob_stats(h,w,lb,xb,yb,cnt,order,img,static)


def _blob_order(cnt,cm,lab,limit,min_n,unordered,ids=None):
    if ids is None:
        ids = _np.flatnonzero(cnt[1:] >= min_n)+1
    if unordered and ids.size>1:
        sizes = _np.sort(cnt[ids])[::-1][:limit+1]
        if _np.any(sizes[1:]==sizes[:-1]):
            ys,xs = _np.nonzero(cm)
            on = set(zip(ys.tolist(), xs.tolist()))
            ids = _np.asarray([i for i in dict.fromkeys(lab[pos] for pos in on) if cnt[i]>=min_n])
    order = ids[_np.argsort(-cnt[ids],kind='stable')[:limit]].tolist()
    return order


def _blob_stats(h,w,lb,xb,yb,cnt,order,img,static):
    n = len(cnt)-1
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb,xb]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (_np.bincount(lb, weights=static[yb,xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    if len(order)>12:
        cnt,sx,sy,x0,y0,x1,y1 = (a.tolist() for a in (cnt,sx,sy,x0,y0,x1,y1))
        if col is not None:
            col = [a.tolist() for a in col]
        if stc is not None:
            stc = stc.tolist()
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(_screen_coord(sx[i] / c, w), _screen_coord(sy[i] / c, h),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        _screen_coord(x0[i], w), _screen_coord(y0[i], h), _screen_coord(x1[i], w), _screen_coord(y1[i], h),
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c),
                        fill=float(c) / int((x1[i] - x0[i] + 1) * (y1[i] - y0[i] + 1)), area=float(c)/(w*h)))
    return out


def _near_rgb(a, b, tol=48):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def ctl_motion_mask(current, previous, tolerance):
    moving = _np.abs(current[..., 0] - previous[..., 0]) > tolerance
    for band in (1, 2):
        moving |= _np.abs(current[..., band] - previous[..., band]) > tolerance
    return moving


def _vision_np():
    from types import SimpleNamespace
    names = ('asarray array where nonzero flatnonzero argwhere count_nonzero any all '
             'min max amin amax argmin argmax sum mean median std ptp percentile '
             'abs maximum minimum clip diff roll hypot sqrt square sign arctan2 cos sin '
             'logical_and logical_or logical_not isfinite stack concatenate unique argsort '
             'zeros_like ones_like int8 int16 int32 int64 float32 float64 uint8 uint16 bool_ pi '
             'log log2 log10 log1p exp expm1 floor ceil trunc round radians degrees tan arctan '
             'arcsin arccos gradient nanmean nanmax nanmin argpartition isinf isnan '
             'allclose array_equal logical_xor cumsum add')
    def filled(shape, value, dtype):
        dims = (shape,) if _np.isscalar(shape) else tuple(shape)
        dt = _np.dtype(dtype)
        if dt.kind not in 'buif' or _math.prod(map(int,dims))*dt.itemsize > 8<<20:
            raise ValueError('Use a small numeric or boolean image buffer')
        return _np.full(dims, value, dtype=dt)
    def arange(start, stop=None, step=1, dtype=None):
        if stop is None:
            start, stop = 0, start
        dt = _np.dtype(dtype) if dtype is not None else _np.result_type(start,stop,step)
        if dt.kind not in 'uif' or not step or not (float(stop)-float(start))/float(step) <= 1048576:
            raise ValueError('Use a small numeric range')
        return _np.arange(start, stop, step, dtype=dt)
    def print_options(**kw):
        if not set(kw) <= {'linewidth','precision','suppress','edgeitems','threshold'}:
            raise ValueError('Only numeric display options are supported')
        _np.set_printoptions(**kw)
    names += (' ascontiguousarray copy pad transpose reshape squeeze meshgrid mgrid indices '
              'linspace split hstack vstack column_stack ravel unravel_index '
              'cumprod prod sort flip fliplr flipud rot90 '
              'isclose einsum dot matmul cross histogram histogram2d bincount quantile '
              'nan_to_num float16 uint32 uint64 inf nan diag eye tile repeat take select')
    linalg = SimpleNamespace(**{k:getattr(_np.linalg,k) for k in 'norm solve lstsq inv eig eigh svd det pinv'.split()})
    fft = SimpleNamespace(**{k:getattr(_np.fft,k) for k in 'fft fft2 ifft ifft2 rfft irfft rfft2 irfft2 fftshift ifftshift'.split()})
    return SimpleNamespace(linalg=linalg, fft=fft, arange=arange, set_printoptions=print_options, int=int,
                           ones=lambda shape,dtype=float:filled(shape,1,dtype),
                           zeros=lambda shape,dtype=float:filled(shape,0,dtype),
                           full=lambda shape,fill_value,dtype=None:filled(shape,fill_value,dtype or _np.asarray(fill_value).dtype),
                           **{name:getattr(_np,name) for name in names.split()})


def _rgb8(a):
    if (getattr(a,'dtype',None) == _np.int16 and a.ndim == 3 and a.shape[2] in (3,4)
            and a.size and a.min() >= 0 and a.max() <= 255):
        return a.astype(_np.uint8)
    return a


def vision_modules(cv):
    from types import SimpleNamespace
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
    def tools(mod, names):
        return SimpleNamespace(**{k:getattr(mod,k) for k in names.split() if hasattr(mod,k)})
    image = tools(Image,'fromarray new blend composite merge alpha_composite NEAREST BILINEAR BICUBIC LANCZOS Resampling')
    image.fromarray = lambda obj,*args,**kw: Image.fromarray(_rgb8(obj),*args,**kw)
    pil = SimpleNamespace(Image=image, ImageDraw=tools(ImageDraw,'Draw'),
        ImageFilter=tools(ImageFilter,'GaussianBlur MedianFilter MaxFilter MinFilter FIND_EDGES SHARPEN BLUR'),
        ImageOps=tools(ImageOps,'grayscale autocontrast invert mirror flip equalize crop fit expand'))
    np = _vision_np()
    api = dict(np=np,numpy=np,PIL=pil)
    if cv is not None:
        names = ('cvtColor inRange matchTemplate minMaxLoc connectedComponents connectedComponentsWithStats '
                 'findContours contourArea boundingRect minAreaRect moments arcLength approxPolyDP '
                 'Canny threshold adaptiveThreshold GaussianBlur medianBlur blur erode dilate morphologyEx '
                 'getStructuringElement calcOpticalFlowPyrLK calcOpticalFlowFarneback goodFeaturesToTrack '
                 'createHanningWindow phaseCorrelate '
                 'absdiff mean meanStdDev countNonZero findNonZero bitwise_and bitwise_or bitwise_not bitwise_xor '
                 'resize split merge normalize distanceTransform Sobel Laplacian HoughLinesP HoughCircles '
                 'circle rectangle line fillPoly warpAffine getRotationMatrix2D transform convexHull minEnclosingCircle')
        api['cv2'] = tools(cv,names+' '+' '.join(k for k in dir(cv) if k.isupper() and isinstance(getattr(cv,k),int)))
        if hasattr(cv,'phaseCorrelate'):
            api['cv2'].phaseCorrelation = cv.phaseCorrelate
        def rgb_call(fn,inputs):
            def call(*args,**kw):
                args = tuple(_rgb8(a) if i<len(inputs) else a for i,a in enumerate(args))
                return fn(*args,**{k:_rgb8(v) if k in inputs else v for k,v in kw.items()})
            return call
        for name in ('cvtColor','Canny','threshold','adaptiveThreshold','GaussianBlur','medianBlur','blur','inRange','resize','goodFeaturesToTrack','matchTemplate','calcOpticalFlowFarneback'):
            inputs = {'matchTemplate':('image','templ'),'calcOpticalFlowFarneback':('prev','next'),
                      'Canny':('image',),'goodFeaturesToTrack':('image',)}.get(name,('src',))
            if hasattr(cv,name):
                setattr(api['cv2'],name,rgb_call(getattr(cv,name),inputs))
    return api


def _source_image(view, sources):
    for v, im, box in getattr(sources, 'sources', sources) or ():
        if v is view:
            return im.crop(box) if box else im


def _rgb_plane(view, sources):
    im = _source_image(view, sources)
    if im is None:
        return view
    from PIL import Image
    return _np.asarray(im.resize((view.shape[1],view.shape[0]), Image.BOX), _np.int16)


def _readonly(a):
    return _np.frombuffer(a.tobytes(), _np.int16).reshape(a.shape) if a is not None else None


def _velocity(tracker, blob):
    if not tracker or not isinstance(blob, Blob):
        return (0.,0.)
    matches = [tr for tr in tracker.tracks
               if tr['seen'] == tracker.t and _near_rgb(tr['rgb'], blob.rgb)
               and abs(tr['x'] - blob.x) + abs(tr['y'] - blob.y) <= 14]
    return (matches[0].get('velocity') or (0.,0.)) if len(matches)==1 else (0.,0.)


def lead(state, blob, seconds=0.2):
    point = state._xy(blob)
    dt = min(0.45, max(0.0, float(seconds)))
    return ScreenPoint(int(_clamp(round(q + _clamp(dt * v, -100, 100)), 0, 999))
                       for q, v in zip(point, _velocity(state._tracker,blob)))


class CtlState:
    def set_score_box(self,*args):
        self._score_box = _score_bounds(args)
        return self._score_box

    def request_handoff(self, reason):
        self._handoff = str(reason).strip() or 'review requested'

    def __init__(self, cur, prev, mem, t, n, last, tracker=None, labeler=None, held=None, busy=False):
        self._labeler = labeler
        self._cur, self._prev, self._cache = cur, prev, {}
        self._sources = tuple(getattr(tracker, 'sources', ()) or ())
        self._pixels = next(((im, box) for v, im, box in self._sources if v is cur), None)
        self._regions = {}
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.elapsed = t
        self.W = self.H = 1000
        self.seen = {}
        self.samples, self.chosen = [], set()
        h = held or {}
        self.held = tuple(h.get('keys') or ()) + tuple(h.get('buttons') or ()) if isinstance(h, dict) else tuple(h)
        self.busy = bool(busy)
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        p = getattr(self._tracker, 'prev', None)
        self.dt = getattr(self._tracker, 'dt', 0.) if p is not None and cur is not None and p.shape == cur.shape else 0.
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)
        self.tracks = tuple(
            dict(x=tr['x'], y=tr['y'], vx=round(float(tr['velocity'][0]), 1), vy=round(float(tr['velocity'][1]), 1), rgb=tr['rgb'])
            for tr in (getattr(self._tracker, 'tracks', ()) or ())
            if tr.get('seen') == getattr(self._tracker, 't', None) and tr.get('velocity')
        )

    @property
    def raw(self):
        if 'raw' not in self._cache:
            if self._pixels is None:
                raise ValueError('No original frame for this observation')
            im, box = self._pixels
            self._cache['raw'] = _np.asarray(im.crop(box) if box else im, dtype=_np.uint8)
        return self._cache['raw']

    @property
    def static(self):
        if 'static' not in self._cache:
            mask = self._static
            if mask is None:
                mask = _np.zeros(self._cur.shape[:2],bool)
            self._cache['static'] = _np.frombuffer(mask.tobytes(),bool).reshape(mask.shape)
        return self._cache['static']

    @property
    def prev_raw(self):
        if self._prev is None:
            return None
        if 'prev_raw' not in self._cache:
            im = _source_image(self._prev, self._sources)
            self._cache['prev_raw'] = _np.asarray(im, _np.uint8) if im is not None else None
        return self._cache['prev_raw']

    @property
    def img(self):
        if 'img' not in self._cache:
            self._cache['img'] = _readonly(_rgb_plane(self._cur,self._sources))
        return self._cache['img']

    @property
    def prev(self):
        if 'prev' not in self._cache:
            p = self._prev if self._tracker is None else getattr(self._tracker,'prev',None)
            self._cache['prev'] = _readonly(_rgb_plane(p,self._sources)) if p is not None and p.shape==self._cur.shape else None
        return self._cache['prev']

    prev_img = prev

    def _resolve_plane(self, image, box):
        if image is not None and id(image) in self._regions:
            _, src, reg_box = self._regions[id(image)]
            return src, reg_box if box is None else box
        return image, box

    def xy_to_rc(self, x, y, image=None, box=None):
        image, box = self._resolve_plane(image, box)
        plane = self.img if image is None else image
        h,w = plane.shape[:2]
        r,c = _pixel_index(y,h), _pixel_index(x,w)
        if box is not None:
            rows,cols = self._area(box,plane)
            rh, rw = max(1, rows.stop - rows.start), max(1, cols.stop - cols.start)
            return int(_clamp(r - rows.start, 0, rh - 1)), int(_clamp(c - cols.start, 0, rw - 1))
        return r,c

    def rc_to_xy(self, r, c, image=None, box=None):
        image, box = self._resolve_plane(image, box)
        plane = self.img if image is None else image
        h,w = plane.shape[:2]
        if box is not None:
            rows,cols = self._area(box,plane)
            r,c = r+rows.start,c+cols.start
        return _screen_coord(_clamp(c,0,w-1),w), _screen_coord(_clamp(r,0,h-1),h)

    def _area(self, box, image):
        r0,c0 = self.xy_to_rc(*box[:2],image)
        r1,c1 = self.xy_to_rc(*box[2:],image)
        return slice(min(r0,r1),max(r0,r1)+1), slice(min(c0,c1),max(c0,c1)+1)

    def region(self, *args, image=None):
        if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 4:
            box = tuple(args[0])
        elif len(args) == 4:
            box = tuple(args)
        else:
            raise TypeError('region expects (x0, y0, x1, y1) or a 4-tuple box')
        src, _ = self._resolve_plane(self.img if image is None else image, None)
        crop = src[self._area(box, src)]
        self._regions[id(crop)] = (crop, src, box)
        return crop

    def box_mask(self, box, image=None):
        image, crop = self._resolve_plane(image, None)
        plane = self.img if image is None else image
        mask = _np.zeros(plane.shape[:2],dtype=bool)
        mask[self._area(box,plane)] = True
        return mask if crop is None else mask[self._area(crop,plane)]

    def _mask(self, mask, box, image=None):
        arr = _np.asarray(mask)
        mask = (arr > 0) if arr.dtype != bool else arr
        if box is not None and id(image) in self._regions and mask.shape == image.shape[:2]:
            mask = mask & self.box_mask(box,image)
            box = None
        image, box = self._resolve_plane(image, box)
        for plane in ((image,) if image is not None else (self.img, None)):
            if plane is None:
                try:
                    plane = self.raw
                except ValueError:
                    continue
            shape = plane.shape[:2]
            if box is None:
                if mask.shape == shape:
                    return plane, mask
            else:
                if mask.shape == shape:
                    return plane,mask & self.box_mask(box,plane)
                area = self._area(box,plane)
                if mask.shape == plane[area].shape[:2]:
                    full = _np.zeros(shape,dtype=bool)
                    full[area] = mask
                    return plane, full
        raise ValueError('Match the full image or pass the same box used for s.region')

    def _attach_vel(self, blobs):
        for b in blobs:
            b.vx, b.vy = _velocity(self._tracker,b)
        return blobs

    def blobs(self, mask, min_n=1, box=None, image=None):
        if isinstance(mask, (list, tuple)) and all(isinstance(b, Blob) for b in mask):
            out = [b for b in mask if b.n >= min_n]
            if box is not None:
                x0, y0, x1, y1 = min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])
                out = [b for b in out if x0 <= b.x <= x1 and y0 <= b.y <= y1]
            return out
        plane, mask = self._mask(mask,box,image)
        out = self._attach_vel(ctl_blobs(mask, min_n=min_n, img=plane, static=self._static, cell=1,
                                         labeler=self._labeler))
        if len(self.seen) < 12:
            key = ('blobs', tuple(box)) if box is not None else ('blobs',)
            if out or key not in self.seen:
                self.seen[key] = out
        return out

    def find(self, rgb, tol=CTL_TOL, min_n=1, box=None):
        return self._detect(tuple(int(v) for v in list(rgb)[:3]),tol,min_n,box)

    def moving(self, tol=CTL_TOL, min_n=1, box=None):
        return self._detect(None,tol,min_n,box)

    def _detect(self, rgb, tol, min_n, box):
        query = ('moving',int(tol)) if rgb is None else ('find',rgb,int(tol))
        if box is not None:
            query += (tuple(box),)
        key = query + (int(min_n),)
        if key not in self._cache:
            if rgb is not None:
                mask = _np.abs(self._cur - _np.array(rgb,dtype=_np.int16)).max(-1) <= tol
            elif self._prev is not None and self._prev.shape == self._cur.shape:
                mask = ctl_motion_mask(self._cur,self._prev,tol)
            else:
                mask = None
            if mask is not None and box is not None:
                _, mask = self._mask(mask,box,self._cur)
            self._cache[key] = [] if mask is None else self._attach_vel(
                ctl_blobs(mask,min_n=min_n,img=self._cur,static=self._static,labeler=self._labeler))
        if len(self.seen)<12:
            self.seen[query] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        if 'me' not in self._cache:
            self._cache['me'] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache['me']
            self.seen[('me',)] = [b] if b is not None else []
        return self._cache['me']

    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return _math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        pick = min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None
        if pick is not None:
            self.chosen.add(id(pick))
        return pick

    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    def pixel(self, x, y):
        if len(self.samples) < 24:
            self.samples.append((int(_clamp(x, 0, 999)), int(_clamp(y, 0, 999))))

        if self._pixels is not None:
            im, box = self._pixels
            l, t, r, b = box or (0, 0, im.width, im.height)
            return im.getpixel((l + _pixel_index(x,r-l), t + _pixel_index(y,b-t)))
        plane = self._cache.get('raw', self._cur)
        h,w = plane.shape[:2]
        return tuple(map(int, plane[_pixel_index(y,h), _pixel_index(x,w)]))

    rgb = pixel
