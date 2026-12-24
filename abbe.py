"""Vector Abbe aerial imaging. All lengths in nm."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.special import j1, eval_jacobi
from scipy.fft import fft2, ifft2, next_fast_len


@dataclass(frozen=True)
class Settings:
    wavelength: float = 365
    na: float = .9
    nm: float = 1
    nw: float = 1
    reduction: float = 4
    width: float = 400
    length_mode: str = "full"
    height: float = 8000
    lines: int = 3
    ratio: float = 1
    illumination: str = 'annular'
    source_txt: str = ''
    direction: str = 'x'
    inner: float = .5
    outer: float = .8
    samples: int = 41
    angle: float = 0
    phase: float = 0
    pixels: int = 512
    step: float = 20
    focus: float = 0

    pattern: str = 'lines'
    tone: str = 'bright'
    polarization: str = 'custom'
    diameter: float = 1600
    rows: int = 3
    pitch_x: float = 3200
    pitch_y: float = 3200
    cell: float = 80
    txt: str = ''

    zernike: tuple[float, ...] | list[float] = (0.,)*37

    @property
    def line_length(self):
        if self.pattern == 'lines' or (self.pattern == 'custom_lines' and self.length_mode == 'full'):
            return self.step*self.pixels*self.reduction
        return self.height

    def validate(self):
        if (not isinstance(self.zernike, (list, tuple)) or len(self.zernike) != 37
                or any(type(c) not in (int, float) or not abs(c) <= 1e7
                       for c in self.zernike)):
            raise ValueError('需要 37 个有限的 Zernike 系数，绝对值不超过 1e7 λ')
        choices = dict(length_mode=('full', 'fixed'), illumination=('annular', 'disk', 'txt'), direction=('x', 'y'),
                       pattern=('line','lines','hole','holes','custom_lines','custom_holes','txt'),
                       tone=('bright','dark'), polarization=('x','y','s','p','custom'))
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(f'{key} 选项无效')
        if not isinstance(self.txt, str) or not isinstance(self.source_txt, str):
            raise ValueError('TXT 格式错误')
        for key, value in asdict(self).items():
            if key in choices or key in ('txt', 'source_txt', 'zernike'):
                continue
            if type(value) not in (int, float) or not abs(value) <= 1e7:
                raise ValueError(f'{key} 数值无效')
        for key, lo, hi in [('rows', 1, 100), ('lines', 1, 100), ('pixels', 32, 1024), ('samples', 3, 101)]:
            v = getattr(self, key)
            if type(v) != int or not lo <= v <= hi:
                raise ValueError(f'{key} 需要 {lo} 到 {hi} 的整数')
        if min(self.wavelength, self.na, self.nm, self.nw, self.reduction,
               self.width, self.height, self.diameter, self.pitch_x, self.pitch_y, self.cell, self.ratio, self.step) < 1e-6:
            raise ValueError('光学和几何尺寸参数必须为正')
        if self.na >= min(self.nw, self.nm*self.reduction):
            raise ValueError('NA 必须小于晶圆折射率和掩模折射率乘缩小率')
        if self.illumination == 'disk' and not 0 < self.outer <= 1:
            raise ValueError('圆形照明需要 0 < σ ≤ 1')
        if self.illumination == 'annular' and not 0 <= self.inner < self.outer <= 1:
            raise ValueError('需要 0 ≤ 内 σ < 外 σ ≤ 1')
        if self.step >= self.wavelength/(4*self.na):
            raise ValueError('强度欠采样，请使像素间距小于 λ/(4 NA)')
        if self.pattern in ('lines', 'holes'):
            if self.pattern == 'holes' and min(self.pitch_x, self.pitch_y) < self.diameter:
                raise ValueError('孔中心距不能小于孔径')
            if max(periods(self)) > self.step*self.pixels:
                raise ValueError('密集图案周期超出视场，请减小周期或使用自定义')
            return
        if self.pattern == 'txt':
            span = max(parse_txt(self.txt).shape)*self.cell
        elif self.pattern in ('hole', 'custom_holes'):
            span = self.diameter
            if self.pattern == 'custom_holes':
                if ((self.lines > 1 and self.pitch_x < span) or
                        (self.rows > 1 and self.pitch_y < span)):
                    raise ValueError('孔中心距不能小于孔径')
                span += max((self.lines-1)*self.pitch_x, (self.rows-1)*self.pitch_y)
        else:
            count = self.lines if self.pattern == 'custom_lines' else 1
            span = max(self.line_length, self.width*(count+(count-1)/self.ratio))
        if span > self.step*self.pixels*self.reduction:
            raise ValueError('图案超过视场，请增加采样数或像素间距')



def parse_source(text):
    rows = []
    for number, line in enumerate(text.lstrip('\ufeff').splitlines(), 1):
        line = line.partition('#')[0].strip()
        if not line:
            continue
        fields = line.split(',') if ',' in line else line.split()
        if len(fields) > 101 or len(rows) >= 101:
            raise ValueError('光源方阵最大为 101 × 101')
        try:
            row = list(map(float, fields))
        except ValueError:
            raise ValueError(f'光源第 {number} 行含无效数值，请移除表头和坐标') from None
        if not np.isfinite(row).all() or min(row) < 0:
            raise ValueError(f'光源第 {number} 行权重必须为非负有限数')
        rows.append(row)
    n = len(rows)
    if n < 3 or any(len(row) != n for row in rows):
        raise ValueError('需要 3×3 至 101×101 的光源权重方阵，每行 N 个数')
    return np.asarray(rows)


def source_grid(p):
    """Return x, y and raw weights, with positive y at the top."""
    imported = p.illumination == 'txt'
    weights = parse_source(p.source_txt) if imported else None
    axis = np.linspace(-1, 1, len(weights) if imported else p.samples)
    x, y = np.meshgrid(axis, axis[::-1])
    r = np.hypot(x, y)
    if imported:
        if np.any(weights[r > 1+1e-12] > 0):
            raise ValueError('光源单位圆外的权重必须为 0')
    else:
        inner = 0 if p.illumination == 'disk' else p.inner
        weights = ((r >= inner-1e-12) & (r <= p.outer+1e-12)).astype(float)
    if not weights.any():
        raise ValueError('光源单位圆内至少需要一个正权重点')
    return x, y, weights


def source(p):
    return weighted_source(p)[0]


def weighted_source(p):
    x, y, weights = source_grid(p)
    keep = weights > 0
    return np.column_stack((x[keep], y[keep])), weights[keep]/weights.max()


def jones(angle, phase):
    """Ideal polarizer J = e e†, angles in degrees."""
    a = np.deg2rad(angle)
    e = np.array([np.cos(a), np.sin(a)*np.exp(1j*np.deg2rad(phase))])
    return np.outer(e, e.conj())


def rotate(u, v, c, e):
    # Rotate the transverse Jones state onto each ray's tangent plane.
    d = (u*e[0]+v*e[1])/(1+c)
    return np.array([e[0]-u*d, e[1]-v*d, -(1+c)*d])


def parse_txt(text):
    rows = []
    for line in text.lstrip('\ufeff').splitlines():
        line = line.partition('#')[0].strip()
        if not line:
            continue
        fields = line.replace(',', ' ').split()
        if len(fields) == 1 and ',' not in line:
            fields = list(line)
        if not fields or any(v not in ('0', '1') for v in fields):
            raise ValueError('TXT 仅支持 0 和 1')
        if rows and len(fields) != len(rows[0]):
            raise ValueError('TXT 各行列数应相同')
        if len(fields) > 1024 or len(rows) >= 1024:
            raise ValueError('TXT 最大 1024 × 1024')
        rows.append(fields)
    if not rows:
        raise ValueError('请选择非空的 TXT 掩模')
    return np.array(rows[::-1], dtype=np.uint8)


def polarization(p, sx, sy):
    if p.polarization == 'custom':
        return np.linalg.eigh(jones(p.angle, p.phase))[1][:, -1]
    if p.polarization in ('x', 'y'):
        return np.eye(2)[int(p.polarization == 'y')]
    phi = np.arctan2(sy, sx) if sx or sy else 0.
    if p.polarization == 's':
        phi += np.pi/2
    return np.array([np.cos(phi), np.sin(phi)])


def array_factor(t, count):
    k = np.rint(t)
    return count*np.sinc(count*(t-k))/np.sinc(t-k)*np.cos(np.pi*(count-1)*k)


def periods(p):
    """Wafer-side unit cell. A zero period denotes an invariant axis."""
    if p.pattern == 'lines':
        pitch = p.width*(1+1/p.ratio)/p.reduction
        return (pitch, 0) if p.direction == 'x' else (0, pitch)
    if p.pattern == 'holes':
        return p.pitch_x/p.reduction, p.pitch_y/p.reduction
    return (p.pixels*p.step,)*2


def spectrum(p, fx, fy):
    cell_area = (p.pixels*p.step)**2
    if p.pattern == 'txt':
        values = parse_txt(p.txt)
        cell = p.cell/p.reduction

        def basis(f, size):
            centers = (np.arange(size)-(size-1)/2)*cell
            return np.exp(-2j*np.pi*np.outer(f, centers))

        area = basis(fy, len(values)) @ values @ basis(fx, values.shape[1]).T
        area *= cell**2*np.sinc(cell*fx)*np.sinc(cell*fy)
    elif p.pattern in ('hole', 'holes', 'custom_holes'):
        radius = p.diameter/(2*p.reduction)
        t = 2*np.pi*radius*np.hypot(fx, fy)
        area = np.pi*radius**2*np.divide(2*j1(t), t, out=np.ones_like(t), where=t!=0)
        if p.pattern == 'holes':
            cell_area = np.prod(periods(p))
        if p.pattern == 'custom_holes':
            area *= array_factor(fx*p.pitch_x/p.reduction, p.lines)
            area *= array_factor(fy*p.pitch_y/p.reduction, p.rows)
    else:
        if p.pattern in ('lines', 'custom_lines') and p.direction == 'y':
            fx, fy = fy, fx
        w, h = p.width/p.reduction, p.line_length/p.reduction
        area = w*h*np.sinc(w*fx)*np.sinc(h*fy)
        if p.pattern == 'lines':
            cell_area = h*max(periods(p))
        if p.pattern == 'custom_lines':
            area *= array_factor(fx*w*(1+1/p.ratio), p.lines)
    mask = area/cell_area
    if p.tone == 'dark':
        return ((fx == 0) & (fy == 0)).astype(float)-mask
    return mask


# Fringe ordering: cosine before sine, followed by the extra spherical Z37.
FRINGE = [(2*k-m, signed) for k in range(6) for m in range(k, -1, -1)
          for signed in ((m, -m) if m else (0,))] + [(12, 0)]


def wavefront(x, y, coefficients):
    """Unit-RMS disk modes in waves. Negative m denotes sine."""
    r2 = x*x + y*y
    q = x + 1j*y
    waves = np.zeros_like(r2, dtype=float)
    for (n, signed), weight in zip(FRINGE, coefficients):
        if not weight:
            continue
        m = abs(signed)
        radial = eval_jacobi((n-m)//2, 0, m, 2*r2-1)
        angular = q**m
        norm = np.sqrt((n+1)*(2 if m else 1))
        waves += weight*norm*radial*(angular.imag if signed < 0 else angular.real)
    return waves


def pupil_terms(p, a, d):
    """Direction cosines, unwrapped phase in radians and amplitude RC."""
    r2 = a*a+d*d
    u, v = a*p.na/p.nw, d*p.na/p.nw
    cw = np.sqrt(1-u*u-v*v)
    cm = np.sqrt(1-r2*(p.na/(p.reduction*p.nm))**2)
    waves = wavefront(a, d, p.zernike) + p.focus*p.nw*(cw-1)/p.wavelength
    return u, v, cw, 2*np.pi*waves, np.sqrt(cm/cw)


def optics(p):
    """Two north-up maps and rows of sx, sy, Re Ex, Im Ex, Re Ey, Im Ey."""
    p.validate()
    f = np.linspace(-1, 1, 257)
    x, y = np.meshgrid(f, f[::-1])
    inside = x*x+y*y <= 1
    maps = np.full((2, len(f), len(f)), np.nan)
    maps[:, inside] = pupil_terms(p, x[inside], y[inside])[-2:]
    rays = []
    for sx, sy in source(p):
        ex, ey = polarization(p, sx, sy)
        rays.append([sx, sy, ex.real, ex.imag, ey.real, ey.imag])
    return maps, np.asarray(rays)


def simulate(p=Settings()):
    p.validate()
    points, weights = weighted_source(p)
    n = p.pixels
    periodic = p.pattern in ('lines', 'holes')
    px, py = periods(p)
    def orders(period):
        bound = int(np.floor(2*period*p.na/p.wavelength))
        return np.arange(-bound, bound+1)

    fx, fy = orders(px), orders(py)
    bx, by = len(fx)//2, len(fy)//2
    # Intensity bandwidth is twice the pupil radius. Accumulate on a
    # compact alias-free grid, then Fourier interpolate to output pixels.
    m = next_fast_len(max(len(fx), len(fy)))
    if len(points)*m*m > 45_000_000:
        raise ValueError('计算量过大，请减少光源采样数或视场')
    total = np.zeros((m, m))
    clear = 0.
    kx, ky = fx/(px or 1), fy/(py or 1)
    mask = spectrum(p, kx[None, :], ky[:, None])
    grid = np.zeros((3, m, m), complex)
    for (sx, sy), weight in zip(points, weights):
        e = polarization(p, sx, sy)
        x, y = kx*p.wavelength/p.na+sx, ky*p.wavelength/p.na+sy
        iy, ix = np.nonzero(y[:, None]**2+x**2 <= 1+1e-13)
        a, d = x[ix], y[iy]
        u, v, cw, phase, rc = pupil_terms(p, a, d)
        pupil = rc*np.exp(1j*phase)
        grid.fill(0)
        grid[:, fy[iy], fx[ix]] = rotate(u, v, cw, e)*(pupil*mask[iy, ix])
        field = ifft2(grid, norm='forward')
        total += weight*np.sum(abs(field)**2, axis=0)
        clear += weight*rc[(ix == bx) & (iy == by)].item()**2
    coeff = fft2(total/clear, norm='forward')
    idx = np.ix_(fy, fx)
    if periodic:
        # Evaluate the unit-cell Fourier series without rounding the pitch to pixels.
        pos = (np.arange(n)-n//2)*p.step
        ex = np.exp(2j*np.pi*np.outer(kx, pos))
        ey = np.exp(2j*np.pi*np.outer(pos, ky))
        return np.maximum(0, (ey @ coeff[idx] @ ex).real)
    out = np.zeros((n, n), complex)
    out[idx] = coeff[idx]
    return np.maximum(0, np.fft.fftshift(ifft2(out, norm='forward').real))


def mask_samples(p, axis):
    """Sample binary amplitude at mask-side coordinates in nm."""
    x, y = axis[None, :], axis[:, None]

    def distance(u, pitch, count):
        if count == 1:
            return u
        offset = (count-1)/2 if count else 0
        index = np.rint(u/pitch + offset)
        if count:
            index = np.clip(index, 0, count-1)
        return u-(index-offset)*pitch

    if p.pattern == 'txt':
        a = parse_txt(p.txt)
        ny, nx = a.shape
        i = np.floor(x/p.cell+nx/2).astype(int)
        j = np.floor(y/p.cell+ny/2).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
        on = inside & (a[j.clip(0, ny-1), i.clip(0, nx-1)] == 1)
    elif 'hole' in p.pattern:
        nx, ny = {'hole': (1, 1), 'holes': (0, 0), 'custom_holes': (p.lines, p.rows)}[p.pattern]
        on = np.hypot(distance(x, p.pitch_x, nx), distance(y, p.pitch_y, ny)) <= p.diameter/2
    else:
        if p.direction == 'y' and p.pattern != 'line':
            x, y = y, x
        count = {'line': 1, 'lines': 0, 'custom_lines': p.lines}[p.pattern]
        dx = distance(x, p.width*(1+1/p.ratio), count)
        on = (dx >= -p.width/2) & (dx < p.width/2) & (abs(y) <= p.line_length/2)
    return (on if p.tone == 'bright' else ~on).astype(np.uint8)


def export_data(p, kind, fmt):
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED

    p.validate()
    if kind != 'all':
        return encode_dataset(p, kind, fmt)
    image = simulate(p)
    charts = optics(p)
    buf = BytesIO()
    with ZipFile(buf, 'w', compression=ZIP_DEFLATED) as archive:
        for name in ('aerial', 'profile_x', 'profile_y', 'source', 'mask', 'phase_rad', 'rc'):
            archive.writestr(f'{name}.{fmt}', encode_dataset(p, name, fmt, image, charts))
    return buf.getvalue()


def encode_dataset(p, kind, fmt, image=None, charts=None):
    from io import BytesIO
    from scipy.io import savemat

    axis = (np.arange(p.pixels)-p.pixels//2)*p.step
    grid = True
    xname, yname = 'x_nm', 'y_nm'
    if kind == 'source':
        _, _, values = source_grid(p)
    elif kind in ('phase_rad', 'rc'):
        maps, _ = charts if charts is not None else optics(p)
        axis = np.linspace(-1, 1, maps.shape[-1])
        xname, yname = 'qx', 'qy'
        values = maps[int(kind == 'rc'), ::-1]
    elif kind == 'mask':
        # Pixel centres, top row first, matching the mask file convention.
        centres = (np.arange(p.pixels)-(p.pixels-1)/2)*p.step*p.reduction
        values = mask_samples(p, centres)[::-1]
    elif kind in ('aerial', 'profile_x', 'profile_y'):
        values = image if image is not None else simulate(p)
        if kind != 'aerial':
            grid = False
            along_x = kind == 'profile_x'
            cut = (values if along_x else values.T)[p.pixels//2]
            columns = {xname if along_x else yname: axis, 'intensity': cut}
    else:
        raise ValueError('未知数据类型')

    buf = BytesIO()
    if kind == 'mask' and fmt == 'txt':
        # Plain ASCII digits, no BOM or headers. Use the same bytes in ZIP.
        np.savetxt(buf, values, fmt='%d', delimiter=' ', newline='\r\n', encoding='ascii')
    elif kind == 'mask' and fmt in ('csv', 'mesh'):
        np.savetxt(buf, values, fmt='%d', delimiter=',' if fmt == 'csv' else '\t')
    elif fmt in ('txt', 'mesh', 'mat'):
        if not grid:
            values = cut[:, None]
        if fmt == 'mat':
            savemat(buf, {kind: values})
        else:
            np.savetxt(buf, values, fmt='%.17g' if kind == 'source' else '%.15g', delimiter='\t')
    elif fmt == 'csv' and kind == 'source':
        np.savetxt(buf, values, fmt='%.17g', delimiter=',')
    elif fmt == 'csv':
        sep = ','
        if grid:
            header = yname+'/'+xname+sep+sep.join(format(x, '.15g') for x in axis)
            rows = np.column_stack((axis, values))
        else:
            header = sep.join(columns)
            rows = np.column_stack(list(columns.values()))
        np.savetxt(buf, rows, fmt='%.15g', delimiter=sep, header=header, comments='')
    else:
        raise ValueError('未知导出格式')
    return buf.getvalue()
