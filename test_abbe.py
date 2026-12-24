import unittest
import numpy as np
from abbe import Settings, source, simulate, jones, rotate


class Imaging(unittest.TestCase):
    def test_fixed_length_lines(self):
        a = simulate(Settings(pattern="custom_lines", width=1600, length_mode="fixed"))
        self.assertEqual(a.shape, (512, 512))
        self.assertEqual(len(source(Settings())), 492)
        self.assertTrue(np.all(a[256, [216, 256, 296]] > .75))
        self.assertTrue(np.all(a[256, [236, 276]] < .06))

    def test_polarization(self):
        np.testing.assert_equal(jones(0, 0), np.diag([1, 0]))
        ray = np.array([.36, .48, .8])
        e = rotate(*ray, np.array([1, 1j])/np.sqrt(2))
        self.assertAlmostEqual(abs(ray @ e), 0)
        self.assertAlmostEqual(np.linalg.norm(e), 1)

    def test_clear(self):
        p = Settings(pattern="custom_lines", lines=1, pixels=64, width=5120, height=5120, samples=9)
        np.testing.assert_allclose(simulate(p), 1, atol=1e-12)

    def test_full_fft(self):
        p = Settings(pattern="custom_lines", width=1600, length_mode="fixed", pixels=129, samples=9, focus=120, zernike=[0.]*6+[.02]+[0.]*30)
        f = np.fft.fftfreq(p.pixels, p.step)
        x, y = np.meshgrid(f, f)
        mask = (400*2000/(p.pixels*p.step)**2 * np.sinc(400*x)
                * np.sinc(2000*y) * (1+2*np.cos(2*np.pi*800*x)))
        image = np.zeros_like(x)
        reference = 0
        for sx, sy in source(p):
            a, b = x*p.wavelength/p.na+sx, y*p.wavelength/p.na+sy
            r = a*a+b*b
            inside = r <= 1+1e-13
            c = np.sqrt(1-p.na**2*r.clip(max=1))
            amp = np.sqrt(1-p.na**2*r.clip(max=1)/16)/c
            reference += amp[0, 0]
            phase = p.zernike[6]*np.sqrt(8)*a*(3*r-2)+p.focus*(c-1)/p.wavelength
            pupil = inside*mask*np.sqrt(amp)*np.exp(2j*np.pi*phase)
            u, v = a*p.na, b*p.na
            for component in (1-u*u/(1+c), -u*v/(1+c), -u):
                image += abs(np.fft.ifft2(component*pupil, norm='forward'))**2
        np.testing.assert_allclose(simulate(p), np.fft.fftshift(image/reference), atol=1e-12)

    def test_sampling(self):
        with self.assertRaises(ValueError):
            simulate(Settings(step=120))

    def test_txt_rectangle(self):
        for tone in ('bright', 'dark'):
            p = dict(samples=9, pixels=128, tone=tone)
            expected = simulate(Settings(pattern='line', width=1600, **p))
            actual = simulate(Settings(pattern='txt', cell=1600, txt='1\n'*5, **p))
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_txt_orientation(self):
        from abbe import parse_txt
        np.testing.assert_equal(parse_txt('1,0\n0 1'), [[0, 1], [1, 0]])
        for bad in ('', '10\n1', '012'):
            with self.assertRaises(ValueError):
                parse_txt(bad)

    def test_holes(self):
        from abbe import spectrum
        f = np.zeros((1, 1))
        for pattern, count in [('hole', 1), ("custom_holes", 9)]:
            p = Settings(pattern=pattern)
            expected = np.pi*200**2*count/(512*20)**2
            self.assertAlmostEqual(spectrum(p, f, f).item(), expected)
        with self.assertRaises(ValueError):
            Settings(pattern='holes', pitch_x=800).validate()

    def test_polarizations(self):
        from abbe import polarization
        for mode, vector in [('x',[1,0]), ('y',[0,1]), ('s',[-.8,.6]), ('p',[.6,.8])]:
            np.testing.assert_allclose(polarization(Settings(polarization=mode), .3, .4), vector)

    def test_fringe_modes(self):
        from abbe import FRINGE, wavefront
        self.assertEqual(FRINGE[6:9], [(3, 1), (3, -1), (4, 0)])
        self.assertEqual(FRINGE[-1], (12, 0))
        # Disk quadrature in radius squared and azimuth.
        t, w = np.polynomial.legendre.leggauss(16)
        q = np.sqrt((1+t[:, None])/2)*np.exp(2j*np.pi*np.arange(32)/32)
        modes = np.array([wavefront(q.real, q.imag, row) for row in np.eye(37)])
        gram = np.einsum('ijk,ljk,j->il', modes, modes, w)/64
        np.testing.assert_allclose(gram, np.eye(37), atol=1e-12)

    def test_zernike_piston_and_spherical(self):
        opts = dict(pixels=128, samples=9, pattern="custom_lines")
        ref = simulate(Settings(**opts, zernike=[0.]*6+[.02]+[0.]*30))
        z = [0.]*37
        z[0], z[6] = .4, .02
        np.testing.assert_allclose(simulate(Settings(**opts, zernike=z)), ref, atol=1e-12)
        z[36] = .08
        self.assertGreater(abs(simulate(Settings(**opts, zernike=z))-ref).max(), .001)
        for invalid in (z[:-1], [float('nan')]*37):
            with self.assertRaises(ValueError):
                Settings(zernike=invalid).validate()

    def test_optics(self):
        from abbe import optics
        (phase, rc), rays = optics(Settings(polarization="s", zernike=[0.]*6+[.02]+[0.]*30))
        self.assertEqual(rays.shape, (492, 6))
        np.testing.assert_allclose(rays[:, 0]*rays[:, 2]+rays[:, 1]*rays[:, 4], 0, atol=1e-14)
        self.assertTrue(np.isnan(rc[0, 0]))
        self.assertEqual(rc[128, 128], 1)
        self.assertAlmostEqual(rc[0, 128], ((1-.225**2)/(1-.9**2))**.25)
        self.assertAlmostEqual(phase[128, -1], 2*np.pi*.02*np.sqrt(8))
        self.assertAlmostEqual(phase[128, 0], -phase[128, -1])

    def test_disk_and_weighted_source(self):
        disk = source(Settings(illumination='disk', outer=.4))
        self.assertTrue(np.any(np.all(disk == 0, axis=1)))
        np.testing.assert_equal(disk, source(Settings(inner=0, outer=.4)))
        opts = dict(pattern="custom_lines", illumination='txt', pixels=128)
        def image(wx, wy):
            matrix = np.zeros((5, 5))
            matrix[2, 3], matrix[1, 2] = wx, wy
            text = '\n'.join(' '.join(map(str, row)) for row in matrix)
            return simulate(Settings(**opts, source_txt=text))
        x, y, both = image(1, 0), image(0, 1), image(2, 1)
        np.testing.assert_allclose(both, (2*x+y)/3, atol=1e-12)
        for txt in ('', '0 0 -1', '1 1', '0 0 0', '0 nan'):
            with self.assertRaises(ValueError):
                source(Settings(**opts, source_txt=txt))

    def test_dense_direction(self):
        opts = dict(width=1200, pixels=128, samples=9, zernike=[0.]*37)
        x = simulate(Settings(**opts, direction='x', polarization='x'))
        y = simulate(Settings(**opts, direction='y', polarization='y'))
        np.testing.assert_allclose(x.T, y, atol=1e-12)

    def test_full_length_default(self):
        p = Settings()
        self.assertEqual((p.width, p.direction, p.line_length), (400, 'x', 40960))
        self.assertEqual(Settings(pixels=128, step=25, reduction=5).line_length, 16000)
        image = simulate(p)
        np.testing.assert_allclose(image, np.broadcast_to(image[0], image.shape), atol=1e-12)
        np.testing.assert_allclose(image, .25, atol=1e-12)

    def test_dense_repetition(self):
        self.assertEqual(Settings().zernike, (0.,)*37)
        for pattern in ['lines', 'holes']:
            opts = dict(pattern=pattern, pixels=128, samples=9, width=1200,
                        pitch_x=2400, pitch_y=3200)
            a = simulate(Settings(**opts))
            self.assertGreater(np.ptp(a), .01)
            np.testing.assert_allclose(a[:, 30:], a[:, :-30], atol=1e-12)
            np.testing.assert_allclose(a[40:], a[:-40], atol=1e-12)
            np.testing.assert_allclose(a, simulate(Settings(**opts, lines=1, rows=1)))

    def test_export_formats(self):
        from abbe import export_data
        from io import BytesIO
        from scipy.io import loadmat
        p = Settings(pixels=64, samples=9)
        for kind in ('aerial', 'mask', 'profile_x', 'profile_y', 'source', 'phase_rad', 'rc'):
            mat = loadmat(BytesIO(export_data(p, kind, 'mat')))
            self.assertEqual([k for k in mat if not k.startswith('__')], [kind])
            csv = BytesIO(export_data(p, kind, 'csv'))
            header = csv.readline().decode().strip().split(',')
            table = np.loadtxt(csv, delimiter=',')
            if kind in ('source', 'mask'):
                csv.seek(0)
                expected = np.loadtxt(csv, delimiter=',')
                self.assertEqual(expected.shape, (9, 9) if kind == 'source' else (64, 64))
            elif kind.startswith('profile'):
                self.assertEqual(header[1], 'intensity')
                expected = table[:, 1:]
            else:
                self.assertIn('/', header[0])
                expected = table[:, 1:]
            np.testing.assert_allclose(mat[kind], expected, atol=1e-12)
            for fmt in ('txt', 'mesh'):
                raw = BytesIO(export_data(p, kind, fmt))
                values = np.loadtxt(raw, comments=None, ndmin=2)
                np.testing.assert_allclose(values, expected, atol=1e-12)

    def test_export_mask(self):
        from abbe import mask_samples
        axis = np.array([-400., 0., 400.])
        for pattern in ('line', 'lines', 'hole', 'holes', 'custom_lines', 'custom_holes', 'txt'):
            opts = dict(pattern=pattern, txt='100\n010\n000', cell=400)
            bright = mask_samples(Settings(**opts), axis)
            dark = mask_samples(Settings(**opts, tone='dark'), axis)
            np.testing.assert_array_equal(bright+dark, np.ones((3, 3)))
            self.assertEqual(bright[1, 1], 1)
        self.assertEqual(bright[-1, 0], 1)

    def test_all_exports(self):
        from abbe import export_data
        from io import BytesIO
        from zipfile import ZipFile
        from scipy.io import loadmat
        p = Settings(pixels=64, samples=9)
        names = 'aerial profile_x profile_y source mask phase_rad rc'.split()
        for fmt in ('mesh', 'txt', 'csv', 'mat'):
            with ZipFile(BytesIO(export_data(p, 'all', fmt))) as archive:
                self.assertCountEqual(archive.namelist(), [f'{k}.{fmt}' for k in names])
                for k in names:
                    payload = archive.read(f'{k}.{fmt}')
                    if fmt == 'mat':
                        self.assertIn(k, loadmat(BytesIO(payload)))
                    else:
                        self.assertEqual(payload, export_data(p, k, fmt))

    def test_source_matrix_roundtrip(self):
        from abbe import export_data
        from io import BytesIO
        from scipy.io import loadmat
        text = '0 0 0\n0 0 0\n0 0 0'
        for value in ['0', '-1', 'nan', 'inf']:
            with self.assertRaises(ValueError):
                source(Settings(illumination='txt', source_txt=text.replace('0', value)))
        with self.assertRaises(ValueError):
            source(Settings(illumination='txt', source_txt='1'+text[1:]))
        grid = '0 0 0 0 0\n0 0 2 0 0\n0 0 0 3 0\n0 0 0 0 0\n0 0 0 0 0'
        p = Settings(illumination='txt', source_txt=grid, pattern='custom_lines', pixels=128)
        np.testing.assert_equal(source(p), [[0, .5], [.5, 0]])
        raw = loadmat(BytesIO(export_data(p, 'source', 'mat')))['source']
        np.testing.assert_equal(raw, np.loadtxt(grid.splitlines()))
        for fmt in ('txt', 'mesh', 'csv'):
            saved = export_data(p, 'source', fmt).decode()
            q = Settings(illumination='txt', source_txt=saved, pattern='custom_lines', pixels=128)
            np.testing.assert_equal(simulate(q), simulate(p))
            np.testing.assert_equal(loadmat(BytesIO(export_data(q, 'source', 'mat')))['source'], raw)

    def test_binary_mask_files(self):
        from abbe import export_data
        from io import BytesIO
        from scipy.io import loadmat
        for tone in ('bright', 'dark'):
            p = Settings(pattern='txt', txt='10\n00', cell=1280, pixels=32, tone=tone)
            expected = np.zeros((32, 32), dtype=np.uint8)
            expected[:16, :16] = 1
            if tone == 'dark':
                expected = 1-expected
            mat = loadmat(BytesIO(export_data(p, 'mask', 'mat')))['mask']
            self.assertEqual(mat.dtype, np.uint8)
            np.testing.assert_array_equal(mat, expected)
            for fmt in ('txt', 'csv', 'mesh'):
                raw = export_data(p, 'mask', fmt)
                self.assertFalse(set(raw)-set(b'01 ,\t\r\n'))
                np.testing.assert_array_equal(np.loadtxt(BytesIO(raw), delimiter=',' if fmt == 'csv' else None), expected)

    def test_mask_text_roundtrip(self):
        from abbe import export_data, parse_txt
        from io import BytesIO
        from zipfile import ZipFile
        for n in (512, 1024):
            p = Settings(pixels=n)
            raw = export_data(p, 'mask', 'txt')
            self.assertEqual(set(raw), set(b'01 \r\n'))
            self.assertEqual(raw.count(b'\r\n'), n)
            self.assertEqual(parse_txt(raw.decode('ascii')).shape, (n, n))
            if n == 512:
                with ZipFile(BytesIO(export_data(p, 'all', 'txt'))) as archive:
                    self.assertEqual(archive.read('mask.txt'), raw)
