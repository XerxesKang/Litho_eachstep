import unittest
import numpy as np
from abbe import Settings, source, simulate, jones, rotate


class Imaging(unittest.TestCase):
    def test_default(self):
        a = simulate()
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
        p = Settings(lines=1, pixels=64, width=5120, height=5120, samples=9)
        np.testing.assert_allclose(simulate(p), 1, atol=1e-12)

    def test_full_fft(self):
        p = Settings(pixels=129, samples=9, focus=120)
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
            phase = p.coma*np.sqrt(8)*a*(3*r-2)+p.focus*(c-1)/p.wavelength
            pupil = inside*mask*np.sqrt(amp)*np.exp(2j*np.pi*phase)
            u, v = a*p.na, b*p.na
            for component in (1-u*u/(1+c), -u*v/(1+c), -u):
                image += abs(np.fft.ifft2(component*pupil, norm='forward'))**2
        np.testing.assert_allclose(simulate(p), np.fft.fftshift(image/reference), atol=1e-12)

    def test_sampling(self):
        with self.assertRaises(ValueError):
            simulate(Settings(step=120))
