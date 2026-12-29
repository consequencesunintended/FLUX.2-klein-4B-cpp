# Compares two images written by flux2-cli as .bmp. Usage: compare-bmp.py a.bmp b.bmp minimum_psnr
import math
import struct
import sys


def pixels(path):
    data = open(path, "rb").read()
    return data[struct.unpack_from("<I", data, 10)[0]:]


a, b = pixels(sys.argv[1]), pixels(sys.argv[2])
assert len(a) == len(b), "the images have different sizes"
mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
spread = max(a) - min(a)
psnr = 10 * math.log10(255**2 / max(mse, 1e-9))
print(f"PSNR {psnr:.1f} dB, largest difference {max(abs(x - y) for x, y in zip(a, b))}, value range {spread}")
sys.exit(psnr < float(sys.argv[3]) or spread < 50)
