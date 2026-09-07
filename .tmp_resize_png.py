import struct
import sys
import zlib


def chunks(data):
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        yield kind, payload
        pos += 12 + length


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else b if pb <= pc else c


src, dst, out_w = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = open(src, "rb").read()
items = list(chunks(data))
ihdr = next(payload for kind, payload in items if kind == b"IHDR")
w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", ihdr)
if depth != 8 or color != 2 or interlace != 0:
    raise SystemExit(f"unsupported PNG: depth={depth}, color={color}, interlace={interlace}")
raw = zlib.decompress(b"".join(payload for kind, payload in items if kind == b"IDAT"))
bpp, stride = 3, w * 3
rows, prev, pos = [], bytearray(stride), 0
for _ in range(h):
    filt = raw[pos]
    scan = bytearray(raw[pos + 1 : pos + 1 + stride])
    pos += stride + 1
    for x in range(stride):
        left = scan[x - bpp] if x >= bpp else 0
        up = prev[x]
        upper_left = prev[x - bpp] if x >= bpp else 0
        if filt == 1:
            scan[x] = (scan[x] + left) & 255
        elif filt == 2:
            scan[x] = (scan[x] + up) & 255
        elif filt == 3:
            scan[x] = (scan[x] + ((left + up) // 2)) & 255
        elif filt == 4:
            scan[x] = (scan[x] + paeth(left, up, upper_left)) & 255
        elif filt != 0:
            raise SystemExit(f"unsupported filter {filt}")
    rows.append(bytes(scan))
    prev = scan

out_h = max(1, round(h * out_w / w))
encoded_rows = []
for oy in range(out_h):
    sy = min(h - 1, oy * h // out_h)
    source = rows[sy]
    row = bytearray(out_w * 3)
    for ox in range(out_w):
        sx = min(w - 1, ox * w // out_w)
        row[ox * 3 : ox * 3 + 3] = source[sx * 3 : sx * 3 + 3]
    encoded_rows.append(b"\x00" + bytes(row))


def make_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


output = b"\x89PNG\r\n\x1a\n"
output += make_chunk(b"IHDR", struct.pack(">IIBBBBB", out_w, out_h, 8, 2, 0, 0, 0))
output += make_chunk(b"IDAT", zlib.compress(b"".join(encoded_rows), 9))
output += make_chunk(b"IEND", b"")
open(dst, "wb").write(output)
