"""Read local-file headers from the start of a (possibly partial) zip: names, sizes, methods.

Usage: python -I peek_zip_headers.py <zip> [max_entries]
Only reads headers; never extracts or executes anything.
"""
import struct
import sys

path, cap = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
with open(path, "rb") as f:
    pos, n = 0, 0
    while n < cap:
        f.seek(pos)
        h = f.read(30)
        if len(h) < 30 or h[:4] != b"PK\x03\x04":
            print("stop at", pos, h[:4]); break
        flags, method = struct.unpack("<HH", h[6:10])
        csize, usize, nlen, xlen = struct.unpack("<IIHH", h[18:30])
        name = f.read(nlen).decode("utf-8", "replace")
        extra = f.read(xlen)
        if csize == 0xFFFFFFFF:                      # zip64 sizes in the extra field
            i = 0
            while i + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[i:i + 4])
                if hid == 1:
                    usize, csize = struct.unpack("<QQ", extra[i + 4:i + 20]); break
                i += 4 + hlen
        print(f"{name}  method={method} flags={flags:#x} csize={csize} usize={usize}")
        if flags & 0x8 and csize == 0:
            print("data descriptor without sizes: cannot skip further"); break
        pos += 30 + nlen + xlen + csize
        n += 1
