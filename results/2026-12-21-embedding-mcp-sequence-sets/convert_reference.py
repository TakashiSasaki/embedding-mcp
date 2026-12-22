"""Expand this one pinned BF16/F32 GGUF into an all-F32 research control, without rounding."""
import argparse
import struct
from hashlib import file_digest
from pathlib import Path

SOURCE = "68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"
WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def convert(source, target):
    with source.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SOURCE:
            raise ValueError("Unexpected input checkpoint")
        f.seek(0)

        def read(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(read("<Q"))

        def skip(t):
            if t == 8:
                string()
            elif t == 9:
                subtype, n = read("<I"), read("<Q")
                for _ in range(n):
                    skip(subtype)
            else:
                f.seek(WIDTHS[t], 1)

        assert f.read(8) == b"GGUF\x03\x00\x00\x00"
        n_tensors, n_kv = read("<Q"), read("<Q")
        file_type = None
        for _ in range(n_kv):
            key, kind = string(), read("<I")
            if key == b"general.file_type":
                assert kind == 4
                file_type = f.tell()
            skip(kind)
        rows = []
        for _ in range(n_tensors):
            name = string()
            size = 1
            for _ in range(read("<I")):
                size *= read("<Q")
            address = f.tell()
            kind, offset = read("<I"), read("<Q")
            assert kind in (0, 30), (name, kind)
            rows.append((offset, size, kind, address))
        start = (f.tell() + 31) & ~31
        f.seek(0)
        header = bytearray(f.read(start))
        struct.pack_into("<I", header, file_type, 0)
        pos = 0
        for offset, size, kind, address in sorted(rows):
            struct.pack_into("<IQ", header, address, 0, pos)
            pos += (size * 4 + 31) & ~31
        with target.open("xb") as out:
            out.write(header)
            for offset, size, kind, _ in sorted(rows):
                f.seek(start + offset)
                while size:
                    count = min(1 << 20, size)
                    block = f.read(count * (2 if kind == 30 else 4))
                    if kind == 30:
                        floats = bytearray(count * 4)
                        floats[2::4], floats[3::4] = block[::2], block[1::2]
                        block = floats
                    assert len(block) == count * 4
                    out.write(block)
                    size -= count
                out.write(bytes(-out.tell() % 32))
            assert out.tell() == start + pos
    with target.open("rb") as out:
        print(n_tensors, "F32 tensors", file_digest(out, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
