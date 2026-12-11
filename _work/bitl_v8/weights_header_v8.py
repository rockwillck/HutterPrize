#!/usr/bin/env python3
"""weights_header_v8.py: Generate bit_head_weights.h from N (>=3) NBLB v2 slot files."""
import hashlib
import lzma
import struct
import sys

HEAD = (
    "// Pretrained weights of the upgraded BITLSTM correction head, compiled into\n"
    "// the binary: compact exponent + sign/mantissa slot table for Head::LoadBlob.\n"
    "#ifndef BIT_HEAD_WEIGHTS_H_\n#define BIT_HEAD_WEIGHTS_H_\n\n"
)


def read_blob(path):
    data = open(path, "rb").read()
    assert len(data) >= 24 and data[:4] == b"NBLB", f"{path} is not NBLB"
    ver, cells, nin, inw, n1 = struct.unpack("<I4i", data[4:24])
    assert ver == 2, f"{path} expected ver=2, got {ver}"
    values = cells * inw + cells + 8 * cells * cells + 4 * cells + cells + 1
    assert len(data) == 24 + 2 * values, f"{path} size mismatch {len(data)} vs {24 + 2 * values}"
    return data, (cells, nin, inw, n1), hashlib.sha256(data).hexdigest()


def byte_array(name, data):
    out = ["static const unsigned char %s[%d] = {\n" % (name, len(data))]
    for i in range(0, len(data), 16):
        out.append("  " + ",".join("0x%02x" % b for b in data[i : i + 16]) + ",\n")
    out.append("};\n")
    return out


def compact(blobs, geo):
    C, nin, inw, n1 = geo
    N = [C * inw, C, 4 * C * C, 4 * C * C, 4 * C, C, 1]
    base = [0]
    for n in N[:-1]:
        base.append(base[-1] + n)
    nbyte = (inw + 7) // 8

    def live(k, i, H, cm):
        q, m = divmod(i, C)
        if k == 0:
            return m * inw + q, m < H and ((cm[q >> 3] >> (q & 7)) & 1) == 1
        return i, (q % C) < H and m < H

    vals, Hs, masks, seqs = [], [], [], []
    for data in blobs:
        v = struct.unpack("<%dH" % sum(N), data[24:])
        win, wih, whh = v[0 : N[0]], v[base[2] : base[3]], v[base[3] : base[4]]
        cell = [False] * C
        for r in range(C):
            if any(win[r * inw : (r + 1) * inw]) or v[base[1] + r] or v[base[5] + r]:
                cell[r] = True
        for a in range(4 * C):
            if v[base[4] + a]:
                cell[a % C] = True
            for c in range(C):
                if wih[a * C + c] or whh[a * C + c]:
                    cell[a % C] = True
                    cell[c] = True
        H = max([r + 1 for r in range(C) if cell[r]] or [0])
        cm = bytearray(nbyte)
        for j in range(inw):
            if any(win[r * inw + j] for r in range(H)):
                cm[j >> 3] |= 1 << (j & 7)
        seq = []
        for k in range(7):
            for i in range(N[k]):
                idx, lv = live(k, i, H, cm)
                if lv:
                    seq.append(v[base[k] + idx])
        vals.append(v)
        Hs.append(H)
        masks.append(bytes(cm))
        seqs.append(seq)

    off = [0]
    for s in seqs:
        off.append(off[-1] + len(s))
    allv = [x for s in seqs for x in s]
    n = len(allv)
    W = bytes(((x >> 7) & 0xFF) for x in allv) + bytes((((x >> 8) & 0x80) | (x & 0x7F)) for x in allv)

    fnv = 14695981039346656037
    for s in range(len(blobs)):
        e = off[s]
        dec = [None] * sum(N)
        for k in range(7):
            for i in range(N[k]):
                idx, lv = live(k, i, Hs[s], masks[s])
                u = 0
                if lv:
                    sm = W[n + e]
                    u = ((sm & 0x80) << 24) | (W[e] << 23) | ((sm & 0x7F) << 16)
                    e += 1
                dec[base[k] + idx] = u
        assert e == off[s + 1]
        for a, b in zip(dec, vals[s]):
            assert a == (b << 16)
        for u in dec:
            for b in struct.pack("<I", u):
                fnv = ((fnv ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return W, n, off, Hs, masks, fnv


def main():
    if len(sys.argv) < 4:
        sys.stderr.write("Usage: weights_header_v8.py <slot0.nblb> <slot1.nblb> <slot2.nblb> [slot3.nblb...]\n")
        return 2
    blobs, geo = [], None
    out = [HEAD]
    for k, path in enumerate(sys.argv[1:]):
        data, g, sha = read_blob(path)
        if geo is not None and g != geo:
            raise AssertionError(f"slot {k} geometry {g} != {geo}")
        geo = g
        blobs.append(data)
        out.append(f"// slot {k}: {len(data)} B, NBLB v2, geo={g}, sha256 {sha}\n")

    W, n, off, Hs, masks, fnv = compact(blobs, geo)
    lz = lzma.compress(W, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)
    nslots = len(blobs)
    sys.stderr.write(
        "compact %d slots geo=%s: %d live values (%d B raw, %d B lzma), cells %s, round trip exact, FNV-1a-64=%016x\n"
        % (nslots, geo, n, len(W), len(lz), "/".join(str(h) for h in Hs), fnv)
    )
    out.append("namespace bit_head {\n")
    out += byte_array("kBlobW", W)
    out.append("static constexpr unsigned int kBlobN = %d;\n" % n)
    out.append("static constexpr unsigned int kSlotOff[%d] = {%s};\n" % (nslots, ", ".join(str(o) for o in off[:-1])))
    out.append("static constexpr unsigned char kSlotH[%d] = {%s};\n" % (nslots, ", ".join(str(h) for h in Hs)))
    out.append(
        "static constexpr unsigned char kSlotCols[%d][%d] = {%s};\n"
        % (nslots, len(masks[0]), ", ".join("{" + ",".join("0x%02x" % b for b in cm) + "}" for cm in masks))
    )
    out.append("static constexpr unsigned int kBlobTafelN[%d] = {%s};\n" % (nslots, ", ".join(str(len(b)) for b in blobs)))
    out.append("}\n\n#endif\n")
    sys.stdout.buffer.write("".join(out).encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
