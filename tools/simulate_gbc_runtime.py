#!/usr/bin/env python3
"""Desktop simulator for the GBC fixed-point TinyStories runtime.

This intentionally mirrors src/gbc_q8_runtime.c instead of the higher-quality
desktop Q8 runner. It is a quick sanity check for the exact compromises made to
fit the Game Boy target: Q12 activations, 16-token context, row-wise INT8
weights, 32-bit matmul scaling, integer softmax approximation, and greedy
argmax sampling.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path


Q12 = 12
Q12_ONE = 4096
DIM = 64
HIDDEN_DIM = 172
N_LAYERS = 5
KV_DIM = 32
HEAD_SIZE = 8
N_HEADS = 8
KV_MUL = 2
VOCAB_SIZE = 512
MAX_CONTEXT = 16


@dataclass
class Tensor:
    rows: int
    cols: int
    scales: list[int]
    data: bytes


def clamp_i16(v: int) -> int:
    return max(-2147483648, min(2147483647, v))


SDCC_INT16 = False


def to_i16_trunc(v: int) -> int:
    v &= 0xFFFF
    if v >= 0x8000:
        v -= 0x10000
    return v


def sat_i16(v: int) -> int:
    if v > 32767:
        return 32767
    if v < -32768:
        return -32768
    return v


def trunc_shift(v: int, bits: int) -> int:
    if v >= 0:
        return v >> bits
    return -((-v) >> bits)


def load_q8(path: Path) -> dict[str, Tensor]:
    data = path.read_bytes()
    if data[:7] != b"TS260Q8":
        raise ValueError("bad q8 model")
    off = 8 + 28
    tensor_count = struct.unpack_from("<I", data, off)[0]
    off += 4
    tensors = {}
    for _ in range(tensor_count):
        name_len = struct.unpack_from("<H", data, off)[0]
        off += 2
        name = data[off : off + name_len].decode()
        off += name_len
        rows, cols = struct.unpack_from("<II", data, off)
        off += 8
        scales = list(struct.unpack_from(f"<{rows}I", data, off))
        off += rows * 4
        blob = data[off : off + rows * cols]
        off += rows * cols
        tensors[name] = Tensor(rows, cols, scales, blob)
    return tensors


def load_tokenizer(path: Path):
    data = path.read_bytes()
    off = 0
    max_len = struct.unpack_from("<i", data, off)[0]
    off += 4
    vocab = []
    scores = []
    for _ in range(VOCAB_SIZE):
        score = struct.unpack_from("<f", data, off)[0]
        off += 4
        length = struct.unpack_from("<i", data, off)[0]
        off += 4
        token = data[off : off + length].decode("utf-8", "replace")
        off += length
        vocab.append(token)
        scores.append(int(score))
    return vocab, scores, max_len


def q8_value_q12(t: Tensor, row: int, col: int) -> int:
    q = struct.unpack("b", t.data[row * t.cols + col : row * t.cols + col + 1])[0]
    return trunc_shift(q * t.scales[row], 4)


def copy_row(t: Tensor, row: int, cols: int) -> list[int]:
    return [q8_value_q12(t, row, i) for i in range(cols)]


def isqrt32(x: int) -> int:
    return int(x**0.5)


def exp_neg_q12(x_q12: int) -> int:
    if x_q12 <= 0:
        return Q12_ONE
    if x_q12 >= 32767:
        return 0
    x = x_q12
    x2 = trunc_shift(x * x, Q12)
    x3 = trunc_shift(x2 * x, Q12)
    x4 = trunc_shift(x3 * x, Q12)
    denom = Q12_ONE + x + (x2 >> 1) + int(x3 / 6) + int(x4 / 24)
    if denom <= 0:
        return 0
    return int((Q12_ONE * Q12_ONE) / denom)


def sigmoid_q12(x: int) -> int:
    if x >= 0:
        e = exp_neg_q12(x)
        return int((Q12_ONE * Q12_ONE) / (Q12_ONE + e))
    e = exp_neg_q12(-x)
    return int((Q12_ONE * e) / (Q12_ONE + e))


def softmax_q12(vals: list[int]) -> list[int]:
    max_val = max(vals)
    out = [exp_neg_q12(max_val - v) for v in vals]
    total = sum(out)
    if total <= 0:
        return [0] * (len(vals) - 1) + [Q12_ONE]
    return [int(v * Q12_ONE / total) for v in out]


def rmsnorm(x: list[int], weight: Tensor, weight_row: int, size: int) -> list[int]:
    ss = sum((v * v) >> 4 for v in x[:size])
    ss = ss // size + 1
    root = max(1, isqrt32(ss))
    inv = int((Q12_ONE * (Q12_ONE >> 2)) / root)
    out = []
    for i in range(size):
        wr = q8_value_q12(weight, weight_row, i)
        norm = trunc_shift(x[i] * inv, Q12)
        out.append(clamp_i16(trunc_shift(norm * wr, Q12)))
    return out


def matmul(x: list[int], w: Tensor, row0: int, n: int, d: int) -> list[int]:
    out = []
    for i in range(d):
        row = row0 + i
        base = row * w.cols
        acc = 0
        for j in range(n):
            q = struct.unpack("b", w.data[base + j : base + j + 1])[0]
            if SDCC_INT16:
                xv = sat_i16(x[j])
                acc += to_i16_trunc(q * xv)
            else:
                acc += q * x[j]
        acc = mul_scale_q16(acc, w.scales[row])
        out.append(clamp_i16(acc))
    return out


def dot_row(x: list[int], w: Tensor, row: int, n: int) -> int:
    base = row * w.cols
    acc = 0
    for j in range(n):
        q = struct.unpack("b", w.data[base + j : base + j + 1])[0]
        if SDCC_INT16:
            xv = sat_i16(x[j])
            acc += to_i16_trunc(q * xv)
        else:
            acc += q * x[j]
    return mul_scale_q16(acc, w.scales[row])


def mul_scale_q16(acc: int, scale: int) -> int:
    out = 0
    for bit in range(16):
        if scale & (1 << bit):
            if bit < 16:
                out += acc >> (16 - bit)
    return out


class Runtime:
    def __init__(self, tensors: dict[str, Tensor]):
        self.t = tensors
        self.k_cache = [[[0] * KV_DIM for _ in range(MAX_CONTEXT)] for _ in range(N_LAYERS)]
        self.v_cache = [[[0] * KV_DIM for _ in range(MAX_CONTEXT)] for _ in range(N_LAYERS)]

    def reset(self):
        for l in range(N_LAYERS):
            for p in range(MAX_CONTEXT):
                self.k_cache[l][p] = [0] * KV_DIM
                self.v_cache[l][p] = [0] * KV_DIM

    def forward_argmax(self, token: int, pos: int) -> int:
        pos = min(pos, MAX_CONTEXT - 1)
        x = copy_row(self.t["tok_embeddings"], token, DIM)

        for layer in range(N_LAYERS):
            xb = rmsnorm(x, self.t["rms_att_weight"], layer, DIM)
            q = matmul(xb, self.t["wq"], layer * DIM, DIM, DIM)
            k = matmul(xb, self.t["wk"], layer * KV_DIM, DIM, KV_DIM)
            v = matmul(xb, self.t["wv"], layer * KV_DIM, DIM, KV_DIM)

            for i in range(0, DIM, 2):
                head_dim = i % HEAD_SIZE
                freq = q8_value_q12(self.t["freq_cis_real"], pos, head_dim >> 1)
                fci = q8_value_q12(self.t["freq_cis_imag"], pos, head_dim >> 1)
                v0, v1 = q[i], q[i + 1]
                q[i] = clamp_i16(trunc_shift(v0 * freq - v1 * fci, Q12))
                q[i + 1] = clamp_i16(trunc_shift(v0 * fci + v1 * freq, Q12))
                if i < KV_DIM:
                    v0, v1 = k[i], k[i + 1]
                    k[i] = clamp_i16(trunc_shift(v0 * freq - v1 * fci, Q12))
                    k[i + 1] = clamp_i16(trunc_shift(v0 * fci + v1 * freq, Q12))

            self.k_cache[layer][pos] = k[:]
            self.v_cache[layer][pos] = v[:]

            xb = [0] * DIM
            for h in range(N_HEADS):
                kvh = h >> 1
                limit = pos + 1
                att = []
                for tt in range(limit):
                    score = 0
                    for i in range(HEAD_SIZE):
                        score += q[h * HEAD_SIZE + i] * self.k_cache[layer][tt][kvh * HEAD_SIZE + i]
                    att.append(clamp_i16(trunc_shift(trunc_shift(score, 12) * 1448, 12)))
                att = softmax_q12(att)
                for i in range(HEAD_SIZE):
                    acc = 0
                    for tt in range(limit):
                        acc += trunc_shift(att[tt] * self.v_cache[layer][tt][kvh * HEAD_SIZE + i], Q12)
                    xb[h * HEAD_SIZE + i] = clamp_i16(acc)

            xb2 = matmul(xb, self.t["wo"], layer * DIM, DIM, DIM)
            x = [clamp_i16(a + b) for a, b in zip(x, xb2)]
            xb = rmsnorm(x, self.t["rms_ffn_weight"], layer, DIM)
            hb = matmul(xb, self.t["w1"], layer * HIDDEN_DIM, DIM, HIDDEN_DIM)
            hb2 = matmul(xb, self.t["w3"], layer * HIDDEN_DIM, DIM, HIDDEN_DIM)
            for i in range(HIDDEN_DIM):
                gate = sigmoid_q12(hb[i])
                val = trunc_shift(hb[i] * gate, Q12)
                hb[i] = clamp_i16(trunc_shift(val * hb2[i], Q12))
            xb = matmul(hb, self.t["w2"], layer * DIM, HIDDEN_DIM, DIM)
            x = [clamp_i16(a + b) for a, b in zip(x, xb)]

        x = rmsnorm(x, self.t["rms_final_weight"], 0, DIM)
        scores = [dot_row(x, self.t["tok_embeddings"], tok, DIM) for tok in range(VOCAB_SIZE)]
        return max(range(VOCAB_SIZE), key=lambda i: scores[i])


def tokenize(text: str, vocab: list[str], scores: list[int], max_tokens: int) -> list[int]:
    lookup = {s: i for i, s in enumerate(vocab)}
    tokens = [lookup[ch] for ch in text if ch in lookup][:max_tokens]
    while True:
        best_score = -32768
        best_id = -1
        best_idx = -1
        for i in range(len(tokens) - 1):
            merge = vocab[tokens[i]] + vocab[tokens[i + 1]]
            idx = lookup.get(merge)
            if idx is not None and scores[idx] > best_score:
                best_score = scores[idx]
                best_id = idx
                best_idx = i
        if best_idx < 0:
            break
        tokens[best_idx] = best_id
        del tokens[best_idx + 1]
    return tokens


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("q8_model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("prompt", nargs="?", default="once upon a time there was a")
    parser.add_argument("--sdcc-int16", action="store_true",
                        help="Mimic SDCC's 16-bit int promotion in matmul/dot_row")
    args = parser.parse_args()

    global SDCC_INT16
    SDCC_INT16 = args.sdcc_int16

    tensors = load_q8(args.q8_model)
    vocab, scores, _ = load_tokenizer(args.tokenizer)
    prompt_tokens = tokenize(args.prompt, vocab, scores, 32)
    rt = Runtime(tensors)
    rt.reset()
    token = 1
    pos = 0
    for ptok in prompt_tokens[: MAX_CONTEXT - 1]:
        _ = rt.forward_argmax(token, pos)
        token = ptok
        pos += 1

    out = []
    while pos < MAX_CONTEXT:
        token = rt.forward_argmax(token, pos)
        out.append(vocab[token])
        pos += 1

    print("prompt_tokens:", prompt_tokens)
    print("output:", "".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
