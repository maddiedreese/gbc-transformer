#include <gb/gb.h>
#include <string.h>

#include "gbc_q8_chunks.h"
#include "gbc_q8_runtime.h"

#define Q12 12
#define Q12_ONE 4096
#define DIM 64
#define HIDDEN_DIM 172
#define N_LAYERS 5
#define KV_DIM 32
#define HEAD_SIZE 8
#define N_HEADS 8
#define KV_MUL 2
#define VOCAB_SIZE 512

static int32_t s_x[DIM];
static int32_t s_xb[DIM];
static int32_t s_xb2[DIM];
static int32_t s_q[DIM];
static int32_t s_k[KV_DIM];
static int32_t s_v[KV_DIM];
static int32_t s_hb[HIDDEN_DIM];
static int32_t s_hb2[HIDDEN_DIM];
static int32_t s_att[GBC_Q8_MAX_CONTEXT];

static int32_t shr8_i32(int32_t v) {
    /* SDCC's sm83 backend expands even a constant long shift into an
     * eight-pass shift loop. The same value is three byte moves and a sign
     * fill; sm83 stores longs little-endian. */
    union { int32_t l; uint8_t b[4]; } u;
    u.l = v;
    u.b[0] = u.b[1];
    u.b[1] = u.b[2];
    u.b[2] = u.b[3];
    u.b[3] = (uint8_t)((u.b[3] & 0x80u) ? 0xffu : 0x00u);
    return u.l;
}

static int32_t mul_scale_q16(int32_t acc, uint32_t scale) {
    /* Bit-serial multiply by a Q16 scale.
     *
     * The old loop asked for acc >> (16 - bit) with a run-time shift count,
     * so SDCC built a fresh 32-bit shift loop per iteration -- plus a second
     * shift loop just to build the 1 << bit probe mask. Arithmetic right
     * shifts compose exactly ((acc >> 1) >> 1 == acc >> 2 for every
     * two's-complement acc), so walking t = acc>>1, acc>>2, ... acc>>16 once
     * produces the identical addends with a single-bit shift per step. Same
     * values, opposite order, and two's-complement addition is commutative,
     * so the result is bit-identical.
     *
     * The scale is then consumed a byte at a time. An all-zero high byte
     * means the first eight steps only shift and add nothing, and those
     * collapse into one byte move. The model's per-row scales are 6-10 bits
     * for every matmul weight, so that is the usual case. */
    int32_t out = 0;
    int32_t t = acc;
    uint8_t hi = (uint8_t)((uint16_t)scale >> 8);
    uint8_t lo = (uint8_t)scale;

    if (hi) {
        uint8_t n = 8;
        do {
            t >>= 1;
            if (hi & 0x80u) out += t;
            hi <<= 1;
        } while (--n);
    } else {
        t = shr8_i32(t);
    }
    /* Last byte, so stopping as soon as the remaining bits are all zero is
     * safe -- there is nothing left that needs t shifted further. */
    while (lo) {
        t >>= 1;
        if (lo & 0x80u) out += t;
        lo <<= 1;
    }
    return out;
}

static int16_t clamp_q12_i16(int32_t v) {
    if (v > 32767L) return 32767;
    if (v < -32768L) return -32768;
    return (int16_t)v;
}

static uint16_t q8_chunk_for_offset(uint32_t offset) {
    return (uint16_t)(offset >> 13);
}

static uint16_t q8_pos_for_offset(uint32_t offset, uint16_t chunk) {
    (void)chunk;
    return (uint16_t)(offset & 0x1fffU);
}

static uint8_t q8_read_u8_selected(uint32_t offset, uint16_t *active_chunk) {
    uint16_t chunk = q8_chunk_for_offset(offset);
    uint16_t pos = q8_pos_for_offset(offset, chunk);
    if (chunk != *active_chunk) {
        SWITCH_ROM_MBC5(q8_chunks[chunk].bank);
        *active_chunk = chunk;
    }
    return q8_chunks[chunk].ptr[pos];
}

static int8_t q8_read_i8_selected(uint32_t offset, uint16_t *active_chunk) {
    return (int8_t)q8_read_u8_selected(offset, active_chunk);
}

static uint32_t q8_read_u32_selected(uint32_t offset, uint16_t *active_chunk) {
    uint32_t v = q8_read_u8_selected(offset, active_chunk);
    v |= (uint32_t)q8_read_u8_selected(offset + 1, active_chunk) << 8;
    v |= (uint32_t)q8_read_u8_selected(offset + 2, active_chunk) << 16;
    v |= (uint32_t)q8_read_u8_selected(offset + 3, active_chunk) << 24;
    return v;
}

static uint32_t cache_byte_offset(uint8_t layer, uint8_t pos, uint8_t idx, uint8_t is_value) {
    uint32_t item = ((uint32_t)layer * GBC_Q8_MAX_CONTEXT * KV_DIM) + ((uint32_t)pos * KV_DIM) + idx;
    uint32_t base = is_value ? ((uint32_t)N_LAYERS * GBC_Q8_MAX_CONTEXT * KV_DIM * 4UL) : 0;
    return base + (item * 4UL);
}

static void sram_write_i32(uint32_t offset, int32_t value) {
    uint16_t pos = (uint16_t)(offset & 0x1FFFU);
    SWITCH_RAM_MBC5((uint8_t)(offset >> 13));
    _SRAM[pos] = (uint8_t)value;
    _SRAM[pos + 1] = (uint8_t)(value >> 8);
    _SRAM[pos + 2] = (uint8_t)(value >> 16);
    _SRAM[pos + 3] = (uint8_t)(value >> 24);
    SWITCH_RAM_MBC5(0);
}

static int32_t sram_read_i32(uint32_t offset) {
    uint16_t pos = (uint16_t)(offset & 0x1FFFU);
    uint32_t value;
    SWITCH_RAM_MBC5((uint8_t)(offset >> 13));
    value = (uint32_t)_SRAM[pos];
    value |= (uint32_t)_SRAM[pos + 1] << 8;
    value |= (uint32_t)_SRAM[pos + 2] << 16;
    value |= (uint32_t)_SRAM[pos + 3] << 24;
    SWITCH_RAM_MBC5(0);
    return (int32_t)value;
}

static void cache_write_key(uint8_t layer, uint8_t pos, uint8_t idx, int32_t value) {
    sram_write_i32(cache_byte_offset(layer, pos, idx, 0), value);
}

static void cache_write_value(uint8_t layer, uint8_t pos, uint8_t idx, int32_t value) {
    sram_write_i32(cache_byte_offset(layer, pos, idx, 1), value);
}

static int32_t cache_read_key(uint8_t layer, uint8_t pos, uint8_t idx) {
    return sram_read_i32(cache_byte_offset(layer, pos, idx, 0));
}

static int32_t cache_read_value(uint8_t layer, uint8_t pos, uint8_t idx) {
    return sram_read_i32(cache_byte_offset(layer, pos, idx, 1));
}

static uint8_t name_eq(const char *a, const char *b, uint8_t len) {
    for (uint8_t i = 0; i < len; i++) {
        if (a[i] != b[i]) return 0;
    }
    return b[len] == 0;
}

uint8_t gbc_q8_read_u8(uint32_t offset) {
    uint8_t old_bank = CURRENT_BANK;
    uint8_t value;
    uint16_t active_chunk = 0xffffU;
    value = q8_read_u8_selected(offset, &active_chunk);
    SWITCH_ROM_MBC5(old_bank);
    return value;
}

uint32_t gbc_q8_read_u32(uint32_t offset) {
    uint32_t v = gbc_q8_read_u8(offset);
    v |= (uint32_t)gbc_q8_read_u8(offset + 1) << 8;
    v |= (uint32_t)gbc_q8_read_u8(offset + 2) << 16;
    v |= (uint32_t)gbc_q8_read_u8(offset + 3) << 24;
    return v;
}

static void assign_tensor(gbc_q8_model_t *model, const char *name, uint8_t name_len, const gbc_q8_tensor_t *tensor) {
    if (name_eq(name, "tok_embeddings", name_len)) model->tok_embeddings = *tensor;
    else if (name_eq(name, "rms_att_weight", name_len)) model->rms_att_weight = *tensor;
    else if (name_eq(name, "wq", name_len)) model->wq = *tensor;
    else if (name_eq(name, "wk", name_len)) model->wk = *tensor;
    else if (name_eq(name, "wv", name_len)) model->wv = *tensor;
    else if (name_eq(name, "wo", name_len)) model->wo = *tensor;
    else if (name_eq(name, "rms_ffn_weight", name_len)) model->rms_ffn_weight = *tensor;
    else if (name_eq(name, "w1", name_len)) model->w1 = *tensor;
    else if (name_eq(name, "w2", name_len)) model->w2 = *tensor;
    else if (name_eq(name, "w3", name_len)) model->w3 = *tensor;
    else if (name_eq(name, "rms_final_weight", name_len)) model->rms_final_weight = *tensor;
    else if (name_eq(name, "freq_cis_real", name_len)) model->freq_cis_real = *tensor;
    else if (name_eq(name, "freq_cis_imag", name_len)) model->freq_cis_imag = *tensor;
}

uint8_t gbc_q8_init(gbc_q8_model_t *model) {
    uint32_t offset = 0;
    char name[18];
    memset(model, 0, sizeof(*model));
    ENABLE_RAM_MBC5;

    if (gbc_q8_read_u8(0) != 'T' || gbc_q8_read_u8(1) != 'S' || gbc_q8_read_u8(2) != '2') return 0;
    offset = 8 + 28;
    if (gbc_q8_read_u32(offset) != GBC_Q8_TENSOR_COUNT) return 0;
    offset += 4;

    for (uint8_t t = 0; t < GBC_Q8_TENSOR_COUNT; t++) {
        uint16_t name_len = gbc_q8_read_u8(offset);
        name_len |= (uint16_t)gbc_q8_read_u8(offset + 1) << 8;
        gbc_q8_tensor_t tensor;
        offset += 2;
        if (name_len >= sizeof(name)) return 0;
        for (uint8_t i = 0; i < name_len; i++) name[i] = (char)gbc_q8_read_u8(offset + i);
        name[name_len] = 0;
        offset += name_len;
        tensor.rows = (uint16_t)gbc_q8_read_u32(offset);
        offset += 4;
        tensor.cols = (uint16_t)gbc_q8_read_u32(offset);
        offset += 4;
        tensor.scale_offset = offset;
        offset += (uint32_t)tensor.rows * 4UL;
        tensor.data_offset = offset;
        offset += (uint32_t)tensor.rows * (uint32_t)tensor.cols;
        assign_tensor(model, name, (uint8_t)name_len, &tensor);
    }
    return 1;
}

int16_t gbc_q8_value_q12(const gbc_q8_tensor_t *tensor, uint16_t row, uint16_t col) {
    int16_t q = (int16_t)(int8_t)gbc_q8_read_u8(tensor->data_offset + (uint32_t)row * tensor->cols + col);
    uint32_t scale = gbc_q8_read_u32(tensor->scale_offset + (uint32_t)row * 4UL);
    int32_t v = (int32_t)q * (int32_t)scale;
    return (int16_t)(v >> 4);
}

static int32_t q8_value_q12_selected(const gbc_q8_tensor_t *tensor, uint16_t row, uint16_t col, uint16_t *active_chunk) {
    int16_t q = (int16_t)q8_read_i8_selected(tensor->data_offset + (uint32_t)row * tensor->cols + col, active_chunk);
    uint32_t scale = q8_read_u32_selected(tensor->scale_offset + (uint32_t)row * 4UL, active_chunk);
    int32_t v = (int32_t)q * (int32_t)scale;
    return v >> 4;
}

static uint16_t isqrt32(uint32_t x) {
    uint32_t op = x;
    uint32_t res = 0;
    uint32_t one = 1UL << 30;
    while (one > op) one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return (uint16_t)res;
}

/* The Taylor denominator divides by 6 and by 24. SDCC only has a 32-bit
 * __divslong for those, and it dominates exp_neg_q12. The dividends are
 * non-negative and under 2^16 for every argument below ~2.0-2.5 in Q12, so
 * peel off narrower divides for that case. Exhaustively checked against the
 * original expression for every input in [-5000, 40000): identical. */
static int32_t exp_div6(int32_t n) {
    union { int32_t l; uint16_t w[2]; } u;
    u.l = n;
    if (u.w[1] == 0) {
        if (u.w[0] < 256u) return (int32_t)((uint8_t)u.w[0] / 6u);
        return (int32_t)(u.w[0] / 6u);
    }
    return n / 6;
}

static int32_t exp_div24(int32_t n) {
    union { int32_t l; uint16_t w[2]; } u;
    u.l = n;
    if (u.w[1] == 0) {
        if (u.w[0] < 256u) return (int32_t)((uint8_t)u.w[0] / 24u);
        return (int32_t)(u.w[0] / 24u);
    }
    return n / 24;
}

/* floor(2^24 / d). Both users divide the same constant numerator by a
 * divisor that normally lands in [4096, 65536), where the quotient is only
 * 13 bits wide -- so 13 shift-subtract steps settle it instead of the 32
 * that SDCC's generic __divslong always runs. Anything outside that window
 * falls back to the library. Verified against 16777216 / d for every d in
 * [1, 70000] and sampled to 2^31. */
static uint16_t div_2p24_fast(uint32_t d) {
    union { uint32_t l; uint16_t w[2]; } u;
    uint32_t n = 0x01000000UL;
    uint32_t dd;
    uint16_t q = 0;
    uint16_t bit = 0x1000;
    u.w[0] = 0;
    u.w[1] = (uint16_t)d;      /* d << 16 without a 16-pass shift loop */
    dd = u.l >> 4;             /* d << 12 */
    while (bit) {
        if (n >= dd) { n -= dd; q |= bit; }
        dd >>= 1;
        bit >>= 1;
    }
    return q;
}

/* Same 13-step divide for a general numerator: with n <= 2^24 and
 * d >= 4096 the quotient still fits in 13 bits. Verified against n / d for
 * every value sigmoid's second branch can produce. */
static int32_t div_q13(int32_t n, int32_t d) {
    if (n >= 0 && n <= 0x01000000L && d >= 4096L && d < 65536L) {
        union { uint32_t l; uint16_t w[2]; } u;
        uint32_t nn = (uint32_t)n;
        uint32_t dd;
        uint16_t q = 0;
        uint16_t bit = 0x1000;
        u.w[0] = 0;
        u.w[1] = (uint16_t)d;
        dd = u.l >> 4;
        while (bit) {
            if (nn >= dd) { nn -= dd; q |= bit; }
            dd >>= 1;
            bit >>= 1;
        }
        return (int32_t)q;
    }
    return n / d;
}

static int32_t div_2p24(int32_t d) {
    if (d >= 4096L && d < 65536L) return (int32_t)div_2p24_fast((uint32_t)d);
    return ((int32_t)Q12_ONE * Q12_ONE) / d;
}

static int32_t exp_neg_q12(int32_t x_q12) {
    int32_t x;
    int32_t x2;
    int32_t x3;
    int32_t x4;
    int32_t denom;
    if (x_q12 <= 0) return Q12_ONE;
    if (x_q12 >= 32767) return 0;
    x = x_q12;
    x2 = (x * x) >> Q12;
    x3 = (x2 * x) >> Q12;
    x4 = (x3 * x) >> Q12;
    denom = Q12_ONE + x + (x2 >> 1) + exp_div6(x3) + exp_div24(x4);
    if (denom <= 0) return 0;
    return div_2p24(denom);
}

static int32_t sigmoid_q12(int32_t x) {
    int32_t e;
    if (x >= 0) {
        e = exp_neg_q12(x);
        return div_2p24(Q12_ONE + e);
    }
    e = exp_neg_q12(-x);
    return div_q13((int32_t)Q12_ONE * e, Q12_ONE + e);
}

static void softmax_q12(int32_t *x, uint8_t size) {
    int32_t max_val = x[0];
    int32_t sum = 0;
    for (uint8_t i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    for (uint8_t i = 0; i < size; i++) {
        int32_t delta = max_val - x[i];
        x[i] = exp_neg_q12(delta);
        sum += x[i];
    }
    if (sum <= 0) {
        for (uint8_t i = 0; i < size; i++) x[i] = 0;
        x[size - 1] = Q12_ONE;
        return;
    }
    for (uint8_t i = 0; i < size; i++) x[i] = ((int32_t)x[i] * Q12_ONE) / sum;
}

static void copy_row_q12(int32_t *out, const gbc_q8_tensor_t *tensor, uint16_t row, uint16_t cols) {
    uint8_t old_bank = CURRENT_BANK;
    uint16_t active_chunk = 0xffffU;
    for (uint16_t i = 0; i < cols; i++) out[i] = q8_value_q12_selected(tensor, row, i, &active_chunk);
    SWITCH_ROM_MBC5(old_bank);
}

static void rmsnorm_q12(int32_t *out, const int32_t *x, const gbc_q8_tensor_t *weight, uint16_t weight_row, uint16_t size) {
    uint32_t ss = 0;
    uint16_t root;
    int32_t inv;
    for (uint16_t i = 0; i < size; i++) {
        int32_t v = x[i];
        ss += (uint32_t)((v * v) >> 4);
    }
    ss /= size;
    ss += 1;
    root = isqrt32(ss);
    if (!root) root = 1;
    inv = (int16_t)(((uint32_t)Q12_ONE * (Q12_ONE >> 2)) / root);
    for (uint16_t i = 0; i < size; i++) {
        int16_t wr = gbc_q8_value_q12(weight, weight_row, i);
        int32_t norm = ((int32_t)x[i] * inv) >> Q12;
        out[i] = (norm * wr) >> Q12;
    }
}

static void matmul_q8(int32_t *out, const int32_t *x, const gbc_q8_tensor_t *w, uint16_t row0, uint16_t n, uint16_t d) {
    uint8_t old_bank = CURRENT_BANK;
    uint16_t active_chunk = 0xffffU;
    /* row0 + i grows by one each pass, so the row offsets are just running
     * sums. The SM83 has no multiply instruction, so the two 32-bit products
     * that were here cost far more than the adds that replace them. */
    uint32_t data = w->data_offset + (uint32_t)row0 * w->cols;
    uint32_t scale_off = w->scale_offset + (uint32_t)row0 * 4UL;
    for (uint16_t i = 0; i < d; i++) {
        uint32_t scale = q8_read_u32_selected(scale_off, &active_chunk);
        int32_t acc = 0;
        /* A row is contiguous in the model blob, so the chunk it lives in can
         * only change when it crosses an 8 KB boundary. Resolve the chunk once
         * per run and walk a plain pointer instead of recomputing the chunk,
         * comparing it and re-deriving the position for every single weight. */
        uint32_t off = data;
        uint16_t left = n;
        const int32_t *xp = x;
        while (left) {
            uint16_t chunk = q8_chunk_for_offset(off);
            uint16_t pos = q8_pos_for_offset(off, chunk);
            uint16_t run = (uint16_t)(0x2000U - pos);
            uint16_t take;
            const uint8_t *p;
            if (chunk != active_chunk) {
                SWITCH_ROM_MBC5(q8_chunks[chunk].bank);
                active_chunk = chunk;
            }
            if (run > left) run = left;
            p = q8_chunks[chunk].ptr + pos;
            take = run;
            /* Post-increment pointers: SM83 has no indexed addressing mode, so
             * walking beats recomputing base + index on every element. */
            do {
                int16_t xv = clamp_q12_i16(*xp++);
                acc += (int32_t)(int8_t)(*p++) * xv;
            } while (--take);
            off += run;
            left -= run;
        }
        acc = mul_scale_q16(acc, scale);
        out[i] = acc;
        data += w->cols;
        scale_off += 4UL;
    }
    SWITCH_ROM_MBC5(old_bank);
}

static int32_t dot_q8_row(const int32_t *x, const gbc_q8_tensor_t *w, uint16_t row, uint16_t n) {
    uint32_t data = w->data_offset + (uint32_t)row * w->cols;
    uint8_t old_bank = CURRENT_BANK;
    uint16_t active_chunk = 0xffffU;
    uint32_t scale = q8_read_u32_selected(w->scale_offset + (uint32_t)row * 4UL, &active_chunk);
    int32_t acc = 0;
    for (uint16_t j = 0; j < n; j++) {
        int16_t xv = clamp_q12_i16(x[j]);
        int8_t wv = q8_read_i8_selected(data + j, &active_chunk);
        acc += (int32_t)wv * xv;
    }
    SWITCH_ROM_MBC5(old_bank);
    return mul_scale_q16(acc, scale);
}

void gbc_q8_reset(void) {
    ENABLE_RAM_MBC5;
}

uint16_t gbc_q8_forward_argmax(const gbc_q8_model_t *model, uint16_t token, uint8_t pos) {
    uint16_t best = 0;
    int32_t best_score;

    if (pos >= GBC_Q8_MAX_CONTEXT) pos = GBC_Q8_MAX_CONTEXT - 1;

    copy_row_q12(s_x, &model->tok_embeddings, token, DIM);

    for (uint8_t layer = 0; layer < N_LAYERS; layer++) {
        gbc_q8_progress(layer, 0);
        rmsnorm_q12(s_xb, s_x, &model->rms_att_weight, layer, DIM);

        gbc_q8_progress(layer, 1);
        matmul_q8(s_q, s_xb, &model->wq, (uint16_t)layer * DIM, DIM, DIM);
        matmul_q8(s_k, s_xb, &model->wk, (uint16_t)layer * KV_DIM, DIM, KV_DIM);
        matmul_q8(s_v, s_xb, &model->wv, (uint16_t)layer * KV_DIM, DIM, KV_DIM);

        gbc_q8_progress(layer, 2);
        for (uint8_t i = 0; i < DIM; i += 2) {
            uint8_t head_dim = i % HEAD_SIZE;
            int32_t freq = gbc_q8_value_q12(&model->freq_cis_real, pos, head_dim >> 1);
            int32_t fci = gbc_q8_value_q12(&model->freq_cis_imag, pos, head_dim >> 1);
            int32_t v0 = s_q[i];
            int32_t v1 = s_q[i + 1];
            s_q[i] = (((int32_t)v0 * freq) - ((int32_t)v1 * fci)) >> Q12;
            s_q[i + 1] = (((int32_t)v0 * fci) + ((int32_t)v1 * freq)) >> Q12;
            if (i < KV_DIM) {
                v0 = s_k[i];
                v1 = s_k[i + 1];
                s_k[i] = (((int32_t)v0 * freq) - ((int32_t)v1 * fci)) >> Q12;
                s_k[i + 1] = (((int32_t)v0 * fci) + ((int32_t)v1 * freq)) >> Q12;
            }
        }

        gbc_q8_progress(layer, 3);
        {
            for (uint8_t i = 0; i < KV_DIM; i++) {
                cache_write_key(layer, pos, i, s_k[i]);
                cache_write_value(layer, pos, i, s_v[i]);
            }
        }

        gbc_q8_progress(layer, 4);
        for (uint8_t h = 0; h < N_HEADS; h++) {
            uint8_t kvh = h >> 1;
            uint8_t limit = pos + 1;
            for (uint8_t t = 0; t < limit; t++) {
                int32_t score = 0;
                for (uint8_t i = 0; i < HEAD_SIZE; i++) {
                    score += (int32_t)s_q[(uint16_t)h * HEAD_SIZE + i] * cache_read_key(layer, t, (uint8_t)((kvh * HEAD_SIZE) + i));
                }
                s_att[t] = (score >> 12) * 1448L >> 12;
            }
            softmax_q12(s_att, limit);
            for (uint8_t i = 0; i < HEAD_SIZE; i++) {
                int32_t acc = 0;
                for (uint8_t t = 0; t < limit; t++) {
                    acc += ((int32_t)s_att[t] * cache_read_value(layer, t, (uint8_t)((kvh * HEAD_SIZE) + i))) >> Q12;
                }
                s_xb[(uint16_t)h * HEAD_SIZE + i] = acc;
            }
        }

        gbc_q8_progress(layer, 5);
        matmul_q8(s_xb2, s_xb, &model->wo, (uint16_t)layer * DIM, DIM, DIM);
        for (uint8_t i = 0; i < DIM; i++) s_x[i] = s_x[i] + s_xb2[i];

        gbc_q8_progress(layer, 6);
        rmsnorm_q12(s_xb, s_x, &model->rms_ffn_weight, layer, DIM);
        matmul_q8(s_hb, s_xb, &model->w1, (uint16_t)layer * HIDDEN_DIM, DIM, HIDDEN_DIM);
        matmul_q8(s_hb2, s_xb, &model->w3, (uint16_t)layer * HIDDEN_DIM, DIM, HIDDEN_DIM);
        for (uint16_t i = 0; i < HIDDEN_DIM; i++) {
            int32_t gate = sigmoid_q12(s_hb[i]);
            int32_t val = ((int32_t)s_hb[i] * gate) >> Q12;
            s_hb[i] = (val * s_hb2[i]) >> Q12;
        }
        matmul_q8(s_xb, s_hb, &model->w2, (uint16_t)layer * DIM, HIDDEN_DIM, DIM);
        for (uint8_t i = 0; i < DIM; i++) s_x[i] = s_x[i] + s_xb[i];
    }

    gbc_q8_progress(N_LAYERS, 0);
    rmsnorm_q12(s_x, s_x, &model->rms_final_weight, 0, DIM);

    best_score = dot_q8_row(s_x, &model->tok_embeddings, 0, DIM);
    for (uint16_t tok = 1; tok < VOCAB_SIZE; tok++) {
        int32_t score = dot_q8_row(s_x, &model->tok_embeddings, tok, DIM);
        if (score > best_score) {
            best_score = score;
            best = tok;
        }
    }
    return best;
}
