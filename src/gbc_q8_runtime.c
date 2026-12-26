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

static int32_t mul_scale_q16(int32_t acc, uint32_t scale) {
    int32_t out = 0;
    for (uint8_t bit = 0; bit < 16; bit++) {
        if (scale & ((uint32_t)1 << bit)) {
            out += acc >> (16 - bit);
        }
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

/* KV cache layout in cartridge SRAM (unchanged, just named):
 *
 *   keys   [layer][pos][idx] as int32, starting at byte 0
 *   values [layer][pos][idx] as int32, starting at KV_VALUE_BASE
 *
 * The whole cache is 20 KB, so a flat byte offset fits in a uint16 and the
 * 32-bit address arithmetic the old cache_byte_offset() did was pure waste
 * on a CPU with no multiply and 8-bit registers. Better still, one layer's
 * keys (or values) are an aligned 2 KB block, so they can never straddle an
 * 8 KB SRAM bank boundary: the bank and the in-bank address of a block can
 * be resolved once per layer instead of once per int32. */
#define KV_POS_BYTES   ((uint16_t)(KV_DIM * 4))                     /* 128   */
#define KV_LAYER_BYTES ((uint16_t)(GBC_Q8_MAX_CONTEXT * KV_DIM * 4))/* 2048  */
#define KV_VALUE_BASE  ((uint16_t)(N_LAYERS * GBC_Q8_MAX_CONTEXT * KV_DIM * 4)) /* 10240 */

/* Which SRAM bank the MBC5 currently has mapped at 0xA000. Every write to
 * the bank register is a real cartridge access, and the pair that used to
 * bracket each 4-byte access cost more than the payload it guarded. Nothing
 * else in the ROM touches SRAM, so the selected bank can just be remembered
 * and only rewritten when it actually has to change. 0xff means "unknown". */
static uint8_t s_sram_bank = 0xffU;

static void sram_select_bank(uint8_t bank) {
    if (bank != s_sram_bank) {
        SWITCH_RAM_MBC5(bank);
        s_sram_bank = bank;
    }
}

/* Map one layer's key or value block, and return a pointer to its first
 * byte. Callers walk that pointer; the bank stays valid for the whole block. */
static uint8_t *kv_block(uint8_t layer, uint8_t is_value) {
    uint16_t off = (is_value ? KV_VALUE_BASE : 0) + (uint16_t)layer * KV_LAYER_BYTES;
    sram_select_bank((uint8_t)(off >> 13));
    return (uint8_t *)_SRAM + (off & 0x1fffU);
}

static void sram_store_i32(uint8_t *p, int32_t value) {
    /* SM83 is little-endian and the cache is stored LSB-first, so the same
     * four bytes can be copied out directly instead of being shifted out of
     * a 32-bit register one byte at a time. */
    union { int32_t i; uint8_t b[4]; } u;
    u.i = value;
    p[0] = u.b[0];
    p[1] = u.b[1];
    p[2] = u.b[2];
    p[3] = u.b[3];
}

static int32_t sram_load_i32(const uint8_t *p) {
    union { int32_t i; uint8_t b[4]; } u;
    u.b[0] = p[0];
    u.b[1] = p[1];
    u.b[2] = p[2];
    u.b[3] = p[3];
    return u.i;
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
    denom = Q12_ONE + x + (x2 >> 1) + (x3 / 6) + (x4 / 24);
    if (denom <= 0) return 0;
    return ((int32_t)Q12_ONE * Q12_ONE) / denom;
}

static int32_t sigmoid_q12(int32_t x) {
    int32_t e;
    if (x >= 0) {
        e = exp_neg_q12(x);
        return ((int32_t)Q12_ONE * Q12_ONE) / (Q12_ONE + e);
    }
    e = exp_neg_q12(-x);
    return ((int32_t)Q12_ONE * e) / (Q12_ONE + e);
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
    s_sram_bank = 0xffU;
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
            /* Keys and values live in different SRAM banks, so the old
             * interleaved store alternated banks 64 times per layer. Two
             * runs of stores to disjoint addresses: same bytes, two bank
             * selects instead of sixty-four. */
            uint8_t *kp = kv_block(layer, 0) + (uint16_t)pos * KV_POS_BYTES;
            for (uint8_t i = 0; i < KV_DIM; i++) {
                sram_store_i32(kp, s_k[i]);
                kp += 4;
            }
            {
                uint8_t *vp = kv_block(layer, 1) + (uint16_t)pos * KV_POS_BYTES;
                for (uint8_t i = 0; i < KV_DIM; i++) {
                    sram_store_i32(vp, s_v[i]);
                    vp += 4;
                }
            }
        }

        gbc_q8_progress(layer, 4);
        {
            /* The bank holding this layer's keys and the bank holding its
             * values are both fixed for the whole layer, and the addresses
             * inside them are a fixed stride apart, so the attention loops
             * walk pointers instead of rebuilding a 32-bit byte offset and
             * re-deriving a bank for every single int32 they touch. */
            uint16_t key_base = (uint16_t)(kv_block(layer, 0) - (uint8_t *)_SRAM);
            uint8_t key_bank = s_sram_bank;
            uint16_t val_base = (uint16_t)(kv_block(layer, 1) - (uint8_t *)_SRAM);
            uint8_t val_bank = s_sram_bank;
            uint8_t limit = pos + 1;
            for (uint8_t h = 0; h < N_HEADS; h++) {
                uint16_t head_off = (uint16_t)(h >> 1) * (HEAD_SIZE * 4);
                const int32_t *qp = s_q + (uint16_t)h * HEAD_SIZE;
                sram_select_bank(key_bank);
                for (uint8_t t = 0; t < limit; t++) {
                    const uint8_t *p = (const uint8_t *)_SRAM + key_base + head_off
                                     + (uint16_t)t * KV_POS_BYTES;
                    int32_t score = 0;
                    for (uint8_t i = 0; i < HEAD_SIZE; i++) {
                        score += (int32_t)qp[i] * sram_load_i32(p);
                        p += 4;
                    }
                    s_att[t] = (score >> 12) * 1448L >> 12;
                }
                softmax_q12(s_att, limit);
                sram_select_bank(val_bank);
                for (uint8_t i = 0; i < HEAD_SIZE; i++) {
                    const uint8_t *p = (const uint8_t *)_SRAM + val_base + head_off
                                     + (uint16_t)i * 4;
                    int32_t acc = 0;
                    for (uint8_t t = 0; t < limit; t++) {
                        acc += ((int32_t)s_att[t] * sram_load_i32(p)) >> Q12;
                        p += KV_POS_BYTES;
                    }
                    s_xb[(uint16_t)h * HEAD_SIZE + i] = acc;
                }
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
