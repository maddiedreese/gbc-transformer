/* Hand-written SM83 inner product used by matmul_q8.
 *
 * SDCC has no multiply instruction to lower to, so the generic path costs a
 * __mullong (or a pair of __mulschar calls) plus a large amount of stack
 * shuffling per multiply-accumulate. This routine does the whole run in
 * registers instead.
 *
 * The weight byte w is int8 and the activation xv is int16. Splitting xv into
 * an unsigned low byte a and a biased high byte c = (xv >> 8) + 128 gives
 *
 *     xv       = 256 * (c - 128) + a
 *     sum w*xv = P1 + ((P2 - 128*W) << 8)
 *
 * with P1 = sum w*a, P2 = sum w*c, W = sum w. Both partial products fit in
 * int16 (|w| <= 128, a,c <= 255 => |w*a| <= 32640), so each one is a plain
 * 8x8 -> 16 shift-add with the multiplier in A and the sign-extended weight
 * in BC. P1/P2 need 24 bits (172 * 32640 = 5614080 < 2^23) and W needs 16
 * (172 * 128 = 22016).
 *
 * Register budget on SM83 is the whole difficulty: A + BC + HL are consumed
 * by the multiply itself, DE walks the weight row, and SP is repurposed to
 * walk the activation pairs so that "pop bc" fetches both bytes in one
 * instruction. Interrupts are disabled while SP is redirected, otherwise an
 * interrupt frame would be pushed over activations that later rows re-read.
 *
 * Implementation only; include mac_asm.h for the declarations. This is a
 * header rather than a .c so that the routine can also be pulled into a
 * standalone unit for testing without adding an object to the ROM build.
 */
#ifndef MAC_ASM_IMPL_H
#define MAC_ASM_IMPL_H

const uint8_t *mac_wp;
const uint8_t *mac_xp;
uint16_t mac_spsave;

/* The per-element scratch lives in HRAM: ldh is a byte shorter and a cycle
 * faster than absolute addressing, and this loop touches it 18 times per
 * multiply-accumulate. Declared from assembly so the linker places it after
 * whatever GBDK has already claimed rather than at a hard-coded address. */
void mac_run(void) __naked {
__asm
    .area _HRAM
_mac_count::    .ds 1
_mac_cc::       .ds 1
_mac_w::        .ds 2
_mac_p1::       .ds 3
_mac_p2::       .ds 3
    .area _CODE

    ld  (_mac_spsave), sp
    di
    ld  a, (_mac_xp)
    ld  l, a
    ld  a, (_mac_xp + 1)
    ld  h, a
    ld  sp, hl
    ld  a, (_mac_wp)
    ld  e, a
    ld  a, (_mac_wp + 1)
    ld  d, a
1$:
    pop bc
    ld  a, b
    ldh (_mac_cc), a
    ld  l, c
    ld  a, (de)
    inc de
    ld  c, a
    rlca
    sbc a, a
    ld  b, a
    ldh a, (_mac_w)
    add a, c
    ldh (_mac_w), a
    ldh a, (_mac_w + 1)
    adc a, b
    ldh (_mac_w + 1), a
    ld  a, l
    ld  hl, #0
    add a, a
    jr  NC, 30$
    add hl, bc
30$:
    add hl, hl
    add a, a
    jr  NC, 31$
    add hl, bc
31$:
    add hl, hl
    add a, a
    jr  NC, 32$
    add hl, bc
32$:
    add hl, hl
    add a, a
    jr  NC, 33$
    add hl, bc
33$:
    add hl, hl
    add a, a
    jr  NC, 34$
    add hl, bc
34$:
    add hl, hl
    add a, a
    jr  NC, 35$
    add hl, bc
35$:
    add hl, hl
    add a, a
    jr  NC, 36$
    add hl, bc
36$:
    add hl, hl
    add a, a
    jr  NC, 37$
    add hl, bc
37$:
    ldh a, (_mac_p1)
    add a, l
    ldh (_mac_p1), a
    ldh a, (_mac_p1 + 1)
    adc a, h
    ldh (_mac_p1 + 1), a
    bit 7, h
    ldh a, (_mac_p1 + 2)
    jr  Z, 48$
    adc a, #0xFF
    jr  49$
48$:
    adc a, #0x00
49$:
    ldh (_mac_p1 + 2), a
    ldh a, (_mac_cc)
    ld  hl, #0
    add a, a
    jr  NC, 50$
    add hl, bc
50$:
    add hl, hl
    add a, a
    jr  NC, 51$
    add hl, bc
51$:
    add hl, hl
    add a, a
    jr  NC, 52$
    add hl, bc
52$:
    add hl, hl
    add a, a
    jr  NC, 53$
    add hl, bc
53$:
    add hl, hl
    add a, a
    jr  NC, 54$
    add hl, bc
54$:
    add hl, hl
    add a, a
    jr  NC, 55$
    add hl, bc
55$:
    add hl, hl
    add a, a
    jr  NC, 56$
    add hl, bc
56$:
    add hl, hl
    add a, a
    jr  NC, 57$
    add hl, bc
57$:
    ldh a, (_mac_p2)
    add a, l
    ldh (_mac_p2), a
    ldh a, (_mac_p2 + 1)
    adc a, h
    ldh (_mac_p2 + 1), a
    bit 7, h
    ldh a, (_mac_p2 + 2)
    jr  Z, 68$
    adc a, #0xFF
    jr  69$
68$:
    adc a, #0x00
69$:
    ldh (_mac_p2 + 2), a
    ld  hl, #_mac_count
    dec (hl)
    jp  NZ, 1$
    ld  hl, #0
    add hl, sp
    ld  a, l
    ld  (_mac_xp), a
    ld  a, h
    ld  (_mac_xp + 1), a
    ld  a, e
    ld  (_mac_wp), a
    ld  a, d
    ld  (_mac_wp + 1), a
    ld  a, (_mac_spsave)
    ld  l, a
    ld  a, (_mac_spsave + 1)
    ld  h, a
    ld  sp, hl
    ei
    ret
__endasm;
}

#endif
