#ifndef MAC_ASM_H
#define MAC_ASM_H

#include <stdint.h>

/* Set before calling mac_run(); mac_wp/mac_xp are advanced past the run. */
extern const uint8_t *mac_wp;   /* int8 weights, one byte per column      */
extern const uint8_t *mac_xp;   /* activation pairs: low byte, biased high */
extern uint8_t mac_count;       /* elements in this run, must be non-zero  */

/* Accumulators. Zero them before a row, combine them after it. */
extern uint8_t mac_p1[3];       /* 24-bit signed, sum of w * low(xv)       */
extern uint8_t mac_p2[3];       /* 24-bit signed, sum of w * biased high   */
extern int16_t mac_w;           /* sum of w                                */

void mac_run(void) __naked;

#endif
