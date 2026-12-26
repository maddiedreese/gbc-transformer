/* Banked out of bank 0.
 *
 * Bank 0 holds 15872 usable bytes and the ROM was already using 15802 of them,
 * so there were 62 bytes spare before this branch. The pointer-walk change in
 * this PR adds 289 bytes to gbc_q8_runtime, which pushes _CODE/_HOME past
 * 0x3FFF and into the switchable window at 0x4000. That window is where the
 * runtime pages the model, so code landing there would be swapped out from
 * under itself.
 *
 * The tokenizer is the natural thing to evict: it runs once, before any
 * inference, and it performs no ROM bank switching of its own. The runtime
 * cannot be banked for the opposite reason, since it is the code that issues
 * the switches.
 */
#pragma bank 255

#include <string.h>

#include "gbc_tokenizer.h"
#include "gbc_vocab.h"

uint8_t gbc_tokenize_prompt(const char *text, uint16_t *tokens, uint8_t max_tokens) BANKED {
    uint8_t n_tokens = 0;
    char merge[16];
    char left[8];
    char right[8];

    for (uint8_t i = 0; text[i] && n_tokens < max_tokens; i++) {
        int16_t id = gbc_vocab_lookup(&text[i], 1);
        if (id >= 0) tokens[n_tokens++] = (uint16_t)id;
    }

    for (;;) {
        int16_t best_score = -32768;
        int16_t best_id = -1;
        int8_t best_idx = -1;

        for (uint8_t i = 0; i + 1 < n_tokens; i++) {
            uint8_t len1 = gbc_vocab_copy_token(tokens[i], left);
            uint8_t len2 = gbc_vocab_copy_token(tokens[i + 1], right);
            int16_t id;
            if ((uint8_t)(len1 + len2) >= sizeof(merge)) continue;
            memcpy(merge, left, len1);
            memcpy(merge + len1, right, len2);
            merge[len1 + len2] = 0;
            id = gbc_vocab_lookup(merge, (uint8_t)(len1 + len2));
            if (id >= 0) {
                int16_t score = gbc_vocab_token_score((uint16_t)id);
                if (score > best_score) {
                    best_score = score;
                    best_id = id;
                    best_idx = (int8_t)i;
                }
            }
        }

        if (best_idx < 0) break;
        tokens[(uint8_t)best_idx] = (uint16_t)best_id;
        for (uint8_t j = (uint8_t)best_idx + 1; j + 1 < n_tokens; j++) {
            tokens[j] = tokens[j + 1];
        }
        n_tokens--;
    }

    return n_tokens;
}
