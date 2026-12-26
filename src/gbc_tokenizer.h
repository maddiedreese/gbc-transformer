#ifndef GBC_TOKENIZER_H
#define GBC_TOKENIZER_H

#include <stdint.h>
#include <gb/gb.h>

#define GBC_MAX_PROMPT_TOKENS 32

uint8_t gbc_tokenize_prompt(const char *text, uint16_t *tokens, uint8_t max_tokens) BANKED;

#endif
