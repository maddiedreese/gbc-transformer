#ifndef GBC_DEMO_UI_H
#define GBC_DEMO_UI_H

#include <gb/gb.h>

void ui_header(void) BANKED;
void ui_prompt(char *prompt, UINT8 *len_out) BANKED;
UINT8 ui_wait_start(void) BANKED;

#endif
