/* Prompt entry UI, banked out of bank 0.
 *
 * Bank 0 holds 15872 usable bytes and the ROM already uses 15802 of them on
 * main, so there are 62 bytes spare. That is not enough headroom to change the
 * runtime at all. This module holds the on screen keyboard, which is the
 * natural thing to evict: it runs once, to completion, before the model is
 * ever invoked, so a banked call here cannot disturb the ROM bank state the
 * matmul depends on. The runtime itself cannot be banked for the opposite
 * reason, since it is the code that issues the bank switches.
 */
#pragma bank 255

#include <gb/gb.h>
#include <gbdk/console.h>
#include <string.h>

#include "gbc_demo_ui.h"

void putchar(char c) OLDCALL REENTRANT;

#define PROMPT_MAX 36
#define KEY_ROWS 4
#define KEY_COLS 10
#define NAV_ROWS 5
#define CMD_DELETE 0
#define CMD_ENTER 1

static const char keys[KEY_ROWS][KEY_COLS + 1] = {
    "abcdefghij",
    "klmnopqrst",
    "uvwxyz .,-",
    "0123456789",
};

static void ui_text(const char *text) {
    while (*text) putchar(*text++);
}

static UINT8 wait_key_edge(void) {
    static UINT8 last = 0;
    UINT8 keys_now;
    UINT8 edge;
    do {
        keys_now = joypad();
        edge = keys_now & (UINT8)~last;
        last = keys_now;
        wait_vbl_done();
    } while (!edge);
    return edge;
}

void ui_header(void) BANKED {
    gotoxy(0, 1);
    ui_text("TINYSTORIES Q8  GBC");
    gotoxy(0, 2);
    ui_text("--------------------");
}

static void draw_prompt(const char *prompt, UINT8 len) {
    gotoxy(0, 4);
    ui_text("Prompt:             ");
    gotoxy(0, 5);
    ui_text("                    ");
    gotoxy(0, 6);
    ui_text("                    ");
    gotoxy(0, 5);
    for (UINT8 i = 0; i < len; i++) {
        if (i == 20) gotoxy(0, 6);
        putchar(prompt[i]);
    }
}

static void draw_keyboard(UINT8 cx, UINT8 cy) {
    gotoxy(0, 8);
    ui_text("Key: ");
    if (cy < KEY_ROWS) {
        putchar(keys[cy][cx]);
        ui_text("              ");
    } else if (cx == CMD_DELETE) {
        ui_text("delete        ");
    } else {
        ui_text("enter         ");
    }
    for (UINT8 y = 0; y < KEY_ROWS; y++) {
        gotoxy(0, (UINT8)(10 + y));
        for (UINT8 x = 0; x < KEY_COLS; x++) {
            char key = keys[y][x];
            if (x == cx && y == cy && key >= 'a' && key <= 'z') {
                key = (char)(key - 32);
            }
            putchar(key);
            putchar(' ');
        }
    }
    gotoxy(0, 15);
    if (cy == KEY_ROWS && cx == CMD_DELETE) {
        ui_text("DELETE    enter    ");
    } else if (cy == KEY_ROWS) {
        ui_text("delete    ENTER    ");
    } else {
        ui_text("delete    enter    ");
    }
    gotoxy(0, 16);
    ui_text("A select B delete  ");
}

void ui_prompt(char *prompt, UINT8 *len_out) BANKED {
    UINT8 cx = 0;
    UINT8 cy = 0;
    UINT8 len = 0;
    prompt[0] = 0;

    for (;;) {
        cls();
        ui_header();
        draw_prompt(prompt, len);
        draw_keyboard(cx, cy);

        UINT8 key = wait_key_edge();
        if ((key & J_LEFT) && cx > 0) cx--;
        if ((key & J_RIGHT) && ((cy < KEY_ROWS && cx + 1 < KEY_COLS) || (cy == KEY_ROWS && cx < CMD_ENTER))) cx++;
        if ((key & J_UP) && cy > 0) cy--;
        if ((key & J_DOWN) && cy + 1 < NAV_ROWS) {
            cy++;
            if (cy == KEY_ROWS && cx > CMD_ENTER) cx = CMD_ENTER;
        }
        if ((key & J_A) && cy < KEY_ROWS && len < PROMPT_MAX) {
            prompt[len++] = keys[cy][cx];
            prompt[len] = 0;
        } else if ((key & J_A) && cy == KEY_ROWS && cx == CMD_DELETE && len > 0) {
            prompt[--len] = 0;
        } else if ((key & J_A) && cy == KEY_ROWS && cx == CMD_ENTER) {
            if (len == 0) {
                strcpy(prompt, "once upon a time there was a");
                len = (UINT8)strlen(prompt);
            }
            *len_out = len;
            return;
        }
        if ((key & J_B) && len > 0) {
            prompt[--len] = 0;
        }
    }
}


/* main() waits for START between generations; it lives in bank 0 and the
 * edge detector is here, so expose it. */
UINT8 ui_wait_start(void) BANKED { return wait_key_edge(); }
