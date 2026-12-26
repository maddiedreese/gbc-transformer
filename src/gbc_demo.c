#include <gb/gb.h>
#include <gbdk/console.h>
#include <string.h>

#include "gbc_q8_chunks.h"
#include "gbc_q8_runtime.h"
#include "gbc_tokenizer.h"
#include "gbc_vocab.h"
#include "gbc_demo_ui.h"

void putchar(char c) OLDCALL REENTRANT;

#define PROMPT_MAX 36
#define KEY_ROWS 4
#define KEY_COLS 10
#define NAV_ROWS 5
#define CMD_DELETE 0
#define CMD_ENTER 1
#define OUTPUT_MAX 80


static UINT8 progress_phase = 0;
static UINT8 progress_step = 0;
static UINT8 progress_total = 0;

static void wait_frames(UINT8 frames) {
    while (frames--) wait_vbl_done();
}

static void print_text(const char *text) {
    while (*text) putchar(*text++);
}

static void print_small(UINT8 value) {
    if (value >= 10) {
        putchar('1');
        value -= 10;
    }
    putchar((char)('0' + value));
}

static void clear_line(UINT8 y) {
    gotoxy(0, y);
    print_text("                    ");
}

static void redraw_output(const char *text) {
    UINT8 line = 13;
    UINT8 col = 0;
    for (UINT8 y = 13; y < 17; y++) clear_line(y);
    gotoxy(0, line);
    for (UINT8 i = 0; text[i] && line < 17; i++) {
        if (col == 20) {
            line++;
            col = 0;
            if (line >= 17) break;
            gotoxy(0, line);
        }
        putchar(text[i]);
        col++;
    }
}

void gbc_q8_progress(UINT8 layer, UINT8 stage) {
    gotoxy(0, 10);
    putchar(progress_phase == 1 ? 'P' : 'G');
    putchar(' ');
    print_small((UINT8)(progress_step + 1));
    putchar('/');
    print_small(progress_total);
    print_text(" L");
    if (layer < 5) {
        print_small((UINT8)(layer + 1));
        putchar(' ');
        putchar((stage & 1) ? '*' : '.');
        print_text("        ");
    } else {
        print_text("final      ");
    }
}

void main(void) {
    char prompt[PROMPT_MAX + 1];
    UINT16 prompt_tokens[GBC_MAX_PROMPT_TOKENS];
    UINT8 prompt_len;
    UINT8 n_prompt_tokens;
    UINT8 prefill_total;
    char generated[OUTPUT_MAX + 1];
    UINT8 generated_len;
    char token_text[GBC_VOCAB_MAX_TOKEN_LENGTH + 1];
    gbc_q8_model_t model;
    UINT8 model_ok;

    DISPLAY_ON;
    cls();
    ui_header();
    print_text("\nLoading model...");
    model_ok = gbc_q8_init(&model);
    print_text(model_ok ? "\nModel OK" : "\nModel FAIL");
    wait_frames(60);

    for (;;) {
        ui_prompt(prompt, &prompt_len);

        cls();
        ui_header();
        if (!model_ok) {
            print_text("Model parse FAIL\n\n");
        }

        cls();
        ui_header();
        n_prompt_tokens = gbc_tokenize_prompt(prompt, prompt_tokens, GBC_MAX_PROMPT_TOKENS);
        prefill_total = n_prompt_tokens;
        if (prefill_total > (GBC_Q8_MAX_CONTEXT - 1)) prefill_total = (GBC_Q8_MAX_CONTEXT - 1);
        print_text("\nPrompt tokenized\n");
        if (model_ok) {
            UINT16 token = 1;
            UINT8 pos = 0;
            gbc_q8_reset();

            while (pos < prefill_total) {
                progress_phase = 1;
                progress_step = pos;
                progress_total = prefill_total;
                clear_line(10);
                clear_line(11);
                clear_line(12);
                (void)gbc_q8_forward_argmax(&model, token, pos);
                token = prompt_tokens[pos];
                pos++;
            }

            clear_line(10);
            clear_line(11);
            clear_line(12);
            gotoxy(0, 9);
            print_text("Out:");
            generated_len = 0;
            generated[0] = 0;
            redraw_output(generated);
            while (pos < GBC_Q8_MAX_CONTEXT) {
                progress_phase = 2;
                progress_step = (UINT8)(pos - prefill_total);
                progress_total = (UINT8)(GBC_Q8_MAX_CONTEXT - prefill_total);
                token = gbc_q8_forward_argmax(&model, token, pos);
                {
                    UINT8 token_len = gbc_vocab_copy_token(token, token_text);
                    for (UINT8 i = 0; i < token_len && generated_len < OUTPUT_MAX; i++) {
                        generated[generated_len++] = token_text[i];
                    }
                    generated[generated_len] = 0;
                    redraw_output(generated);
                }
                wait_vbl_done();
                pos++;
            }
        } else {
            print_text("\nNo model.");
        }
        print_text("\n\nSTART: new prompt");
        while (!(ui_wait_start() & J_START)) {
        }
    }
}
