CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -std=c99
LDFLAGS ?= -lm
GBDK_HOME ?= tools/vendor/gbdk-4.5.0
LCC ?= $(GBDK_HOME)/bin/lcc
EZGB_DAT ?= tools/vendor/ezflash-junior/ezgb.dat

.PHONY: all run-fp32 run-fp32-greedy run-q8 run-gbc-sim gbc-rom sd-card fetch-assets fetch-ezflash quantize clean

all: build/tinystories_fp32 build/tinystories_q8 build/TINYSTORY.GB

build:
	mkdir -p build

build/tinystories_fp32: src/tinystories_fp32.c | build
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

build/tinystories_q8: src/tinystories_q8.c | build
	$(CC) $(CFLAGS) $< -o $@

build/gbc_model/gbc_q8_index.c build/gbc_model/gbc_q8_chunks.h: build/stories260K.q8 tools/make_gbdk_model_chunks.py | build
	python3 tools/make_gbdk_model_chunks.py build/stories260K.q8 build/gbc_model

build/gbc_vocab/gbc_vocab.c build/gbc_vocab/gbc_vocab.h: tok512.bin tools/make_gbdk_vocab.py | build
	python3 tools/make_gbdk_vocab.py tok512.bin build/gbc_vocab

build/TINYSTORY.GB: src/gbc_demo.c src/gbc_demo_ui.c src/gbc_q8_runtime.c src/gbc_q8_runtime.h src/gbc_vocab_runtime.c src/gbc_tokenizer.c src/gbc_tokenizer.h build/gbc_model/gbc_q8_index.c build/gbc_model/gbc_q8_chunks.h build/gbc_vocab/gbc_vocab.c build/gbc_vocab/gbc_vocab.h | build
	rm -rf build/gbc_obj
	mkdir -p build/gbc_obj
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/main.rel src/gbc_demo.c
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/gbc_demo_ui.rel src/gbc_demo_ui.c
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/gbc_q8_runtime.rel src/gbc_q8_runtime.c
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/gbc_vocab_runtime.rel src/gbc_vocab_runtime.c
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/gbc_tokenizer.rel src/gbc_tokenizer.c
	for f in build/gbc_model/*.c build/gbc_vocab/*.c; do b=$$(basename "$$f" .c); $(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -Ibuild/gbc_model -Ibuild/gbc_vocab -c -o build/gbc_obj/$$b.rel "$$f"; done
	$(LCC) -msm83:gb -Wl-yt0x1B -Wl-j -Wm-ya4 -Wm-yn"TINYSTORY" -autobank -Wb-ext=.rel -o $@ build/gbc_obj/*.rel

run-fp32: build/tinystories_fp32
	./build/tinystories_fp32 stories260K.bin tok512.bin "Once upon a time there was a" 32

run-fp32-greedy: build/tinystories_fp32
	./build/tinystories_fp32 stories260K.bin tok512.bin "Once upon a time there was a" 32 greedy

run-q8: build/tinystories_q8 build/stories260K.q8
	./build/tinystories_q8 build/stories260K.q8 tok512.bin "Once upon a time there was a" 32

run-gbc-sim: build/stories260K.q8
	python3 tools/simulate_gbc_runtime.py build/stories260K.q8 tok512.bin "once upon a time there was a"

gbc-rom: build/TINYSTORY.GB

sd-card: build/TINYSTORY.GB build/stories260K.q8
	@test -f "$(EZGB_DAT)" || (echo "Missing $(EZGB_DAT). Run: make fetch-ezflash" >&2; exit 1)
	rm -rf /Volumes/bootfs/*
	mkdir -p /Volumes/bootfs/GBC-TINYSTORIES
	cp "$(EZGB_DAT)" /Volumes/bootfs/ezgb.dat
	cp build/TINYSTORY.GB /Volumes/bootfs/TINYSTORY.GB
	cp build/TINYSTORY.GB /Volumes/bootfs/GBC-TINYSTORIES/TINYSTORY.GB
	cp FLASHCART_README.txt /Volumes/bootfs/README.txt
	cp build/stories260K.q8 tok512.bin stories260K.bin README.md docs/phase0.md /Volumes/bootfs/GBC-TINYSTORIES/
	sync

fetch-assets:
	sh tools/fetch_assets.sh

fetch-ezflash:
	sh tools/fetch_ezflash_jr_kernel.sh

quantize:
	python3 tools/quantize_model.py stories260K.bin build/stories260K.q8

build/stories260K.q8: stories260K.bin tools/quantize_model.py | build
	python3 tools/quantize_model.py stories260K.bin $@

clean:
	rm -rf build
