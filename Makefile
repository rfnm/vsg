# vsg — VSG signal-generation kernels for the RFNM Blue Lime daughterboard (i.MX8MP /
# Cortex-A53, aarch64/NEON only).
#
# make            cross-build (lib + tests + bench, static binaries)
# make test       run the full suite under qemu-aarch64 (functional NEON check off-board)
# make deploy     copy target binaries into ROOTFS (an NFS-exported board rootfs on this host)
# make bench      run tests + bench on the board (TARGET=<ip>) over ssh, pinned to BENCH_CPU

# Local overrides (untracked): e.g. SYSROOT for build/vsgd.
-include Makefile.local

CROSS   ?= aarch64-linux-gnu-
TARGET  ?=            # board IP/hostname, e.g. TARGET=192.168.1.50 (root login, default pw "rfnm")
TARGET_PW ?= rfnm
ROOTFS  ?=            # host path of the board rootfs for `make deploy` (NFS-boot workflow)
BENCH_CPU ?= 2

CFLAGS  := -O3 -std=c11 -D_GNU_SOURCE -g -Wall -Wextra -Iinclude -mcpu=cortex-a53

SRCS := src/lut.c src/firdes.c src/kernels.c src/bitops.c src/constbuild.c src/txpb.c \
	src/fft.c src/dfft.c src/fircc.c src/noise.c src/pnoise.c src/farrow.c src/ofdm.c src/multitone.c src/arb.c src/sweep.c src/modes.c src/sigmf.c
OBJS := $(patsubst src/%.c,build/%.o,$(SRCS))

SSH := sshpass -p $(TARGET_PW) ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 root@$(TARGET)

all: build/libvsg.a build/test_vsg build/bench_vsg build/bench_mc build/bench_gen

build:
	mkdir -p build

build/%.o: src/%.c src/vsg_internal.h include/vsg.h | build
	$(CROSS)gcc $(CFLAGS) -c $< -o $@

build/libvsg.a: $(OBJS)
	$(CROSS)ar rcs $@ $^

build/test_vsg: tests/test_vsg.c tests/ref.c tests/ref.h daemon/boardconf.h build/libvsg.a
	$(CROSS)gcc $(CFLAGS) -static tests/test_vsg.c tests/ref.c build/libvsg.a -lm -o $@

# BLE end-to-end validation: vsg BLE mode IQ -> the on-air-proven ismmon LE 1M demodulator
# (tests/ble_rx = read-only copies from the rfnm/webgui repo, daemon/ismmon/src - see provenance headers).
build/test_ble: tests/test_ble_rx.cpp tests/ble_rx/ble.cpp tests/ble_rx/ble.h tests/ble_rx/gfsk_rx.cpp tests/ble_rx/gfsk_rx.h tests/ble_rx/dsp.h build/libvsg.a
	$(CROSS)g++ -O2 -std=c++17 -g -Wall -Wextra -Iinclude -mcpu=cortex-a53 -static \
		tests/test_ble_rx.cpp tests/ble_rx/ble.cpp tests/ble_rx/gfsk_rx.cpp build/libvsg.a -lm -o $@

# TX QEC one-shot math (daemon/qecmath.h): proven off-board before it judges hardware
build/test_qec: tests/test_qec.cpp daemon/qecmath.h build/libvsg.a
	$(CROSS)g++ -O2 -std=c++17 -g -Wall -Wextra -Iinclude -mcpu=cortex-a53 -static \
		tests/test_qec.cpp build/libvsg.a -lpthread -lm -o $@

build/bench_vsg: bench/bench_vsg.c build/libvsg.a
	$(CROSS)gcc $(CFLAGS) -static $< build/libvsg.a -lm -o $@

build/bench_mc: bench/bench_mc.c build/libvsg.a
	$(CROSS)gcc $(CFLAGS) -static $< build/libvsg.a -lpthread -lm -o $@

build/bench_gen: bench/bench_gen.c include/vsg_modes.h build/libvsg.a
	$(CROSS)gcc $(CFLAGS) -static $< build/libvsg.a -lm -o $@

test: all build/test_ble build/test_qec
	qemu-aarch64 ./build/test_vsg
	qemu-aarch64 ./build/test_ble
	qemu-aarch64 ./build/test_qec

# vsgd: THE deployable daemon, cross-compiled like everything else (never on-target).
# Links librfnm's build-imx8mp cross build STATICALLY (deploy-together: rebuild vsgd on any
# librfnm change); transitive deps (usb/spdlog/fmt) resolve from the board sysroot, READ-ONLY.
SYSROOT ?= $(RFNM_SYSROOT)
LIBRFNM ?= $(abspath $(CURDIR)/../librfnm)
COMMON ?= $(abspath $(CURDIR)/../apps/common)
build/vsgd: all daemon/vsgd.cpp daemon/boardconf.h $(COMMON)/rfnm_json.h
	@test -n "$(SYSROOT)" || { echo "set SYSROOT (or RFNM_SYSROOT / Makefile.local) to the board rootfs used as sysroot"; exit 1; }
	$(CROSS)g++ --sysroot=$(SYSROOT) -O3 -std=c++17 -g -Wall -Iinclude -I$(LIBRFNM)/include -I$(COMMON) \
		daemon/vsgd.cpp build/libvsg.a $(LIBRFNM)/build-imx8mp/librfnm.a \
		-L$(SYSROOT)/usr/local/lib -L$(SYSROOT)/usr/lib/aarch64-linux-gnu \
		-Wl,-rpath-link,$(SYSROOT)/usr/lib/aarch64-linux-gnu -Wl,-rpath-link,$(SYSROOT)/lib/aarch64-linux-gnu \
		-lusb-1.0 -lspdlog -lfmt -lpthread -lm -o build/vsgd
	@file build/vsgd | grep -q 'ARM aarch64' && echo vsgd cross build OK
vsgd-cross: build/vsgd   # old alias

# golden-vector regression: renders every generator and compares spectral descriptors against
# tests/golden_ref.h. Run "make golden-gen" to regenerate references after an INTENDED change.
ci: test golden
golden: all
	$(CROSS)gcc $(CFLAGS) tests/golden.c build/libvsg.a -lm -static -o build/golden
	qemu-aarch64 ./build/golden
golden-gen: all
	$(CROSS)gcc $(CFLAGS) tests/golden.c build/libvsg.a -lm -static -o build/golden
	qemu-aarch64 ./build/golden --gen > tests/golden_ref.h
	@echo regenerated tests/golden_ref.h

deploy: all
	@test -n "$(ROOTFS)" || { echo "set ROOTFS=<host path of the board rootfs>"; exit 1; }
	mkdir -p $(ROOTFS)/root/vsg
	cp build/test_vsg build/bench_vsg build/bench_mc build/bench_gen $(ROOTFS)/root/vsg/
	sync

bench: deploy
	@test -n "$(TARGET)" || { echo "set TARGET=<board ip/hostname>"; exit 1; }
	$(SSH) 'taskset -c $(BENCH_CPU) /root/vsg/test_vsg && taskset -c $(BENCH_CPU) /root/vsg/bench_vsg'

# vsgd install: cross-built binary (static librfnm — no bundled .so needed anymore) into
# BOTH rootfs trees with its systemd unit. Restart the unit on-board afterwards (START,
# never enable); NFS may 203/EXEC once right after the copy — it self-heals.
# stage vsgd + its unit into every rootfs tree listed in VSGD_TREES (space-separated host
# paths of NFS-exported board rootfs trees; empty = build only)
VSGD_TREES ?= $(ROOTFS)
vsgd: build/vsgd
	@for R in $(VSGD_TREES); do \
		[ -d $$R ] || { echo "skip $$R (not a directory)"; continue; }; \
		mkdir -p $$R/rfnm/vsg/bin; \
		cp build/vsgd $$R/rfnm/vsg/bin/vsgd; \
		cp daemon/rfnm-vsg.service $$R/etc/systemd/system/; \
		echo "staged vsgd -> $$R"; \
	done
	sync

clean:
	rm -rf build

.PHONY: all test deploy bench clean
