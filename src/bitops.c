// Bit-domain kernels (group S) + RNG: plain scalar C, ~ns per bit is plenty (spec §3).
#include <string.h>
#include "vsg_internal.h"

// ------------------------------------------------------------------ xoshiro128++

static inline uint32_t vsg_rotl32(uint32_t x, int k) {
	return (x << k) | (x >> (32 - k));
}

void vsg_rng_seed(struct vsg_rng *r, uint64_t seed) {
	// splitmix64 expansion so any seed (including 0) yields a good state
	for(int i = 0; i < 4; i += 2) {
		seed += 0x9E3779B97F4A7C15ull;
		uint64_t z = seed;
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
		z ^= z >> 31;
		r->s[i] = (uint32_t)z;
		r->s[i + 1] = (uint32_t)(z >> 32);
	}
}

uint32_t vsg_rng_u32(struct vsg_rng *r) {
	uint32_t result = vsg_rotl32(r->s[0] + r->s[3], 7) + r->s[0];
	uint32_t t = r->s[1] << 9;
	r->s[2] ^= r->s[0];
	r->s[3] ^= r->s[1];
	r->s[1] ^= r->s[2];
	r->s[0] ^= r->s[3];
	r->s[2] ^= t;
	r->s[3] = vsg_rotl32(r->s[3], 11);
	return result;
}

// ------------------------------------------------------------------ K-S1 pn_lfsr

void vsg_lfsr_init(struct vsg_lfsr *st, uint32_t order, uint32_t taps, uint32_t seed) {
	// For x^N + x^k + 1 the recurrence is a[n+N] = a[n+k] ^ a[n]; with state bit j holding a[n+j]
	// the feedback mask is (1 << k) | 1.
	if(taps == 0) {
		if(order == 7) {
			taps = 0x41;		// x^7 + x^6 + 1
		} else if(order == 9) {
			taps = 0x21;		// x^9 + x^5 + 1 (ITU PN9)
		} else if(order == 15) {
			taps = 0x4001;		// x^15 + x^14 + 1 (ITU PN15)
		}
	}
	st->order = order;
	st->taps = taps;
	uint32_t mask = (order >= 32) ? 0xFFFFFFFFu : ((1u << order) - 1);
	st->state = seed & mask;
	if(st->state == 0) {
		st->state = mask;
	}
}

void vsg_pn_gen(struct vsg_lfsr *st, uint8_t *bits_packed, uint32_t nbits) {
	uint32_t state = st->state;
	uint32_t taps = st->taps;
	uint32_t msb = st->order - 1;
	uint32_t nbytes = (nbits + 7) / 8;
	for(uint32_t b = 0; b < nbytes; b++) {
		uint32_t out = 0;
		uint32_t cnt = (b == nbytes - 1 && (nbits & 7)) ? (nbits & 7) : 8;
		for(uint32_t j = 0; j < cnt; j++) {
			out |= (state & 1) << j;
			uint32_t fb = __builtin_parity(state & taps);
			state = (state >> 1) | (fb << msb);
		}
		bits_packed[b] = (uint8_t)out;
	}
	st->state = state;
}

// ------------------------------------------------------------------ K-S3 crc_gen

uint32_t vsg_crc_bits(const uint8_t *bits_packed, uint32_t nbits, uint32_t poly_reflected, uint32_t init, uint32_t xorout) {
	uint32_t crc = init;
	for(uint32_t i = 0; i < nbits; i++) {
		uint32_t bit = (bits_packed[i / 8] >> (i & 7)) & 1;
		crc ^= bit;
		crc = (crc & 1) ? (crc >> 1) ^ poly_reflected : (crc >> 1);
	}
	return crc ^ xorout;
}

// ------------------------------------------------------------------ K-S4 whiten_ble / K-S5 scramble_11

// BLE whitening (Vol 6 Part B 3.2, Figure 3.5): x^7 + x^4 + 1, register bit i = spec position i.
// Init: position 0 = 1, positions 1..6 = channel index MSB..LSB (ch 37 -> 0x53). Output = position
// 6; feedback re-enters position 0 and toggles position 4. Byte-exact with the on-air-proven
// ismmon receiver (the earlier 0x40|channel init here was self-consistent but NOT spec-conformant
// — wrong channel bit order in the preset — and never interoperated with real BLE gear).
void vsg_whiten_ble(uint8_t *bits_packed, uint32_t nbits, uint32_t channel_index) {
	uint32_t lfsr = 1;
	for(uint32_t j = 0; j < 6; j++) {
		lfsr |= ((channel_index >> (5 - j)) & 1) << (j + 1);
	}
	for(uint32_t i = 0; i < nbits; i++) {
		uint32_t b = (lfsr >> 6) & 1;
		bits_packed[i / 8] ^= (uint8_t)(b << (i & 7));
		lfsr = ((lfsr << 1) ^ (b ? 0x11 : 0)) & 0x7F;
	}
}

// 802.11 frame-synchronous scrambler: s(x) = x^7 + x^4 + 1, Fibonacci, 7-bit init.
// Self-inverse: applying twice with the same init restores the data.
void vsg_scramble_11(uint8_t *bits_packed, uint32_t nbits, uint32_t init7) {
	uint32_t s = init7 & 0x7F;
	for(uint32_t i = 0; i < nbits; i++) {
		uint32_t fb = ((s >> 6) ^ (s >> 3)) & 1;
		bits_packed[i / 8] ^= (uint8_t)(fb << (i & 7));
		s = ((s << 1) | fb) & 0x7F;
	}
}

// ------------------------------------------------------------------ K-S8 packet_ble

// Full on-air LE 1M bit string: preamble | AA (LE bytes) | whitened(PDU + CRC-24). Everything
// transmits LSB-first per byte, so the packed LSB-first bit stream IS the byte sequence and the
// assembly is byte copies. CRC over the PDU only, init given in the spec/UI convention
// (0x555555 advertising) and reflected here for the K-S3 reflected-domain register; the returned
// CRC's bits already transmit LSB-first (bytes crc, crc>>8, crc>>16). Whitening covers PDU + CRC.
// Byte-exact with ismmon ble_build_adv_stream (validated against real captures).
uint32_t vsg_packet_ble(const uint8_t *pdu, uint32_t pdu_len, uint32_t aa, uint32_t channel_index, uint32_t crc_init, uint8_t *bits_out) {
	uint32_t init_r = 0;
	for(uint32_t i = 0; i < 24; i++) {
		init_r |= ((crc_init >> i) & 1) << (23 - i);
	}
	uint32_t crc = vsg_crc_bits(pdu, pdu_len * 8, VSG_CRC24_BLE_POLY, init_r, 0);
	bits_out[0] = (aa & 1) ? 0x55 : 0xAA;	// LE 1M preamble alternates against AA bit 0
	bits_out[1] = (uint8_t)aa;
	bits_out[2] = (uint8_t)(aa >> 8);
	bits_out[3] = (uint8_t)(aa >> 16);
	bits_out[4] = (uint8_t)(aa >> 24);
	memcpy(bits_out + 5, pdu, pdu_len);
	bits_out[5 + pdu_len] = (uint8_t)crc;
	bits_out[6 + pdu_len] = (uint8_t)(crc >> 8);
	bits_out[7 + pdu_len] = (uint8_t)(crc >> 16);
	vsg_whiten_ble(bits_out + 5, (pdu_len + 3) * 8, channel_index);
	return (8 + pdu_len) * 8;
}

// Stable static-random AdvA for the BLE beacon mode: C0:FF:EE:xx:xx:xx with the low 24 bits an
// FNV-1a hash of the local name (deterministic per name; 0xC0 top bits = 0b11 as a static random
// address requires, advertised with TxAdd = 1). adva[] is on-air LSB-first byte order (adva[0]
// transmits first, adva[5] = 0xC0 is the display MSB).
void vsg_ble_adva(const char *name, uint8_t adva[6]) {
	uint32_t h = 2166136261u;
	for(const char *p = name; *p; p++) {
		h = (h ^ (uint8_t)*p) * 16777619u;
	}
	adva[0] = (uint8_t)h;
	adva[1] = (uint8_t)(h >> 8);
	adva[2] = (uint8_t)(h >> 16);
	adva[3] = 0xEE;
	adva[4] = 0xFF;
	adva[5] = 0xC0;
}

// ------------------------------------------------------------------ K-S6 convenc_k7

uint32_t vsg_convenc_k7(const uint8_t *bits_in, uint32_t nbits, int rate, uint8_t *bits_out) {
	static const uint32_t g0 = 0133;	// octal, K = 7
	static const uint32_t g1 = 0171;
	// puncture patterns over the g0,g1 output pairs (1 = keep), 802.11-standard
	static const uint8_t punc23[4] = { 1, 1, 1, 0 };
	static const uint8_t punc34[6] = { 1, 1, 1, 0, 0, 1 };

	uint32_t sr = 0;
	uint32_t outpos = 0;
	uint32_t pair = 0;
	for(uint32_t i = 0; i < nbits; i++) {
		uint32_t b = (bits_in[i / 8] >> (i & 7)) & 1;
		sr = ((sr << 1) | b) & 0x7F;
		uint32_t o0 = __builtin_parity(sr & g0);
		uint32_t o1 = __builtin_parity(sr & g1);
		uint32_t keep0 = 1;
		uint32_t keep1 = 1;
		if(rate == 1) {
			keep0 = punc23[(pair * 2) % 4];
			keep1 = punc23[(pair * 2 + 1) % 4];
		} else if(rate == 2) {
			keep0 = punc34[(pair * 2) % 6];
			keep1 = punc34[(pair * 2 + 1) % 6];
		}
		if(keep0) {
			if((outpos & 7) == 0) {
				bits_out[outpos / 8] = 0;
			}
			bits_out[outpos / 8] |= (uint8_t)(o0 << (outpos & 7));
			outpos++;
		}
		if(keep1) {
			if((outpos & 7) == 0) {
				bits_out[outpos / 8] = 0;
			}
			bits_out[outpos / 8] |= (uint8_t)(o1 << (outpos & 7));
			outpos++;
		}
		pair++;
	}
	return outpos;
}

// ------------------------------------------------------------------ K-S7 interleave_11

// Two-permutation formula (802.11-2016 17.3.5.7): k -> i -> j for one OFDM symbol of ncbps coded
// bits, nbpsc bits per subcarrier. Output bit j comes from input bit table[j].
int vsg_interleave11_table(uint32_t ncbps, uint32_t nbpsc, uint16_t *table) {
	if(ncbps == 0 || ncbps > 65535 || nbpsc == 0) {
		return -1;
	}
	uint32_t s = (nbpsc / 2 > 1) ? nbpsc / 2 : 1;
	for(uint32_t k = 0; k < ncbps; k++) {
		uint32_t i = (ncbps / 16) * (k % 16) + (k / 16);
		uint32_t j = s * (i / s) + (i + ncbps - (16 * i) / ncbps) % s;
		table[j] = (uint16_t)k;
	}
	return 0;
}

void vsg_interleave_bits(const uint8_t *bits_in, uint8_t *bits_out, const uint16_t *table, uint32_t nbits) {
	for(uint32_t j = 0; j < nbits; j++) {
		uint32_t k = table[j];
		uint32_t b = (bits_in[k / 8] >> (k & 7)) & 1;
		if((j & 7) == 0) {
			bits_out[j / 8] = 0;
		}
		bits_out[j / 8] |= (uint8_t)(b << (j & 7));
	}
}

// ------------------------------------------------------------------ K-S2 map_bits

void vsg_map_bits(const struct vsg_modtable *t, const uint8_t *bits_packed, uint64_t bit_offset, uint32_t nsym, struct vsg_mapstate *st, int16_t *syms) {
	uint32_t bps = t->bps;
	uint32_t mask = t->npoints - 1;
	uint32_t prev = st ? st->prev : 0;

	// 64-bit sliding bit window: one refill amortizes over 64/bps symbols instead of a byte
	// load per bit (the OFDM grid fill and digmod symbol chain are map-bound at high bps)
	uint64_t bitpos = bit_offset;
	uint64_t win = 0;
	uint32_t have = 0;
	const uint32_t *iq32 = (const uint32_t *)t->iq;	// I,Q pair as one 32-bit store

	for(uint32_t s = 0; s < nsym; s++) {
		if(have < bps) {
			// refill: read the byte containing bitpos and up to 7 following bytes
			uint64_t byte = bitpos >> 3;
			uint32_t skew = (uint32_t)(bitpos & 7);
			uint64_t chunk = 0;
			memcpy(&chunk, bits_packed + byte, 8);	// caller pads bit buffers by >= 8 bytes
			win = chunk >> skew;
			have = 64 - skew;
		}
		uint32_t idx = (uint32_t)win & mask;
		win >>= bps;
		have -= bps;
		bitpos += bps;
		if(t->diff_add) {
			idx = (prev + idx) & mask;
			prev = idx;
		}
		((uint32_t *)syms)[s] = iq32[idx];
	}
	if(st) {
		st->prev = prev;
	}
}
