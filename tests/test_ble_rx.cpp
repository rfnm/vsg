// K-S8 BLE mode validation: the vsg BLE beacon waveform must decode on the on-air-proven ismmon
// BLE LE 1M receiver (tests/ble_rx = read-only copies from the rfnm/webgui repo, daemon/ismmon/src, validated
// against real captures 2026-07-09). Three layers:
//   1. bit-chain cross-checks: vsg CRC-24 / whitening / K-S8 assembler vs the ismmon
//      implementations, byte-exact, across all advertising channels;
//   2. end-to-end demod: generator IQ -> FM discriminator -> sync -> de-whiten -> CRC -> parse,
//      asserting AA, CRC pass, AdvA and the local name on ch 37/38/39, at an integer-sps rate
//      AND a fractional-sps rate (the K-R10 Farrow path);
//   3. the ring/period loop contract: gap = true zeros, second period bit-identical.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include "vsg.h"
#include "vsg_modes.h"
#include "ble_rx/ble.h"
#include "ble_rx/gfsk_rx.h"

static int g_fail;
static int g_pass;

#define CHECK(cond, ...) do { \
	if(cond) { \
		g_pass++; \
	} else { \
		g_fail++; \
		printf("FAIL %s:%d: ", __FILE__, __LINE__); \
		printf(__VA_ARGS__); \
		printf("\n"); \
	} \
} while(0)

// ------------------------------------------------------------------ 1. bit-chain cross-checks

static void test_bitchain_vs_ismmon(void) {
	// a representative PDU: ADV_NONCONN_IND header + AdvA + Flags + name-ish payload
	std::vector<uint8_t> pdu = { 0x42, 0x0B, 0x4E, 0x46, 0x52, 0xEE, 0xFF, 0xC0, 0x02, 0x01, 0x06, 0x00, 0x11 };

	// CRC-24: vsg reflected-domain register vs the ismmon Galois form (same on-air bits)
	uint32_t crc_ref = ismmon::ble_crc24(ismmon::bytes_to_bits(pdu.data(), pdu.size()), ismmon::BLE_ADV_CRC_INIT);
	uint32_t crc_vsg = vsg_crc_bits(pdu.data(), (uint32_t)pdu.size() * 8, VSG_CRC24_BLE_POLY, VSG_CRC24_BLE_INIT_ADV, 0);
	CHECK(crc_vsg == crc_ref, "crc24 vsg 0x%06X != ismmon 0x%06X", crc_vsg, crc_ref);

	// whitening sequence equality on every whitening-relevant channel index
	for(int ch = 0; ch < 40; ch++) {
		uint8_t z[16];
		memset(z, 0, sizeof(z));
		vsg_whiten_ble(z, 128, (uint32_t)ch);
		ismmon::bits zb(128, 0);
		ismmon::ble_whiten(zb, ch);
		std::vector<uint8_t> ib = ismmon::bits_to_bytes(zb);
		CHECK(memcmp(z, ib.data(), 16) == 0, "whitening sequence mismatch ch %d", ch);
	}

	// K-S8 assembler vs ismmon ble_build_adv_stream, all three advertising channels
	for(int ch : { 37, 38, 39 }) {
		uint8_t pkt[64];
		uint32_t nbits = vsg_packet_ble(pdu.data(), (uint32_t)pdu.size(), VSG_BLE_ADV_AA, (uint32_t)ch, VSG_BLE_CRC_INIT_ADV, pkt);
		ismmon::bits st = ismmon::ble_build_adv_stream(pdu, ch);
		std::vector<uint8_t> sb = ismmon::bits_to_bytes(st);
		CHECK(nbits == st.size() && nbits == (8 + pdu.size()) * 8, "packet_ble bit count %u ch %d", nbits, ch);
		CHECK(memcmp(pkt, sb.data(), sb.size()) == 0, "packet_ble bytes != ble_build_adv_stream ch %d", ch);
	}
}

// ------------------------------------------------------------------ 2. end-to-end demod

static void run_case(double fs, int ch, const char *name, uint32_t interval_ms) {
	struct vsg_gen g;
	memset(&g, 0, sizeof(g));
	CHECK(vsg_gen_setup_ble(&g, fs, (uint32_t)ch, name, interval_ms, 23170) == 0, "setup fs=%.0f ch=%d", fs, ch);

	struct vsg_ring_spec rs;
	CHECK(vsg_gen_ring_spec(&g, fs, 1u << 26, &rs) == 0, "ring_spec fs=%.0f ch=%d", fs, ch);
	uint32_t period = (uint32_t)llrint((double)interval_ms * 1e-3 * fs);
	CHECK(rs.exact == 1 && rs.warmup == 0 && rs.period == period && rs.len > 0 && rs.len < period,
	      "ring contract fs=%.0f ch=%d (len %u period %u want %u exact %d)", fs, ch, rs.len, rs.period, period, rs.exact);

	// render two full periods from reset: burst + gap, twice
	size_t n2 = (size_t)period * 2;
	int16_t *buf = (int16_t *)malloc(n2 * 4);
	CHECK(buf != NULL, "alloc fs=%.0f ch=%d", fs, ch);
	if(!buf) {
		vsg_gen_free(&g);
		return;
	}
	vsg_gen_run(&g, buf, (uint32_t)n2);

	// 3. loop contract: gap is true zeros, period 2 bit-identical to period 1
	int gap_zero = 1;
	for(size_t i = rs.len; i < period; i++) {
		if(buf[2 * i] || buf[2 * i + 1]) {
			gap_zero = 0;
			break;
		}
	}
	CHECK(gap_zero, "gap not true zeros fs=%.0f ch=%d", fs, ch);
	CHECK(memcmp(buf, buf + (size_t)period * 2, (size_t)period * 4) == 0, "period repeat not bit-exact fs=%.0f ch=%d", fs, ch);

	// split-call continuity: a twin generator run in odd-sized chunks matches
	{
		struct vsg_gen g2;
		memset(&g2, 0, sizeof(g2));
		CHECK(vsg_gen_setup_ble(&g2, fs, (uint32_t)ch, name, interval_ms, 23170) == 0, "twin setup fs=%.0f ch=%d", fs, ch);
		uint32_t nchk = rs.len + 2000;
		int16_t *b2 = (int16_t *)malloc((size_t)nchk * 4);
		uint32_t done = 0;
		uint32_t step = 1;
		while(done < nchk) {
			uint32_t take = step;
			step = (step * 7 + 3) % 900 + 1;
			if(take > nchk - done) {
				take = nchk - done;
			}
			vsg_gen_run(&g2, b2 + (size_t)done * 2, take);
			done += take;
		}
		CHECK(memcmp(buf, b2, (size_t)nchk * 4) == 0, "split-call continuity fs=%.0f ch=%d", fs, ch);
		free(b2);
		vsg_gen_free(&g2);
	}

	// demodulate the burst through the proven receiver path
	std::vector<ismmon::cf> iq(rs.len);
	for(uint32_t i = 0; i < rs.len; i++) {
		iq[i] = ismmon::cf((float)buf[2 * i] / 32768.0f, (float)buf[2 * i + 1] / 32768.0f);
	}
	ismmon::ble_packet pkt;
	bool found = ismmon::demod_ble_burst(iq.data(), iq.size(), ch, fs / 1e6, pkt);
	CHECK(found, "sync not found fs=%.0f ch=%d (corr %.3f)", fs, ch, pkt.sync_corr);
	CHECK(pkt.crc_ok, "CRC failed fs=%.0f ch=%d (rx %06X calc %06X)", fs, ch, pkt.crc_rx, pkt.crc_calc);
	CHECK(pkt.aa == VSG_BLE_ADV_AA, "AA mismatch fs=%.0f ch=%d", fs, ch);
	if(pkt.crc_ok) {
		CHECK(pkt.adv.pdu_type == 2 && pkt.adv.tx_add, "PDU type/TxAdd fs=%.0f ch=%d (type %d)", fs, ch, pkt.adv.pdu_type);
		uint8_t adva[6];
		vsg_ble_adva(name, adva);
		CHECK(pkt.adv.has_adva && memcmp(pkt.adv.adva, adva, 6) == 0, "AdvA mismatch fs=%.0f ch=%d (got %s)", fs, ch, ismmon::ble_adva_string(pkt.adv.adva).c_str());
		CHECK(pkt.adv.has_flags && pkt.adv.flags == 0x06, "Flags AD fs=%.0f ch=%d (0x%02X)", fs, ch, pkt.adv.flags);
		CHECK(pkt.adv.name == name, "name mismatch fs=%.0f ch=%d ('%s' != '%s')", fs, ch, pkt.adv.name.c_str(), name);
		CHECK(fabs(pkt.cfo_hz) < 3000.0, "CFO too large fs=%.0f ch=%d (%.0f Hz)", fs, ch, pkt.cfo_hz);
	}
	free(buf);
	vsg_gen_free(&g);
}

int main(void) {
	vsg_init();
	printf("vsg BLE mode vs ismmon receiver\n");

	test_bitchain_vs_ismmon();

	for(int ch : { 37, 38, 39 }) {
		run_case(8e6, ch, "RFNM VSG", 20);		// integer samples/symbol (direct render)
		run_case(7.68e6, ch, "RFNM VSG", 20);		// fractional samples/symbol (K-R10 Farrow)
	}
	run_case(8e6, 37, "ABCDEFGHIJKLMNOPQRST", 20);		// max-length name
	run_case(7.68e6, 39, "x", 25);				// 1-char name, odd interval

	printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
	return g_fail ? 1 : 0;
}
