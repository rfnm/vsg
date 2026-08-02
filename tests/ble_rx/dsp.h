// PROVENANCE: copied verbatim from the rfnm/webgui repo, daemon/ismmon/src/dsp.h (keep in sync) (the on-air-proven ismmon
// BLE receiver) for the vsg BLE-mode validation test. READ-ONLY here: fix upstream and re-copy.
// ismmon: the one shared numeric type - complex float baseband sample. The channelizer and
// GFSK receiver pass these around. (Detection FFT lives in the reused spectrum engine, not here.)
#pragma once

#include <complex>

namespace ismmon {

typedef std::complex<float> cf;

} // namespace ismmon
