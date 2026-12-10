//! Indexed SplitMix64 sequence used by the CPU and CUDA excitation sources.

const SPLITMIX64_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

pub(crate) fn splitmix64_at(state: u64, draw_index: u64) -> u64 {
    let offset = SPLITMIX64_GAMMA.wrapping_mul(draw_index.wrapping_add(1));
    let mut value = state.wrapping_add(offset);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

pub(crate) fn splitmix64_advance(state: u64, draw_count: u64) -> u64 {
    state.wrapping_add(SPLITMIX64_GAMMA.wrapping_mul(draw_count))
}
