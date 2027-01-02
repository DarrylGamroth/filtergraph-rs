use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
#[expect(
    unsafe_code,
    reason = "capture supplies device addresses for the readback spans"
)]
pub fn pack_group_readback(warps: &[[u64; 2]], mut packed: DisjointSlice<u32>) {
    // One descriptor per warp. A short final block must not read a
    // descriptor for a warp beyond the packed allocation.
    let index = thread::index_1d();
    let word = index.get();
    let Some(output) = packed.get_mut(index) else {
        return;
    };
    let [source, count] = warps[word / 32];
    let lane = word % 32;
    if lane < count as usize {
        // SAFETY: Each descriptor retains a readable device span of count
        // words, ordered before this kernel and disjoint from packed.
        *output = unsafe { (source as *const u32).add(lane).read() };
    }
}

// All blocks have finished updating the status before this ordered launch.
#[launch_contract(domain = 1, block = (1, 1, 1))]
#[kernel]
pub fn publish_frame_status(status: &[u32], mut host: DisjointSlice<u32>) {
    if let Some(word) = host.get_mut(thread::index_1d()) {
        *word = status[0];
    }
}
