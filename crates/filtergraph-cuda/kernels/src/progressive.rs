//! Progressive readout uses the same lane assignments and halving tree as the
//! default Julia CUDA readout. All 256 threads participate in every barrier.
use cuda_device::float::{add_rn_f32, fma_rn_f32};
use cuda_device::{SharedArray, thread};

#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes block-shared storage through raw pointers"
)]
#[inline(always)]
fn reduce(mut value: f32, lanes: usize) -> f32 {
    let lane = thread::threadIdx_x() as usize;
    static mut SUM: SharedArray<f32, 256> = SharedArray::UNINIT;
    // SAFETY: Both callers launch exactly 256 lanes. Each initializes its
    // own entry. At each barrier the two halves are disjoint, and the next
    // iteration reads only values written before the preceding barrier.
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUM) };
    unsafe { sums.add(lane).write(value) };
    let mut stride = lanes / 2;
    while stride != 0 {
        thread::sync_threads();
        if lane < stride {
            value = add_rn_f32(value, unsafe { sums.add(lane + stride).read() });
            unsafe { sums.add(lane).write(value) };
        }
        stride /= 2;
    }
    value
}

#[inline(always)]
pub(crate) fn dot(count: usize, pair: impl Fn(usize) -> (f32, f32)) -> f32 {
    let lane = thread::threadIdx_x() as usize;
    let mut sum = 0.0;
    if lane < 128 {
        let mut i = lane;
        while i < count {
            let (a, b) = pair(i);
            sum = fma_rn_f32(a, b, sum);
            i += 128;
        }
    }
    reduce(sum, 128)
}

#[inline(always)]
pub(crate) fn sum(count: usize, sample: impl Fn(usize) -> f32) -> f32 {
    let mut i = thread::threadIdx_x() as usize;
    let mut sum = 0.0;
    while i < count {
        sum = add_rn_f32(sum, sample(i));
        i += 256;
    }
    reduce(sum, 256)
}
