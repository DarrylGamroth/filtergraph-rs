//! Bridge between resident FP32 slices and cuTile's borrowed tensor API.
use crate::{
    Error,
    driver::{DeviceBuffer, Stream},
};
use cutile::{prelude::*, tile_kernel::CompileOptions};

#[forbid(unsafe_code)]
#[cutile::module]
mod kernels {
    use cutile::core::*;

    // Each load supplies four successive inputs per logical lane. Neither
    // the worker-warp count nor padding may change the reduction tree.

    #[cutile::entry()]
    pub fn feedback128(
        y: &mut Tensor<f32, { [1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1, -1] }>,
    ) {
        let row = get_tile_block_id().0;
        let weights = w.partition(shape![1, 128]);
        let input = x.partition(shape![1, 128]);
        let mut acc: Tile<f64, { [1, 32] }> = constant(0.0f64, shape![1, 32]);
        for k in 0i32..num_tiles(&weights, 1i32) {
            let aa = weights.load([row, k]);
            let vv = input.load([0i32, k]);
            let zero: Tile<i32, { [] }> = scalar_to_tile(0i32);
            let sub0: Tile<i32, { [] }> = scalar_to_tile(0i32);
            let a0: Tile<f32, { [1, 32] }> = extract(aa, [zero, sub0]);
            let aw0: Tile<f64, { [1, 32] }> = convert_tile(a0);
            let v0: Tile<f32, { [1, 32] }> = extract(vv, [zero, sub0]);
            let vw0: Tile<f64, { [1, 32] }> = convert_tile(v0);
            acc = fma(aw0, vw0, acc, rounding::NearestEven, ftz::Disabled);
            let sub1: Tile<i32, { [] }> = scalar_to_tile(1i32);
            let a1: Tile<f32, { [1, 32] }> = extract(aa, [zero, sub1]);
            let aw1: Tile<f64, { [1, 32] }> = convert_tile(a1);
            let v1: Tile<f32, { [1, 32] }> = extract(vv, [zero, sub1]);
            let vw1: Tile<f64, { [1, 32] }> = convert_tile(v1);
            acc = fma(aw1, vw1, acc, rounding::NearestEven, ftz::Disabled);
            let sub2: Tile<i32, { [] }> = scalar_to_tile(2i32);
            let a2: Tile<f32, { [1, 32] }> = extract(aa, [zero, sub2]);
            let aw2: Tile<f64, { [1, 32] }> = convert_tile(a2);
            let v2: Tile<f32, { [1, 32] }> = extract(vv, [zero, sub2]);
            let vw2: Tile<f64, { [1, 32] }> = convert_tile(v2);
            acc = fma(aw2, vw2, acc, rounding::NearestEven, ftz::Disabled);
            let sub3: Tile<i32, { [] }> = scalar_to_tile(3i32);
            let a3: Tile<f32, { [1, 32] }> = extract(aa, [zero, sub3]);
            let aw3: Tile<f64, { [1, 32] }> = convert_tile(a3);
            let v3: Tile<f32, { [1, 32] }> = extract(vv, [zero, sub3]);
            let vw3: Tile<f64, { [1, 32] }> = convert_tile(v3);
            acc = fma(aw3, vw3, acc, rounding::NearestEven, ftz::Disabled);
        }
        let z: Tile<i32, { [] }> = scalar_to_tile(0i32);
        let o: Tile<i32, { [] }> = scalar_to_tile(1i32);
        let t32: Tile<f64, { [32] }> = acc.reshape(shape![32]);
        let z16: Tile<f64, { [16] }> = extract(t32, [z]);
        let o16: Tile<f64, { [16] }> = extract(t32, [o]);
        let t16 = z16 + o16;
        let z8: Tile<f64, { [8] }> = extract(t16, [z]);
        let o8: Tile<f64, { [8] }> = extract(t16, [o]);
        let t8 = z8 + o8;
        let z4: Tile<f64, { [4] }> = extract(t8, [z]);
        let o4: Tile<f64, { [4] }> = extract(t8, [o]);
        let t4 = z4 + o4;
        let z2: Tile<f64, { [2] }> = extract(t4, [z]);
        let o2: Tile<f64, { [2] }> = extract(t4, [o]);
        let t2 = z2 + o2;
        let z1: Tile<f64, { [1] }> = extract(t2, [z]);
        let o1: Tile<f64, { [1] }> = extract(t2, [o]);
        let t1 = z1 + o1;
        let result: Tile<f32, { [1] }> = convert_tile(t1);
        y.store(result);
    }
}

pub(super) fn feedback(
    stream: &Arc<Stream>,
    weights: &DeviceBuffer<f32>,
    input: [u64; 2],
    output: [u64; 2],
    one_warp: bool,
    compile: bool,
) -> Result<(), Error> {
    let n = i32::try_from(input[1]).map_err(|_| Error::Invalid("feedback columns"))?;
    let m = i32::try_from(output[1]).map_err(|_| Error::Invalid("feedback rows"))?;
    if n <= 0 || m <= 0 || n.checked_mul(m).map(|v| v as usize) != Some(weights.len()) {
        return Err(Error::Invalid("inconsistent feedback dimensions"));
    }
    let ctx = stream.context();
    // SAFETY: The validated, disjoint FP32 slices and row-major weights
    // belong to this node or its group in the same primary context.
    // Tensor views never take ownership. Graph resources retain all three
    // allocations through completion, including after a failed submission.
    let (mut y, x, w) = unsafe {
        (
            Tensor::<f32>::borrow_raw_parts(output[0], ctx.clone(), vec![m], vec![1]),
            Tensor::<f32>::borrow_raw_parts(input[0], ctx.clone(), vec![1, n], vec![n, 1]),
            Tensor::<f32>::borrow_raw_parts(
                weights.cu_deviceptr(),
                ctx.clone(),
                vec![m, n],
                vec![n, 1],
            ),
        )
    };
    let mut op = kernels::feedback128((&mut y).partition([1]), &x, &w);
    if one_warp {
        op = op.compile_options(CompileOptions::default().num_worker_warps_per_cta(1));
    }
    if compile {
        return op.compile_on(stream).map_err(|error| match error {
            DeviceError::Driver(error) => Error::Driver(error),
            other => Error::TileCompilation(other.to_string()),
        });
    }
    // SAFETY: The external graph is recording on its owned stream.
    // Replay is ordered before validation and synchronized before host
    // access. Only borrowed tensors are submitted. cuTile's kernel cache
    // keeps the compiled module loaded for the lifetime of the graph.
    unsafe { op.async_on(stream) }.map_err(|error| match error {
        DeviceError::Driver(error) => Error::Driver(error),
        _ => Error::Invalid("cuTile capture failed"),
    })?;
    Ok(())
}
