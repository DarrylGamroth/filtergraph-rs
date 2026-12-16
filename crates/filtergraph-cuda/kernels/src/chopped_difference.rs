use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn chopped_image_difference_f32(
    image: &[f32],
    input_validity: &[u8],
    retained_image: &[f32],
    retained_validity: &[u8],
    mut candidate_image: DisjointSlice<f32>,
    mut candidate_validity: DisjointSlice<u8>,
    mut difference: DisjointSlice<f32>,
    mut output_validity: DisjointSlice<u8>,
    mut pair_status: DisjointSlice<u8>,
    invalid: f32,
    mode: u32,
) {
    let index = thread::index_1d();
    let pixel = index.get();
    if let Some(pair_status) = pair_status.get_mut(index) {
        *pair_status = u8::from(mode != 0);
    }
    let Some(difference) = difference.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(candidate_image) = candidate_image.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(candidate_validity) = candidate_validity.get_mut(thread::index_1d()) else {
        return;
    };

    let current = image[pixel];
    let current_valid =
        input_validity.get(pixel).is_none_or(|&valid| valid != 0) && current.is_finite();
    *candidate_image = current;
    *candidate_validity = u8::from(current_valid);
    let value = if mode != 0 && current_valid && retained_validity[pixel] != 0 {
        let retained = retained_image[pixel];
        if mode == 1 {
            current - retained
        } else {
            retained - current
        }
    } else {
        f32::NAN
    };
    let valid = value.is_finite();
    *difference = if valid { value } else { invalid };
    if let Some(validity) = output_validity.get_mut(thread::index_1d()) {
        *validity = u8::from(valid);
    }
}

/// Each lane owns its selected history independently of residual publication.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn chopped_residual_f32(
    image: &[f32],
    indices: &[u32],
    reference: &[f32],
    mut history: DisjointSlice<f32>,
    mut residual: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
    status: &[cuda_device::atomic::DeviceAtomicU32],
    mode: u32,
) {
    use cuda_device::atomic::AtomicOrdering::Relaxed;
    let index = thread::index_1d();
    let i = index.get();
    let Some(previous) = history.get_mut(index) else {
        return;
    };
    let current = image[if indices.is_empty() {
        i
    } else {
        indices[i] as usize
    }];
    let retained = *previous;
    *previous = current;
    if mode == 0 {
        if i == 0 {
            status[0].store(0, Relaxed);
        }
        return;
    }
    let delta = if mode == 1 {
        current - retained
    } else {
        retained - current
    };
    // Nonfinite inputs or an overflowing difference cannot become finite
    // through subtraction of the finite reference.
    let value = delta - reference[i];
    let valid = value.is_finite();
    if !valid {
        status[0].fetch_sub(1, Relaxed);
    }
    if let Some(output) = residual.get_mut(thread::index_1d()) {
        *output = if valid { value } else { 0.0 };
    }
    if let Some(output) = validity.get_mut(thread::index_1d()) {
        *output = u8::from(valid);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn chopped_fraction_f32(
    mut fraction: DisjointSlice<f32>,
    status: &[cuda_device::atomic::DeviceAtomicU32],
    pixels: u32,
    minimum: u32,
) {
    use cuda_device::atomic::AtomicOrdering::Relaxed;
    let Some(output) = fraction.get_mut(thread::index_1d()) else {
        return;
    };
    // Replay initializes the status to MAX. The prepared f32 extent is
    // strictly smaller, leaving zero reserved for an incomplete pair.
    let remaining = status[0].load(Relaxed);
    if remaining != 0 {
        let valid = pixels - (u32::MAX - remaining);
        *output = cuda_device::float::div_rn_f32(valid as f32, pixels as f32);
        status[0].store(if valid < minimum { 1 } else { u32::MAX }, Relaxed);
    }
}
