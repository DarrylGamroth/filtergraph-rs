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
