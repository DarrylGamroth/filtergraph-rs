using Index = unsigned long long;

static __device__ __forceinline__ Index first_index() {
    return Index(blockIdx.x) * blockDim.x + threadIdx.x;
}

static __device__ __forceinline__ Index grid_stride() {
    return Index(gridDim.x) * blockDim.x;
}

extern "C" __global__ void calibrate_detector_pixels(
    const unsigned short* raw,
    const float* flat,
    const float* background,
    float* calibrated,
    Index len
) {
    for (Index i = first_index(); i < len; i += grid_stride()) {
        calibrated[i] = flat[i] * (float(raw[i]) - background[i]);
    }
}

extern "C" __global__ void detector_pixel_validity(
    const float* input,
    unsigned char* validity,
    Index len
) {
    for (Index i = first_index(); i < len; i += grid_stride()) {
        validity[i] = isfinite(input[i]) ? 1 : 0;
    }
}

extern "C" __global__ void select_detector_pixels(
    const float* image,
    const Index* selected_indices,
    float* selected_pixels,
    Index len
) {
    for (Index i = first_index(); i < len; i += grid_stride()) {
        selected_pixels[i] = image[selected_indices[i]];
    }
}

extern "C" __global__ void extract_detector_regions(
    const float* image,
    const Index* origins,
    float* regions,
    Index len,
    Index row_stride,
    Index region_columns,
    Index pixels_per_region
) {
    for (Index i = first_index(); i < len; i += grid_stride()) {
        const Index region = i / pixels_per_region;
        const Index pixel = i % pixels_per_region;
        const Index row = pixel / region_columns;
        const Index column = pixel % region_columns;
        regions[i] = image[origins[region] + row * row_stride + column];
    }
}
