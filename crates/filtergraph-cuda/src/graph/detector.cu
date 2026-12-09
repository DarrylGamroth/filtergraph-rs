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

struct PupilOrigins {
    Index offset[4];  // Passed by value as [u64; 4].
};

extern "C" __global__ void pyramid_pupil_flux(
    const unsigned short* raw,
    double* flux,
    PupilOrigins origins,
    Index image_columns,
    Index pupil_columns,
    Index pupil_pixels
) {
    const unsigned int pupil = blockIdx.y;
    const unsigned int lane = threadIdx.x;
    const Index origin = origins.offset[pupil];
    Index sum = 0;
    for (Index i = first_index(); i < pupil_pixels; i += grid_stride()) {
        sum += raw[origin + (i / pupil_columns) * image_columns + i % pupil_columns];
    }

    extern __shared__ Index partial[];
    partial[lane] = sum;
    __syncthreads();
    for (unsigned int width = blockDim.x / 2; width > 0; width /= 2) {
        if (lane < width) {
            partial[lane] += partial[lane + width];
        }
        __syncthreads();
    }
    if (lane == 0) {
        // The CPU plan bounds the total at 2^53. Every partial and every
        // intermediate sum is an exactly representable nonnegative integer.
        atomicAdd(&flux[pupil], double(partial[0]));
    }
}
