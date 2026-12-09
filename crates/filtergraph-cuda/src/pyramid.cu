extern "C" __global__ void normalize_pyramid_pupils(
    const void* input,
    int indirect,
    const unsigned int* full,
    unsigned int full_len,
    const unsigned int* selected,
    unsigned int selected_len,
    float mean_scale,
    float* previous_gain,
    float* pixels,
    float* mean_output,
    int* status
) {
    const float* image = indirect
        ? reinterpret_cast<const float*>(static_cast<const unsigned long long*>(input)[0])
        : static_cast<const float*>(input);
    const unsigned int lane = threadIdx.x;
    const float gain = *previous_gain;
    bool invalid_pixel = false;
    for (unsigned int i = lane; i < selected_len; i += blockDim.x) {
        invalid_pixel |= !isfinite(gain * image[selected[i]]);
    }

    float mean = 0.0f;
    float candidate = 0.0f;
    if (lane == 0) {
        // Follow the scalar CPU's pupil-major accumulation order. An
        // intermediate overflow rejects even if later values could cancel it.
        float sum = 0.0f;
        for (unsigned int i = 0; i < full_len; ++i) {
            sum += image[full[i]];
            if (!isfinite(sum)) {
                break;
            }
        }
        mean = sum * mean_scale;
        candidate = mean > 0.0f ? __fdiv_rn(1.0f, mean) : 0.0f;
    }

    const int invalid_selection = __syncthreads_or(invalid_pixel);
    if (lane == 0) {
        if (!isfinite(mean) || !isfinite(candidate) || invalid_selection) {
            *status = 1;
        } else {
            *status = 0;
            *mean_output = mean;
            *previous_gain = candidate;
        }
    }
    __syncthreads();

    if (*status == 0) {
        for (unsigned int i = lane; i < selected_len; i += blockDim.x) {
            pixels[i] = gain * image[selected[i]];
        }
    }
}

extern "C" __global__ void publish_pyramid_outputs(
    const unsigned long long* ports,
    const float* pixels, unsigned int pixels_len,
    const float* mean,
    const float* reconstructed, unsigned int reconstructed_len,
    int* status
) {
    if (*status != 0) {
        return;
    }
    const unsigned int lane = threadIdx.x;
    bool invalid = false;
    for (unsigned int i = lane; i < reconstructed_len; i += blockDim.x) {
        invalid |= !isfinite(reconstructed[i]);
    }
    if (__syncthreads_or(invalid)) {
        if (lane == 0) {
            *status = 2;
        }
        return;
    }
    float* pixels_output = reinterpret_cast<float*>(ports[1]);
    float* mean_output = reinterpret_cast<float*>(ports[2]);
    float* reconstructed_output = reinterpret_cast<float*>(ports[3]);
    for (unsigned int i = lane; i < pixels_len; i += blockDim.x) {
        pixels_output[i] = pixels[i];
    }
    for (unsigned int i = lane; i < reconstructed_len; i += blockDim.x) {
        reconstructed_output[i] = reconstructed[i];
    }
    if (lane == 0) {
        *mean_output = *mean;
    }
}
