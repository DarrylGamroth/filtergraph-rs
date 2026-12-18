/* SPDX-License-Identifier: MIT */
#ifdef SPA_FGN_PREPARE_GROUP_NAME
static void test_private_i4q(const char *plugin, bool tap)
{
	struct spa_fgn_graph *graph = NULL;
	char config[4096];
	int n = snprintf(config, sizeof(config),
		"{ execution-groups = true nodes = ["
		" { name = pupil plugin = \"%s\" label = pyramid-image-f32"
		" config = { image_size = [ 2 4 ] pupil_size = [ 1 2 ]"
		" pupil_origins = [ [ 0 0 ] [ 1 0 ] [ 1 2 ] [ 0 2 ] ]"
		" normalization_policy = incidence-flux incidence_flux = 1"
		" i4q_support = null initial_reference_signal = null initial_optical_gain = null } }"
		" { name = rec plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { input_count = 4 output_count = 1"
		" input_schema = pipewireao/pyramid-i4q-signal-f32/1"
		" reconstructor_schema = pipewireao/pyramid-i4q-reconstructor-f32/1"
		" initial_reconstructor = [ 1 2 4 8 ] output_schema = test.result/1 } } ]"
		" links = [ { output = \"pupil:signal\" input = \"rec:ordered-input\" } ]"
		" inputs = [ \"pupil:image\" \"rec:reconstructor\" ]"
		" outputs = [ \"rec:output\" %s ] }",
		plugin, plugin, tap ? "\"pupil:signal\"" : "");
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	float image[] = { 8, 5, 5, 1, 2, 1, 1, 0 }, matrix[] = { 1, 2, 4, 8 };
	float result, signal[4];
	struct raw_test_buffer in, param, out, pairs;
	struct spa_buffer *inputs[] = { &in.buffer, NULL };
	struct spa_buffer *outputs[] = { &out.buffer, &pairs.buffer };
	init_raw_buffer(&in, image, sizeof(image));
	init_raw_buffer(&param, matrix, sizeof(matrix));
	init_raw_buffer(&out, &result, sizeof(result));
	init_raw_buffer(&pairs, signal, sizeof(signal));
	assert(spa_fgn_graph_activate(graph) == 0);
	for (unsigned frame = 1; frame <= 4; frame++) {
		if (frame == 4)
			assert(spa_fgn_graph_reset(graph) == 0);
		in.header.seq = frame;
		image[0] = frame == 2 ? NAN : 8;
		int res = spa_fgn_graph_process(graph, inputs, 2, outputs, tap ? 2 : 1);
		if (frame == 2) {
			assert(res < 0 && out.chunk.size == 0 && result == 76);
			continue;
		}
		assert(res == 0 && out.header.seq == frame);
		/* Matrix columns are X1 X2 Y1 Y2. An external signal remains paired. */
		assert(result == 76);
		if (tap)
			assert(signal[0] == 10 && signal[1] == 4 && signal[2] == 5 && signal[3] == 5);
	}
	/* Successful group admission locks parameters. A fallback cannot pass both cases. */
	assert(spa_fgn_graph_update_parameter(graph, 1, &param.buffer) == (tap ? 0 : -EBUSY));
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_private_windows(const char *plugin, bool tap)
{
	struct spa_fgn_graph *graph = NULL;
	char config[4096];
	int n = snprintf(config, sizeof(config),
		"{ execution-groups = true nodes = ["
		" { name = cal plugin = \"%s\" label = pixel-calibration-u16-f32"
		" config = { image_size = [ 1 3 ] initial_background = [ 1 0 1 ] initial_flat = null } }"
		" { name = spots plugin = \"%s\" label = shack-hartmann-image-f32"
		" config = { image_size = [ 1 3 ] subaperture_size = [ 1 2 ] subaperture_count = 1"
		" image_schema = pipewireao/calibrated-pixels-f32/1 coordinate_scale = 1.0"
		" pixel_threshold = 0.0 flux_threshold = 0.0 initial_subaperture_origins = [ [ 0 0 ] ]"
		" reference_slopes = null active = null } } ]"
		" links = [ { output = \"cal:calibrated\" input = \"spots:image\" } ]"
		" inputs = [ \"cal:raw\" \"cal:flat\" ]"
		" outputs = [ \"spots:slopes\" \"spots:flux\" \"spots:validity\" %s ] }",
		plugin, plugin, tap ? "\"cal:calibrated\"" : "");
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	uint16_t raw[] = { 2, 6, 10 };
	float flat[] = { 2, 1, 3 }, slopes[2], flux, plane[3];
	uint8_t valid;
	struct raw_test_buffer in, param, out[4];
	struct spa_buffer *inputs[] = { &in.buffer, NULL };
	struct spa_buffer *outputs[] = { &out[0].buffer, &out[1].buffer, &out[2].buffer, &out[3].buffer };
	init_raw_buffer(&in, raw, sizeof(raw));
	init_raw_buffer(&param, flat, sizeof(flat));
	init_raw_buffer(&out[0], slopes, sizeof(slopes));
	init_raw_buffer(&out[1], &flux, sizeof(flux));
	init_raw_buffer(&out[2], &valid, sizeof(valid));
	init_raw_buffer(&out[3], plane, sizeof(plane));
	assert(spa_fgn_graph_update_parameter(graph, 1, &param.buffer) == 0);
	assert(spa_fgn_graph_activate(graph) == 0);
	in.header.seq = 17;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, tap ? 4 : 3) >= 0);
	assert(flux == 8 && slopes[0] == 0.25f && slopes[1] == 0 && valid == 1);
	assert(out[0].header.seq == 17 && out[2].header.seq == 17);
	if (tap)
		assert(plane[0] == 2 && plane[1] == 6 && plane[2] == 27);
	/* Adoption locks only accepted groups. A numerical fallback cannot pass this check. */
	assert(spa_fgn_graph_update_parameter(graph, 1, &param.buffer) == (tap ? 0 : -EBUSY));
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_private_residual(const char *plugin, bool tap, bool preserve_acquisition)
{
	struct spa_fgn_graph *graph = NULL;
	char config[4096];
	int n = snprintf(config, sizeof(config),
		"{ execution-groups = true nodes = ["
		" { name = select plugin = \"%s\" label = pixel-selection-f32"
		" config = { image_size = [ 1 3 ] mask = [ true false true ]"
		" input_schema = test.image/1 output_schema = test.selected/1 } }"
		" { name = valid plugin = \"%s\" label = pixel-validity-f32"
		" config = { extent = 2 input_schema = test.selected/1 } }"
		" { name = chop plugin = \"%s\" label = chopped-image-difference-f32"
		" config = { pixel_count = 2 trigger_high_is_fringed = true input_schema = test.selected/1"
		" require_acquisition_identity = true } }"
		" { name = scc plugin = \"%s\" label = scc-pixel-residual-f32"
		" config = { pixel_count = 2 mask = [ true true ]"
		" initial_reference_image = [ 1 2 ] minimum_valid_fraction = 1.0 } }"
		" { name = rec plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { input_count = 2 output_count = 1 initial_reconstructor = [ 2 1 ]"
		" input_schema = pipewireao/scc-selected-pixel-residuals-f32/1"
		" output_schema = test.residual/1 reconstructor_schema = test.reconstructor/1 } } ]"
		" links = [ { output = \"select:selected-pixels\" input = \"valid:input\" }"
		" { output = \"select:selected-pixels\" input = \"chop:image\" }"
		" { output = \"valid:validity\" input = \"chop:input-validity\" }"
		" { output = \"chop:difference\" input = \"scc:difference\" }"
		" { output = \"chop:output-validity\" input = \"scc:difference-validity\" }"
		" { output = \"chop:pair-status\" input = \"scc:pair-status\" }"
		" { output = \"scc:selected-residuals\" input = \"rec:ordered-input\" } ]"
		" inputs = [ \"select:image\" \"scc:reference-image\" ]"
		" outputs = [ \"scc:selected-residuals\" \"scc:selected-validity\" \"scc:valid-fraction\""
		" \"chop:pair-status\" \"rec:output\" %s ] }", plugin, plugin, plugin, plugin, plugin,
		tap ? "\"chop:difference\"" : "");
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	float image[3] = { 0, NAN, 0 }, reference[2] = { 1, 2 }, values[2], fraction, reconstructed, difference[2];
	uint8_t valid[2], status;
	struct chopped_detector_frame in, out[6];
	struct raw_test_buffer param;
	struct spa_buffer *inputs[] = { &in.raw.buffer, NULL };
	struct spa_buffer *outputs[6];
	init_chopped_detector_frame(&in, image, sizeof(image));
	init_raw_buffer(&param, reference, sizeof(reference));
	init_chopped_detector_frame(&out[0], values, sizeof(values));
	init_chopped_detector_frame(&out[1], valid, sizeof(valid));
	init_chopped_detector_frame(&out[2], &fraction, sizeof(fraction));
	init_chopped_detector_frame(&out[3], &status, sizeof(status));
	init_chopped_detector_frame(&out[4], &reconstructed, sizeof(reconstructed));
	init_chopped_detector_frame(&out[5], difference, sizeof(difference));
	for (unsigned j = 0; j < SPA_N_ELEMENTS(outputs); j++)
		outputs[j] = &out[j].raw.buffer;
	in.identity = (struct spa_meta_acquisition_identity){ .flags = SPA_META_RECORD_VALID,
		.domain = { 1 }, .generation = 1 };
	in.exposure.flags = SPA_META_EXPOSURE_DURATION_VALID;
	in.exposure.duration_nsec = 20;
	in.optical.flags = SPA_META_RECORD_VALID;
	assert(spa_fgn_graph_activate(graph) == 0);
	const unsigned ids[] = { 1, 2, 2, 3, 4, 5, 7, 8, 1, 2 };
	for (unsigned i = 0; i < SPA_N_ELEMENTS(ids); i++) {
		if (i == 8)
			assert(spa_fgn_graph_reset(graph) == 0);
		in.raw.header.seq = 101 + i;
		in.raw.header.dts_offset = -13;
		in.identity.sequence = ids[i];
		in.optical.classification = in.identity.sequence % 2 ? SPA_META_OPTICAL_FRINGED : SPA_META_OPTICAL_UNFRINGED;
		image[0] = i == 3 ? NAN : (float)(2 * in.identity.sequence);
		image[2] = (float)(4 * in.identity.sequence);
		const unsigned count = tap ? 6 : 5;
		if (i == 1 && !preserve_acquisition) {
			/* Selection cannot forward the extra timestamp. Retry the
			 * same acquisition without it and retain the original pair. */
			in.reference.clock = 1;
			assert(spa_fgn_graph_process(graph, inputs, 2, outputs, count) == -ENOENT);
			in.reference.clock = 0;
		}
		int result = spa_fgn_graph_process(graph, inputs, 2, outputs, count);
		if (i != 1 && i != 5 && i != 7 && i != 9) {
			assert(result == (i == 2 ? -EINVAL : SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED));
			for (unsigned j = 0; j < count; j++)
				assert(out[j].raw.chunk.size == 0);
			continue;
		}
		assert(result == 0 && status == 1 && fraction == 1 && valid[0] && valid[1]);
		float sign = in.identity.sequence % 2 ? 1 : -1;
		assert(values[0] == 2 * sign - 1 && values[1] == 4 * sign - 2);
		assert(reconstructed == 2 * values[0] + values[1]);
		assert(out[0].raw.header.seq == in.raw.header.seq && out[0].raw.header.dts_offset == -13);
		if (tap)
			assert(difference[0] == 2 * sign && difference[1] == 4 * sign);
	}
	assert(spa_fgn_graph_update_parameter(graph, 1, &param.buffer) == (tap ? 0 : -EBUSY));
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
#endif
