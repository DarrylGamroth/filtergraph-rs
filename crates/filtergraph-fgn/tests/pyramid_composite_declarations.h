/* SPDX-License-Identifier: MIT */
static void test_pupil_flux_rejection(const char *plugin, bool grouped)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2048];
	int res = snprintf(config, sizeof(config),
		"{ %s nodes = ["
		" { name = pupil plugin = \"%s\" label = pyramid-pupil-image-f32"
		" config = { image_size = [ 2 2 ] pupil_size = [ 1 1 ]"
		" pupil_origins = [ [ 0 0 ] [ 0 1 ] [ 1 0 ] [ 1 1 ] ]"
		" pupil_mask = [ true ] parallel_sum = true minimum_mean_pupil_intensity = 1.0 } }"
		" { name = rec plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { input_count = 4 output_count = 1"
		" initial_reconstructor = [ 1 0 0 0 ]"
		" output_schema = pipewireao/controller-residual-error-f32/1"
		" input_schema = pipewireao/pyramid-reconstruction-pixels-f32/1"
		" reconstructor_schema = pipewireao/pwfs-reconstructor-f32/1 } } ]"
		" links = [ { output = \"pupil:reconstruction-pixels\" input = \"rec:ordered-input\" } ]"
		" inputs = [ \"pupil:image\" \"pupil:pupil-origins\" \"pupil:pupil-mask\" \"rec:reconstructor\" ]"
		" outputs = [ \"pupil:mean-pupil-intensity\" \"rec:output\" ] }",
		grouped ? "execution-groups = true" : "", plugin, plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	float image[4], mean = -1, value = -1;
	struct raw_test_buffer in, flux, out;
	struct spa_buffer *inputs[] = { &in.buffer, NULL, NULL, NULL };
	struct spa_buffer *outputs[] = { &flux.buffer, &out.buffer };
	init_raw_buffer(&in, image, sizeof(image));
	init_raw_buffer(&flux, &mean, sizeof(mean));
	init_raw_buffer(&out, &value, sizeof(value));
	assert(spa_fgn_graph_activate(graph) == 0);
	/* A hard rejection can switch captured members to sequential replay.
	 * The next valid sample still uses the last accepted normalization. */
	const float levels[] = { 2, 1, 0, 8, NAN, 8 };
	const float expected[] = { 0, 0, 0, 4, 0, 1 };
	for (unsigned i = 0; i < SPA_N_ELEMENTS(levels); i++) {
		in.header.seq = i + 1;
		for (unsigned j = 0; j < SPA_N_ELEMENTS(image); j++)
			image[j] = levels[i];
		res = spa_fgn_graph_process(graph, inputs, 4, outputs, 2);
		if (levels[i] > 1) {
			assert(res == 0 && mean == levels[i]);
			assert(value == expected[i]);
			assert(flux.header.seq == i + 1 && out.header.seq == i + 1);
			continue;
		}
		assert(flux.chunk.size == 0 && out.chunk.size == 0);
		if (isnan(levels[i])) {
			assert(res == -EINVAL);
			continue;
		}
#ifdef SPA_FGN_SAMPLE_REJECTED
		assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
		assert(res == -ENODATA);
#endif
		assert(mean == 2 && value == 0);
	}
	spa_fgn_graph_free(graph);
}

static void test_pupil_reconstructor_storage(const char *plugin, const char *storage,
		bool fp16, unsigned helpers)
{
	struct spa_fgn_graph *graph = NULL;
	struct spa_fgn_graph_info info = { .struct_size = sizeof(info) };
	const struct spa_fgn_format *format;
	char config[2200];
	float pixels[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	float reconstructed[2] = { 71, 71 };
	float replacement[16] = { 0, 0, 2.0009765625f, 0, 0, 0, 0, 0,
			0, 0, 0, 0, 0, 0, 0, -2 };
	struct raw_test_buffer input, output, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ workers = { helpers = %u } nodes = [ { type = ndarray name = dense plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { output_count = 2 input_count = 8 %s"
		" initial_reconstructor = [ 1.00048828125 2 3 4 5 6 7 8 0 -1 0 -1 0 -1 0 -1 ]"
		" output_schema = test.pyramid/reconstructed/1"
		" input_schema = pipewireao/pyramid-reconstruction-pixels-f32/1"
		" reconstructor_schema = pipewireao/pwfs-reconstructor-f32/1 rate = [ 1000 1 ] } } ]"
		" inputs = [ \"dense:ordered-input\" \"dense:reconstructor\" ] outputs = [ \"dense:output\" ] }",
		helpers, plugin, storage);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_info(graph, &info) == 0 && info.n_lanes == helpers + 1);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 0, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2 &&
			format->shape[0] == 4 && format->shape[1] == 2);
	assert(format->layout == SPA_NDARRAY_LAYOUT_ROW_MAJOR);
	assert(strcmp(format->schema, "pipewireao/pyramid-reconstruction-pixels-f32/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 1, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2 &&
			format->shape[0] == 2 && format->shape[1] == 8);
	assert(format->layout == SPA_NDARRAY_LAYOUT_ROW_MAJOR);
	assert(strcmp(format->schema, "pipewireao/pwfs-reconstructor-f32/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 0, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 1 &&
			format->shape[0] == 2 && format->rate_num == 1000 && format->rate_denom == 1);
	assert(strcmp(format->schema, "test.pyramid/reconstructed/1") == 0);

	init_raw_buffer(&input, pixels, sizeof(pixels));
	init_raw_buffer(&output, reconstructed, sizeof(reconstructed));
	init_raw_buffer(&parameter, replacement, sizeof(replacement));
	input.header = (struct spa_meta_header){ .seq = 251, .offset = 17, .pts = 456789 };
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	float initial = fp16 ? 204.0f : 204.00048828125f;
	assert(reconstructed[0] == initial && reconstructed[1] == -20);
	assert(output.chunk.size == sizeof(reconstructed) && output.header.seq == 251 &&
			output.header.offset == 17 && output.header.pts == 456789);

	pixels[0] = NAN;
	input.header.seq++;
	res = spa_fgn_graph_process(graph, inputs, 2, outputs, 1);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res < 0);
#endif
	assert(reconstructed[0] == initial && reconstructed[1] == -20);
	assert(output.header.seq == 0 && output.chunk.size == 0);
	pixels[0] = 1;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(output.header.seq == 252);

	parameter.header.seq = 10;
	input.header.seq++;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	float rebound = fp16 ? 6.0f : 6.0029296875f;
	assert(reconstructed[0] == rebound && reconstructed[1] == -16);
	assert(output.chunk.size == sizeof(reconstructed) && output.header.seq == 253 &&
			output.header.offset == 17 && output.header.pts == 456789);

	/* FP16 overflow and nonfinite FP32 coefficients leave the active matrix intact. */
	replacement[0] = fp16 ? FLT_MAX : NAN;
	parameter.header.seq++;
	input.header.seq++;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(reconstructed[0] == rebound && reconstructed[1] == -16);
	assert(output.chunk.size == sizeof(reconstructed) && output.header.seq == 254);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_pyramid_composite_declarations(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2200];
	float reconstructed[2] = { 71, 71 };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res;

	test_pupil_reconstructor_storage(plugin, "", false, 0);
	test_pupil_reconstructor_storage(plugin, "coefficient_storage = fp16", true, 3);
	test_pupil_reconstructor_storage(plugin, "coefficient_storage = fp32-row-major", false, 3);

	/* Current I4Q boundary is interleaved XY; matrix columns are all X then all Y. */
	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = differential plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { output_count = 2 input_count = 6"
		" input_schema = pipewireao/pyramid-i4q-signal-f32/1 reconstructor_schema = pipewireao/pyramid-i4q-reconstructor-f32/1"
		" initial_reconstructor = [ 1 2 4 8 16 32 -1 0 0.5 0 -0.25 0 ] output_schema = test.pyramid/reconstructed/1 } } ]"
		" inputs = [ \"differential:ordered-input\" ] outputs = [ \"differential:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float signal[6] = { 1, 10, 2, 20, 3, 30 };
	init_raw_buffer(&input, signal, sizeof(signal)); init_raw_buffer(&output, reconstructed, sizeof(reconstructed));
	input.header.seq = 253; input.header.offset = 19;
	assert(spa_fgn_graph_activate(graph) == 0); assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(reconstructed[0] == 1377 && reconstructed[1] == -4.5f && output.header.seq == 253 && output.header.offset == 19);
	signal[5] = NAN; input.header.seq = 254;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
	assert(reconstructed[0] == 1377 && reconstructed[1] == -4.5f && output.header.seq == 0 && output.chunk.size == 0);
	signal[5] = 30; input.header.seq = 255;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(reconstructed[0] == 1377 && reconstructed[1] == -4.5f && output.header.seq == 255);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	for (unsigned readout = 0; readout < 2; readout++) {
		float block[8] = { 2, 2, 2, 2, 2, 2, 2, 2 }, values[4] = { 71, 71, 71, 71 };
		uint32_t columns[4] = { 999, 999, 999, 999 }, count[1] = { 999 };
		struct raw_test_buffer source, measurements, column_buffer, count_buffer;
		struct spa_buffer *stream_inputs[] = { &source.buffer };
		struct spa_buffer *stream_outputs[] = { &measurements.buffer, &column_buffer.buffer, &count_buffer.buffer };
		const char *declaration = readout ?
			"label = pyramid-readout-measurement-block-f32 config = { detector_size = [ 4 4 ] region_lines = 2 block_lines = 1 region_samples = 4"
			" detector_origins = [ [ 0 0 ] [ 2 0 ] ] detector_line_steps = [ [ 1 0 ] [ 1 0 ] ] detector_sample_steps = [ [ 0 1 ] [ 0 1 ] ]" :
			"label = pyramid-measurement-block-f32 config = { image_size = [ 4 4 ] row_block_rows = 2";
		res = snprintf(config, sizeof(config),
			"{ nodes = [ { type = ndarray name = stream plugin = \"%s\" %s pupil_size = [ 1 1 ]"
			" pupil_origins = [ [ 0 0 ] [ 2 0 ] [ 2 2 ] [ 0 2 ] ] pupil_mask = null"
			" measurements_schema = test.pyramid/measurements/1 column_indices_schema = test.pyramid/columns/1 measurement_count_schema = test.pyramid/count/1"
			" rate = [ 10 1 ] } } ] inputs = [ \"stream:%s\" ] outputs = [ \"stream:measurements\" \"stream:columns\" \"stream:count\" ] }",
			plugin, declaration, readout ? "readout-block" : "row-block");
		assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
		init_raw_buffer(&source, block, sizeof(block)); init_raw_buffer(&measurements, values, sizeof(values));
		init_raw_buffer(&column_buffer, columns, sizeof(columns)); init_raw_buffer(&count_buffer, count, sizeof(count));
		assert(spa_fgn_graph_activate(graph) == 0);
		for (unsigned frame = 0; frame < 2; frame++) {
			for (unsigned ordinal = 0; ordinal < 2; ordinal++) {
				source.header.seq = 260 + frame; source.header.offset = readout ? ordinal : ordinal * 2;
				source.header.flags = ordinal == 1 ? SPA_META_HEADER_FLAG_MARKER : 0;
				for (unsigned j = 0; j < 8; j++) block[j] = frame == 0 ? 2 : 4;
				for (unsigned j = 0; j < 4; j++) { values[j] = 71; columns[j] = 999; }
				assert(spa_fgn_graph_process(graph, stream_inputs, 1, stream_outputs, 3) == 0);
				unsigned n = readout ? (ordinal == 0 ? 4 : 0) : 2;
				assert(count[0] == n && measurements.chunk.size == sizeof(values));
				assert(measurements.header.seq == 260 + frame && measurements.header.offset == source.header.offset);
				assert(column_buffer.header.seq == 260 + frame && count_buffer.header.seq == 260 + frame);
				for (unsigned j = 0; j < n; j++) assert(values[j] == (frame == 0 ? 0 : 2));
				for (unsigned j = n; j < 4; j++) assert(values[j] == 71 && columns[j] == 999);
				if (readout && ordinal == 0) for (unsigned j = 0; j < 4; j++) assert(columns[j] == j);
				if (!readout) assert(columns[0] == (ordinal == 0 ? 0 : 1) && columns[1] == (ordinal == 0 ? 3 : 2));
			}
		}
		source.header.seq = 262; source.header.offset = 0; source.header.flags = 0; block[0] = NAN;
		assert(spa_fgn_graph_process(graph, stream_inputs, 1, stream_outputs, 3) == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
		assert(measurements.chunk.size == 0 && column_buffer.chunk.size == 0 && count_buffer.chunk.size == 0);
		assert(measurements.header.seq == 0);
		block[0] = 4; source.header.seq = 263;
		assert(spa_fgn_graph_process(graph, stream_inputs, 1, stream_outputs, 3) == 0);
		assert(measurements.header.seq == 263 && (measurements.header.flags & SPA_META_HEADER_FLAG_DISCONT));
		for (unsigned j = 0; j < count[0]; j++) assert(values[j] == 1);
		assert(spa_fgn_graph_reset(graph) == 0); source.header.seq = 264;
		assert(spa_fgn_graph_process(graph, stream_inputs, 1, stream_outputs, 3) == 0);
		for (unsigned j = 0; j < count[0]; j++) assert(values[j] == 0);
		assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
	}
}
