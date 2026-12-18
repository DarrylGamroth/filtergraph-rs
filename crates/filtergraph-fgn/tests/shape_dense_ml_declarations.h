/* SPDX-License-Identifier: MIT */
/* Native publication and sparse calibration for the remaining direct operators. */
static void test_dense_structured_declaration(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	const struct spa_fgn_format *format;
	char config[1500];
	float values[3] = { -0.0f, 3.0f, 4.0f };
	float result[2] = { 71.0f, 71.0f };
	float replacement[6] = { 2.0f, 1.0f, 3.0f, -1.0f, 0.0f, 2.0f };
	struct raw_test_buffer input, output, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ workers = { helpers = 3 } nodes = [ { type = ndarray name = dense plugin = \"%s\""
		" label = dense-vector-reconstructor-f32 config = { input_count = 3 output_count = 2"
		" coefficient_storage = structured-fp32 initial_reconstructor = [ 0 1 0 1 0 0 ]"
		" input_schema = org.example.vector/1 output_schema = org.example.result/1 reconstructor_schema = org.example.matrix/1 } } ]"
		" inputs = [ \"dense:ordered-input\" \"dense:reconstructor\" ] outputs = [ \"dense:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 1, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2 &&
			format->shape[0] == 2 && format->shape[1] == 3);
	assert(strcmp(format->schema, "org.example.matrix/1") == 0);
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&output, result, sizeof(result));
	init_raw_buffer(&parameter, replacement, sizeof(replacement));
	assert(spa_fgn_graph_activate(graph) == 0);
	input.header.seq = 241;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(result[0] == 3.0f && result[1] == 0.0f && signbit(result[1]) && output.header.seq == 241);

	values[2] = NAN;
	input.header.seq = 242;
	res = spa_fgn_graph_process(graph, inputs, 2, outputs, 1);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res < 0);
#endif
	assert(result[0] == 3.0f && signbit(result[1]) && output.header.seq == 0);
	values[2] = 4.0f;

	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(result[0] == 15.0f && result[1] == 8.0f && output.header.seq == 242);

	memcpy(replacement, (float[]){ 1, 0, 0, 1, 0, 0 }, sizeof(replacement));
	input.header.seq = 243;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(result[0] == 0.0f && signbit(result[0]) && result[1] == 0.0f && signbit(result[1]));
	assert(output.header.seq == 243);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void check_fp16_reconstructor(const char *plugin, const char *declaration,
		const char *input_port, const char *output_port, const char *matrix_schema)
{
	struct spa_fgn_graph *graph = NULL;
	const struct spa_fgn_format *format;
	char config[2200];
	float values[4] = { 1, 2, 4, -2 };
	float result[2] = { 71, 71 };
	float replacement[8] = { 2.0009765625f, -1, 0, 0, 0, 0.25f, 0.500244140625f, 0 };
	struct raw_test_buffer input, output, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	/* The host supplies a dense executor. The quantized results distinguish
	 * the stored-coefficient path from a GEMV over the original FP32 values. */
	int res = snprintf(config, sizeof(config),
		"{ workers = { helpers = 3 } nodes = [ { type = ndarray name = dense plugin = \"%s\""
		" %s coefficient_storage = fp16 initial_reconstructor = [ 1.00048828125 2 3 0 -1024.5 512 256 0 ] } } ]"
		" inputs = [ \"dense:%s\" \"dense:reconstructor\" ] outputs = [ \"dense:%s\" ] }",
		plugin, declaration, input_port, output_port);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 1, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2 &&
			format->shape[0] == 2 && format->shape[1] == 4);
	assert(strcmp(format->schema, matrix_schema) == 0);
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&output, result, sizeof(result));
	init_raw_buffer(&parameter, replacement, sizeof(replacement));
	input.header.seq = 231;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(result[0] == 17 && result[1] == 1024 && output.header.seq == 231);

	input.header.seq = 232;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(result[0] == 0 && result[1] == 2.5f && output.header.seq == 232);

	/* A finite FP32 coefficient whose decoded FP16 value would overflow
	 * cannot displace the active matrix. */
	replacement[0] = FLT_MAX;
	input.header.seq = 233;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(result[0] == 0 && result[1] == 2.5f && output.header.seq == 233);

	values[0] = FLT_MAX;
	input.header.seq = 234;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) < 0);
	assert(output.header.seq == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_dense_fp16_declaration(const char *plugin)
{
	check_fp16_reconstructor(plugin,
		"label = dense-vector-reconstructor-f32 config = { input_count = 4 output_count = 2"
		" input_schema = org.example.vector/1 output_schema = org.example.result/1 reconstructor_schema = org.example.matrix/1",
		"ordered-input", "output", "org.example.matrix/1");
	check_fp16_reconstructor(plugin,
		"label = dense-vector-reconstructor-f32 config = {"
		" input_schema = pipewireao/scc-selected-pixel-residuals-f32/1 output_schema = pipewireao/controller-residual-error-f32/1"
		" reconstructor_schema = pipewireao/scc-reconstructor-f32/1 input_count = 4 output_count = 2",
		"ordered-input", "output", "pipewireao/scc-reconstructor-f32/1");
	check_fp16_reconstructor(plugin,
		"label = dense-vector-reconstructor-f32 config = { input_count = 4 output_count = 2"
		" output_schema = org.example.result/1"
		" input_schema = pipewireao/shack-hartmann-slopes-f32/1"
		" reconstructor_schema = pipewireao/shwfs-reconstructor-f32/1",
		"ordered-input", "output", "pipewireao/shwfs-reconstructor-f32/1");
}

static void test_shape_dense_ml_declarations(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2200];
	float values[3] = { 1, 2, 4 }, result[2] = { 71, 71 };
	struct raw_test_buffer input, output, current_buffer, offset_buffer, inverse_buffer, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, NULL, NULL };
	struct spa_buffer *outputs[] = { &output.buffer, &current_buffer.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = dense plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { input_count = 3 output_count = 2 initial_reconstructor = [ 1 2 3 -1 0.5 0.25 ]"
		" input_schema = org.example.vector/1 output_schema = org.example.result/1 reconstructor_schema = org.example.matrix/1 } } ]"
		" inputs = [ \"dense:ordered-input\" ] outputs = [ \"dense:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values)); init_raw_buffer(&output, result, sizeof(result));
	input.header.seq = 201;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(result[0] == 17 && result[1] == 1 && output.header.seq == 201);
	values[2] = NAN; input.header.seq = 202;
	res = spa_fgn_graph_process(graph, inputs, 1, outputs, 1);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res < 0);
#endif
	assert(result[0] == 17 && output.header.seq == 0);
	values[2] = 3.4028234663852886e38f;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) < 0);
	assert(isinf(result[0]) && output.header.seq == 0);
	values[2] = 4;
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(result[0] == 17 && result[1] == 1 && output.header.seq == 202);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = shape plugin = \"%s\" label = vdm-shape-offset-f32"
		" config = { active_vdm_count = 1 full_vdm_count = 2 physical_actuator_count = 2"
		" requested_schema = \"pipewireao/requested-native-pdm-command-f32/1\" } } ]"
		" inputs = [ \"shape:requested\" \"shape:shape-offset\" \"shape:pdm-to-vdm\" ]"
		" outputs = [ \"shape:output\" \"shape:current-offset\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	const struct spa_fgn_format *format;
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 1, &format) == 0);
	assert(strcmp(format->schema, "pipewireao/requested-native-pdm-command-f32/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 1, &format) == 0);
	assert(strcmp(format->schema, "pipewireao/requested-native-pdm-command-f32/1") == 0);
	float requested[1] = { -0.0f }, shape[1] = { 71 }, current[2] = { 71, 71 };
	float offset[2] = { 0.5f, 1 }, inverse[4] = { 2, 3, 9, 8 };
	init_raw_buffer(&input, requested, sizeof(requested)); init_raw_buffer(&output, shape, sizeof(shape));
	init_raw_buffer(&current_buffer, current, sizeof(current)); init_raw_buffer(&offset_buffer, offset, sizeof(offset));
	init_raw_buffer(&inverse_buffer, inverse, sizeof(inverse)); input.header.seq = 211;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 2) == 0);
	assert(shape[0] == 0 && signbit(shape[0]) && current[0] == 0 && current[1] == 0);
	struct spa_fgn_parameter_update updates[] = {
		{ .input_port = 2, .buffer = &inverse_buffer.buffer },
		{ .input_port = 1, .buffer = &offset_buffer.buffer },
	};
	assert(spa_fgn_graph_set_parameters(graph, updates, 2) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 2) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(shape[0] == 4 && current[0] == 0.5f && current[1] == 1);
	requested[0] = INFINITY; input.header.seq = 212;
	res = spa_fgn_graph_process(graph, inputs, 3, outputs, 2);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res == -ENODATA);
#endif
	assert(shape[0] == 4 && current[0] == 0.5f && output.header.seq == 0 && current_buffer.header.seq == 0);
	offset[1] = NAN; assert(spa_fgn_graph_update_parameter(graph, 1, &offset_buffer.buffer) < 0);
	requested[0] = 1; input.header.seq = 213;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 2) == 0);
	assert(shape[0] == 5 && current[0] == 0.5f && current[1] == 1 && output.header.seq == 213);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = model plugin = \"%s\" label = ml-llowfs-f32"
		" config = { modes_schema = test/modes/1 parameters_schema = test/weights/1"
        " model = { image_size = [ 20 20 ] layers = [ { type = flatten }"
        " { type = dense outputs = 14 activation = identity } ] } } } ]"
		" inputs = [ \"model:region-pixels\" \"model:model-parameters\" ] outputs = [ \"model:modes\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float pixels[400], modes[14];
	float *parameters = calloc((401*14), sizeof(float)); assert(parameters != NULL);
	for (unsigned i = 0; i < 400; i++) pixels[i] = 1 + i % 7;
	for (unsigned i = 0; i < 14; i++) { modes[i] = 71; parameters[(401*14)-14+i] = (float)i - 3; }
	init_raw_buffer(&input, pixels, sizeof(pixels)); init_raw_buffer(&output, modes, sizeof(modes));
	init_raw_buffer(&parameter, parameters, (401*14)*sizeof(float));
	input.header.seq = 221; output.header.seq = 199;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) < 0);
	assert(modes[0] == 71 && output.header.seq == 0);
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	for (unsigned i = 0; i < 14; i++) assert(modes[i] == (float)i - 3);
	assert(output.header.seq == 221);
	pixels[399] = NAN; input.header.seq = 222;
	res = spa_fgn_graph_process(graph, inputs, 2, outputs, 1);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res == -ENODATA);
#endif
	assert(modes[0] == -3 && output.header.seq == 0);
	pixels[399] = 1; parameters[42] = NAN;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	for (unsigned i = 0; i < 14; i++) assert(modes[i] == (float)i - 3);
	assert(output.header.seq == 222);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph); free(parameters);
}

static void test_ml_topology_declaration(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	const struct spa_fgn_format *format;
	char config[1800];
	int res = snprintf(config, sizeof(config),
		"{ nodes = ["
		" { type = ndarray name = crop plugin = \"%s\" label = region-extraction-f32"
		" config = { image_size = [ 2 4 ] region_size = [ 2 3 ] origins = [ [ 0 0 ] ] } }"
		" { type = ndarray name = model plugin = \"%s\" label = ml-llowfs-f32"
		" config = { model = { image_size = [ 2 3 ] layers = ["
		" { type = flatten } { type = dense outputs = 2 activation = identity } ] }"
		" modes_schema = org.example.llowfs-modes/1 parameters_schema = org.example.llowfs-parameters/1 } }"
		" { type = ndarray name = project plugin = \"%s\" label = dense-vector-reconstructor-f32"
		" config = { input_count = 2 output_count = 2 initial_reconstructor = [ 1 0 0 1 ]"
		" input_schema = org.example.llowfs-modes/1 output_schema = org.example.llowfs-modes/1"
		" reconstructor_schema = org.example.matrix/1 } } ]"
		" links = [ { output = \"crop:regions\" input = \"model:region-pixels\" }"
		" { output = \"model:modes\" input = \"project:ordered-input\" } ]"
		" inputs = [ \"crop:calibrated\" \"model:model-parameters\" ]"
		" outputs = [ \"project:output\" ] }", plugin, plugin, plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 0, &format) == 0);
	assert(format->n_dimensions == 2 && format->shape[0] == 2 && format->shape[1] == 4);
	assert(strcmp(format->schema, "pipewireao/calibrated-pixels-f32/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 1, &format) == 0);
	assert(format->n_dimensions == 1 && format->shape[0] == 14);
	assert(strcmp(format->schema, "org.example.llowfs-parameters/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 0, &format) == 0);
	assert(format->n_dimensions == 1 && format->shape[0] == 2);
	assert(strcmp(format->schema, "org.example.llowfs-modes/1") == 0);

	const float nominal[] = { 1, 4, 16, 0, 2, 8, 32, 0 };
	float pixels[8], modes[2] = { 71, 71 };
	float parameters[14] = { [2] = 1, [9] = -2, [12] = 0.125f, [13] = -0.5f };
	struct raw_test_buffer input, output, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	memcpy(pixels, nominal, sizeof(pixels));
	init_raw_buffer(&input, pixels, sizeof(pixels));
	init_raw_buffer(&output, modes, sizeof(modes));
	init_raw_buffer(&parameter, parameters, sizeof(parameters));
	struct spa_meta_acquisition_identity identity = {
		.flags = SPA_META_RECORD_VALID, .domain = { 0x18 },
		.generation = 5, .sequence = 223,
	}, output_identity;
	struct spa_meta_exposure_timing exposure = {
		.flags = SPA_META_EXPOSURE_DURATION_VALID, .duration_nsec = 4000000,
	}, output_exposure;
	struct spa_meta input_metas[] = {
		input.meta,
		{ SPA_META_AcquisitionIdentity, sizeof(identity), &identity },
		{ SPA_META_ExposureTiming, sizeof(exposure), &exposure },
	};
	struct spa_meta output_metas[] = {
		output.meta,
		{ SPA_META_AcquisitionIdentity, sizeof(output_identity), &output_identity },
		{ SPA_META_ExposureTiming, sizeof(output_exposure), &output_exposure },
	};
	output.buffer.metas = output_metas;
	output.buffer.n_metas = SPA_N_ELEMENTS(output_metas);
	assert(spa_fgn_graph_activate(graph) == 0);
	input.header.seq = 223;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == -EINVAL);
	assert(modes[0] == 71 && modes[1] == 71 && output.header.seq == 0);
	input.buffer.metas = input_metas;
	input.buffer.n_metas = SPA_N_ELEMENTS(input_metas);
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	const float mean = 10.5f;
	const float deviation = sqrtf((1365 - 6 * mean * mean) / 5);
	assert(fabsf(modes[0] - ((2 - mean) / deviation + 0.125f)) < 1e-6f);
	assert(fabsf(modes[1] - (-2 * (16 - mean) / deviation - 0.5f)) < 1e-6f);
	assert(output.header.seq == 223);
	assert(spa_acquisition_identity_equal(&output_identity, &identity));
	assert(output_exposure.flags == exposure.flags && output_exposure.duration_nsec == exposure.duration_nsec);
	const float rejected[][8] = {
		{ 0 },
		{ 1, 4, 16, 0, 2, 8, NAN, 0 },
		{ 1, 1, 1, 0, 1, 1, 1, 0 },
	};
	const float expected_modes[] = { modes[0], modes[1] };
	for (size_t i = 0; i < sizeof(rejected) / sizeof(rejected[0]); i++) {
		memcpy(pixels, rejected[i], sizeof(pixels));
		identity.sequence = ++input.header.seq;
		res = spa_fgn_graph_process(graph, inputs, 2, outputs, 1);
#ifdef SPA_FGN_SAMPLE_REJECTED
		assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
		assert(res == -ENODATA);
#endif
		assert(output.chunk.size == 0 && output.header.seq == 0);
		assert(output_identity.flags == 0 && output_exposure.flags == 0);
		assert(memcmp(modes, expected_modes, sizeof(modes)) == 0);
		memcpy(pixels, nominal, sizeof(pixels));
		pixels[7] = NAN;
		identity.sequence = ++input.header.seq;
		exposure.duration_nsec += 1000000;
		assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
		assert(output.chunk.size == sizeof(modes) && output.header.seq == input.header.seq);
		assert(spa_acquisition_identity_equal(&output_identity, &identity));
		assert(output_exposure.flags == exposure.flags && output_exposure.duration_nsec == exposure.duration_nsec);
		assert(memcmp(modes, expected_modes, sizeof(modes)) == 0);
	}
	/* Overflow one inferred mode using a finite weight on the brightest pixel. */
	parameters[11] = FLT_MAX;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == -EINVAL);
	assert(output.chunk.size == 0 && output.header.seq == 0);
	assert(memcmp(modes, expected_modes, sizeof(modes)) == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
