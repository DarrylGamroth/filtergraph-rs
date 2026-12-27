/* SPDX-License-Identifier: MIT */

/* Included by the C graph-host test after its shared buffer helpers. */
/* Only touch the low and high pages of each sparse mapping. */
static void test_wide_copy_buffers(struct spa_fgn_graph *graph)
{
	const float values[] = { 3.0f, -7.0f };
	const float guard[] = { 13.0f, 17.0f };
	const uint64_t offset = (UINT64_C(1) << 32) + sizeof(guard);
	const size_t capacity = offset + sizeof(values);
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	unsigned char *src = mmap(NULL, capacity, PROT_READ | PROT_WRITE,
			MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	unsigned char *dst = mmap(NULL, capacity, PROT_READ | PROT_WRITE,
			MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	assert(src != MAP_FAILED && dst != MAP_FAILED);
	memcpy(src + offset, values, sizeof(values));
	memcpy(dst + sizeof(guard), guard, sizeof(guard));
	init_raw_buffer(&input, src, sizeof(values));
	init_raw_buffer(&output, dst, sizeof(values));
	input.data.maxsize = output.data.maxsize = capacity;
	input.chunk.offset = output.chunk.offset = offset;
	input.header.seq = 18;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(output.header.seq == 18 && output.chunk.offset == offset);
	assert(output.chunk.size == sizeof(values));
	assert(memcmp(dst + offset, values, sizeof(values)) == 0);
	assert(memcmp(dst + sizeof(guard), guard, sizeof(guard)) == 0);

	/* A truncated input length would advertise only one of the two floats. */
	memcpy(src, guard, sizeof(guard));
	input.chunk.offset = 0;
	input.chunk.size = (UINT64_C(1) << 32) + sizeof(float);
	input.header.seq = 19;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(output.header.seq == 19 && output.chunk.offset == offset);
	assert(output.chunk.size == sizeof(guard));
	assert(memcmp(dst + offset, guard, sizeof(guard)) == 0);
	assert(munmap(dst, capacity) == 0);
	assert(munmap(src, capacity) == 0);
}

static void test_ndarray_copy(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1024];
	float values[2] = { -0.0f, INFINITY }, copied[2] = { 1.0f, 2.0f };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = copy plugin = \"%s\""
		" label = ndarray-copy-f32 config = { extent = 2 schema = org.example.vector/1 } } ]"
		" inputs = [ \"copy:input\" ] outputs = [ \"copy:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&output, copied, sizeof(copied));
	input.header.seq = 17;
	input.header.offset = 3;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(memcmp(values, copied, sizeof(values)) == 0);
	assert(output.header.seq == 17 && output.header.offset == 3);
	test_wide_copy_buffers(graph);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_pdm_engineering_offset(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1024];
	float values[2] = { 1.0f, 2.0f }, offset[2] = { 0.5f, -1.0f };
	float sum[2] = { 0.0f }, current[2] = { 0.0f };
	struct raw_test_buffer input, parameter, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = offset plugin = \"%s\""
		" label = pdm-engineering-offset-f32 config = { actuator_count = 2 } } ]"
		" inputs = [ \"offset:requested\" \"offset:engineering-offset\" ]"
		" outputs = [ \"offset:requested-with-offset\" \"offset:current-offset\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&parameter, offset, sizeof(offset));
	init_raw_buffer(&output, sum, sizeof(sum));
	init_raw_buffer(&telemetry, current, sizeof(current));
	input.header.seq = 23;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);
	assert(sum[0] == 1.0f && sum[1] == 2.0f);
	assert(current[0] == 0.0f && current[1] == 0.0f);
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
		SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(sum[0] == 1.5f && sum[1] == 1.0f);
	assert(current[0] == 0.5f && current[1] == -1.0f);
	assert(output.header.seq == 23 && telemetry.header.seq == 23);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

/* Same-schema vector declarations: numeric failure cannot publish data or metadata. */
static void test_vector_arithmetic(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float a[2] = { 1.0f, 2.0f }, b[2] = { 3.0f, -1.0f };
	float sum[2] = { 71.0f, 71.0f }, current[2] = { 71.0f, 71.0f };
	struct raw_test_buffer left, right, output, telemetry;
	struct spa_buffer *inputs[] = { &left.buffer, &right.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = sum plugin = \"%s\""
		" label = vector-linear-combination-f32 config = { extent = 2"
		" left_scale = 0.5 right_scale = -2.0 schema = org.example.vector/1 } } ]"
		" inputs = [ \"sum:left\" \"sum:right\" ] outputs = [ \"sum:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&left, a, sizeof(a)); init_raw_buffer(&right, b, sizeof(b));
	init_raw_buffer(&output, sum, sizeof(sum));
	left.header.seq = 31;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(sum[0] == -5.5f && sum[1] == 3.0f && output.header.seq == 31);
	a[1] = NAN; left.header.seq = 32;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) < 0);
	assert(sum[0] == -5.5f && sum[1] == 3.0f && output.header.seq == 0);
	a[1] = 2.0f;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(output.header.seq == 32);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = offset plugin = \"%s\""
		" label = vector-offset-f32 config = { extent = 2 schema = org.example.vector/1 } } ]"
		" inputs = [ \"offset:requested\" \"offset:offset\" ]"
		" outputs = [ \"offset:output\" \"offset:current-offset\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&telemetry, current, sizeof(current));
	inputs[1] = NULL;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_update_parameter(graph, 1, &right.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(sum[0] == 4.0f && sum[1] == 1.0f && current[0] == 3.0f && current[1] == -1.0f);
	assert(output.header.seq == 32 && telemetry.header.seq == 32);
	a[1] = INFINITY; left.header.seq = 33;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) < 0);
	assert(sum[0] == 4.0f && sum[1] == 1.0f && current[0] == 3.0f && current[1] == -1.0f);
	assert(output.header.seq == 0 && telemetry.header.seq == 0);
	a[1] = 2.0f;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);
	assert(output.header.seq == 33 && telemetry.header.seq == 33);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_frame_delay_and_vector_conditioning(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float values[2] = { 1.0f, -2.0f }, delayed[2] = { 71.0f, 71.0f };
	float feedback[2] = { 71.0f, 71.0f };
	struct raw_test_buffer input, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = delay plugin = \"%s\""
		" label = frame-delay-f32 config = { extent = 2 delay_frames = 1 initial_value = 0.5"
		" input_schema = org.example.vector/1 output_schema = org.example.vector/1 } } ]"
		" inputs = [ \"delay:input\" ] outputs = [ \"delay:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values)); init_raw_buffer(&output, delayed, sizeof(delayed));
	input.header.seq = 41;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(delayed[0] == 0.5f && delayed[1] == 0.5f && output.header.seq == 41);
	values[1] = NAN; input.header.seq = 42;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) < 0);
	assert(delayed[0] == 0.5f && delayed[1] == 0.5f && output.header.seq == 0);
	values[0] = 3.0f; values[1] = 4.0f;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(delayed[0] == 1.0f && delayed[1] == -2.0f && output.header.seq == 42);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = condition plugin = \"%s\""
		" label = vector-conditioning-f32 config = { count = 2 command_limits = [ -1.0 1.0"
		" ]  slew_limit = 0.25 requested_schema = org.example.vector/1 demanded_schema = org.example.vector/1"
		" feedback_schema = org.example.vector/1  initial_current = null } } ]"
		" inputs = [ \"condition:requested\" ] outputs = [ \"condition:demanded\" \"condition:constraint-feedback\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&telemetry, feedback, sizeof(feedback));
	values[0] = 0.75f; values[1] = -0.75f;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(delayed[0] == 0.25f && delayed[1] == -0.25f && feedback[0] == 0.5f && feedback[1] == -0.5f);
	values[1] = INFINITY; input.header.seq = 43;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) < 0);
	assert(delayed[0] == 0.25f && delayed[1] == -0.25f && output.header.seq == 0 && telemetry.header.seq == 0);
	values[1] = -0.75f;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(delayed[0] == 0.5f && delayed[1] == -0.5f && feedback[0] == 0.25f && feedback[1] == -0.25f);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_mirror_command_units(const char *plugin)
{
	const char *const requested_um = "pipewireao/requested-pdm-command-f32/1";
	const char *const feedback_um = "pipewireao/pdm-constraint-feedback-f32/1";
	const struct {
		const char *requested, *demanded, *feedback;
		const char *to_limiter, *from_limiter;
		float limit, second_command;
	} conversions[] = {
		{
			"pipewireao/requested-pdm-command-opd-m-f32/1",
			"pipewireao/actuator-command-opd-m-f32/1",
			"pipewireao/pdm-constraint-feedback-opd-m-f32/1",
			"[ 0.000001 0 0 0.000001 ]", "[ 1000000 0 0 1000000 ]",
			1e-6f, -0.5e-6f,
		},
		{
			"pipewireao/requested-native-pdm-command-f32/1",
			"pipewireao/demanded-pdm-command-f32/1",
			"pipewireao/native-pdm-constraint-feedback-f32/1",
			"[ 4 0 0 2 ]", "[ 0.25 0 0 0.5 ]",
			4.0f, -1.0f,
		},
	};
	for (size_t i = 0; i < SPA_N_ELEMENTS(conversions); i++) {
		for (unsigned mismatch = 0; mismatch < 3; mismatch++) {
			struct spa_fgn_graph *graph = NULL;
			char config[3200];
			int res = snprintf(config, sizeof(config),
				"{ nodes = ["
				" { type = ndarray name = forward plugin = \"%s\" label = dense-vector-reconstructor-f32"
				" config = { input_count = 2 output_count = 2 coefficient_storage = structured-fp32"
				" input_schema = %s output_schema = %s reconstructor_schema = test.command-map/1"
				" initial_reconstructor = %s } }"
				" { type = ndarray name = limit plugin = \"%s\" label = pdm-command-f32"
				" config = { actuator_count = 2 demanded_schema = %s command_limits = [ %g %g ]"
				" slew_limit = null initial_current = null } }"
				" { type = ndarray name = reverse plugin = \"%s\" label = dense-vector-reconstructor-f32"
				" config = { input_count = 2 output_count = 2 coefficient_storage = structured-fp32"
				" input_schema = %s output_schema = %s reconstructor_schema = test.feedback-map/1"
				" initial_reconstructor = %s } } ]"
				" links = [ { output = \"forward:output\" input = \"limit:requested\" }"
				" { output = \"limit:constraint-feedback\" input = \"reverse:ordered-input\" } ]"
				" inputs = [ \"forward:ordered-input\" ] outputs = [ \"limit:demanded\" \"reverse:output\" ] }",
				plugin, requested_um, mismatch == 1 ? requested_um : conversions[i].requested,
				conversions[i].to_limiter, plugin, conversions[i].demanded, -conversions[i].limit,
				conversions[i].limit, plugin, mismatch == 2 ? feedback_um : conversions[i].feedback,
				feedback_um, conversions[i].from_limiter);
			assert(res > 0 && (size_t)res < sizeof(config));
			if (mismatch != 0) {
				assert(spa_fgn_graph_new(config, &graph) < 0);
				continue;
			}

			assert(spa_fgn_graph_new(config, &graph) == 0);
			float requested[2] = { 1.5f, -0.5f }, demanded[2] = { 0 }, feedback[2] = { 0 };
			struct raw_test_buffer input, command, constraint;
			struct spa_buffer *inputs[] = { &input.buffer };
			struct spa_buffer *outputs[] = { &command.buffer, &constraint.buffer };
			init_raw_buffer(&input, requested, sizeof(requested));
			init_raw_buffer(&command, demanded, sizeof(demanded));
			init_raw_buffer(&constraint, feedback, sizeof(feedback));
			assert(spa_fgn_graph_activate(graph) == 0);
			assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
			assert(fabsf(demanded[0] / conversions[i].limit - 1.0f) < 1e-6f);
			assert(fabsf(demanded[1] / conversions[i].second_command - 1.0f) < 1e-6f);
			assert(fabsf(feedback[0] - 0.5f) < 1e-6f && feedback[1] == 0.0f);
			requested[0] = INFINITY;
			input.header.seq = 2;
			res = spa_fgn_graph_process(graph, inputs, 1, outputs, 2);
#ifdef SPA_FGN_SAMPLE_REJECTED
			assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
			assert(command.chunk.size == 0 && constraint.chunk.size == 0);
#else
			assert(res < 0);
#endif
			assert(fabsf(demanded[0] / conversions[i].limit - 1.0f) < 1e-6f);
			assert(fabsf(feedback[0] - 0.5f) < 1e-6f);
			requested[0] = 0.0f;
			input.header.seq = 3;
			assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
			assert(command.header.seq == 3 && constraint.header.seq == 3);
			assert(demanded[0] == 0.0f && feedback[0] == 0.0f);
			assert(spa_fgn_graph_deactivate(graph) == 0);
			spa_fgn_graph_free(graph);
		}
	}
}

static void test_tip_tilt_command(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	const struct spa_fgn_format *format;
	char config[1400];
	const float unit = 0x1p-20f;
	float values[2] = { 2 * unit, -2 * unit }, demanded[2] = { 0 }, feedback[2] = { 0 };
	struct raw_test_buffer input, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = command plugin = \"%s\""
		" label = tip-tilt-command-f32 config = { command_limits = [ %.9g [ %.9g %.9g ] ]"
		" slew_limit = [ %.9g %.9g ] initial_current = [ 0 %.9g ] } } ]"
		" inputs = [ \"command:requested\" ]"
		" outputs = [ \"command:demanded\" \"command:constraint-feedback\" ] }",
		plugin, -unit, unit, 2 * unit, 0.5f * unit, 0.25f * unit, -0.25f * unit);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	const enum spa_direction directions[] = {
		SPA_DIRECTION_INPUT, SPA_DIRECTION_OUTPUT, SPA_DIRECTION_OUTPUT
	};
	const uint32_t ports[] = { 0, 0, 1 };
	for (size_t i = 0; i < SPA_N_ELEMENTS(ports); ++i) {
		assert(spa_fgn_graph_get_port_format(graph, directions[i], ports[i], &format) == 0);
		assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE &&
			format->n_dimensions == 1 && format->shape[0] == 2);
		assert(strcmp(format->schema, "pipewireao/tip-tilt-opd-coefficients-m-f32/1") == 0);
	}
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&output, demanded, sizeof(demanded));
	init_raw_buffer(&telemetry, feedback, sizeof(feedback));
	input.header.seq = 41;
	input.header.pts = 100000;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(demanded[0] == 0.5f * unit && demanded[1] == -0.5f * unit);
	assert(feedback[0] == 1.5f * unit && feedback[1] == -1.5f * unit);
	assert(output.header.seq == 41 && telemetry.header.seq == 41);
	assert(output.header.pts == 100000 && telemetry.header.pts == 100000);

	input.header.seq = 42;
	values[1] = INFINITY;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == -EINVAL);
	assert(demanded[0] == 0.5f * unit && demanded[1] == -0.5f * unit);
	assert(feedback[0] == 1.5f * unit && feedback[1] == -1.5f * unit);
	assert(output.chunk.size == 0 && telemetry.chunk.size == 0);
	assert(output.header.seq == 0 && telemetry.header.seq == 0);

	input.header.seq = 43;
	values[1] = -2 * unit;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(demanded[0] == unit && demanded[1] == -0.75f * unit);
	assert(feedback[0] == unit && feedback[1] == -1.25f * unit);
	assert(output.header.seq == 43 && telemetry.header.seq == 43);

	assert(spa_fgn_graph_reset(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(demanded[0] == 0.5f * unit && demanded[1] == -0.5f * unit);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_command_conditioning_dac_configuration(const char *plugin)
{
	static const struct {
		const char *label;
		const char *configuration;
	} declarations[] = {
		{ "pdm-command-f32", "actuator_count = 2" },
		{ "vector-conditioning-f32", "count = 2 requested_schema = org.example.vector/1"
			" demanded_schema = org.example.vector/1 feedback_schema = org.example.vector/1" },
	};
	static const struct {
		const char *configuration;
		int result;
	} cases[] = {
		{ "", 0 },
		{ "quantization_origin = null", -EINVAL },
		{ "quantization_step = 0.25", -EINVAL },
		{ "dither_seed = 42", -EINVAL },
	};
	for (size_t d = 0; d < SPA_N_ELEMENTS(declarations); ++d) {
		for (size_t c = 0; c < SPA_N_ELEMENTS(cases); ++c) {
			struct spa_fgn_graph *graph = NULL;
			char config[1400];
			int res = snprintf(config, sizeof(config),
				"{ nodes = [ { type = ndarray name = command plugin = \"%s\""
				" label = %s config = { %s command_limits = [ -1.0 1.0 ]"
				" slew_limit = null initial_current = null %s } } ]"
				" inputs = [ \"command:requested\" ]"
				" outputs = [ \"command:demanded\" \"command:constraint-feedback\" ] }",
				plugin, declarations[d].label, declarations[d].configuration, cases[c].configuration);
			assert(res > 0 && (size_t)res < sizeof(config));
			assert(spa_fgn_graph_new(config, &graph) == cases[c].result);
			if (cases[c].result != 0)
				continue;

			float values[2] = { 0.1875f, -1.5f }, demanded[2] = { 0 }, feedback[2] = { 0 };
			struct raw_test_buffer input, output, telemetry;
			struct spa_buffer *inputs[] = { &input.buffer };
			struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
			init_raw_buffer(&input, values, sizeof(values));
			init_raw_buffer(&output, demanded, sizeof(demanded));
			init_raw_buffer(&telemetry, feedback, sizeof(feedback));
			assert(spa_fgn_graph_activate(graph) == 0);
			assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
			assert(demanded[0] == 0.1875f && demanded[1] == -1.0f);
			assert(feedback[0] == 0.0f && feedback[1] == -0.5f);
			assert(spa_fgn_graph_deactivate(graph) == 0);
			spa_fgn_graph_free(graph);
		}
	}
}

static void test_conditioning_feedback_overflow(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float values[2] = { 1.0f, 3.0e38f }, demanded[2] = { 71.0f, 71.0f }, feedback[2] = { -17.0f, -17.0f };
	struct raw_test_buffer input, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = condition plugin = \"%s\""
		" label = vector-conditioning-f32 config = { count = 2 command_limits = [ -3.0e38 3.0e38"
		" ]  slew_limit = 0 initial_current = [ 0 -3.0e38 ] requested_schema = org.example.vector/1 demanded_schema = org.example.vector/1"
		" feedback_schema = org.example.vector/1 } } ]"
		" inputs = [ \"condition:requested\" ] outputs = [ \"condition:demanded\" \"condition:constraint-feedback\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values)); init_raw_buffer(&output, demanded, sizeof(demanded));
	init_raw_buffer(&telemetry, feedback, sizeof(feedback));
	input.header.seq = 51;
	output.header.seq = 40; telemetry.header.seq = 39;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) < 0);
	assert(demanded[0] == 71.0f && demanded[1] == 71.0f && feedback[0] == -17.0f && feedback[1] == -17.0f);
	assert(output.header.seq == 0 && telemetry.header.seq == 0);
	values[0] = 0; values[1] = -3.0e38f;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(demanded[0] == 0 && demanded[1] == -3.0e38f && feedback[0] == 0 && feedback[1] == 0);
	assert(output.header.seq == 51 && telemetry.header.seq == 51);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_signed_pixel_and_biquad(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float values[2] = { -0.5f, 2.0f }, calibrated[2] = { 71.0f, 71.0f };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = cal plugin = \"%s\""
		" label = pixel-calibration-f32 config = { image_size = [ 1 2 ] input_schema = org.example.detector-signed/1"
		" initial_flat = [ 2 3 ] initial_background = [ 0.25 0.5 ] } } ]"
		" inputs = [ \"cal:raw\" ] outputs = [ \"cal:calibrated\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values)); init_raw_buffer(&output, calibrated, sizeof(calibrated));
	input.header.seq = 61;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(calibrated[0] == -1.5f && calibrated[1] == 4.5f && output.header.seq == 61);
	values[1] = INFINITY; input.header.seq = 62;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) < 0);
	assert(calibrated[0] == -1.5f && calibrated[1] == 4.5f && output.header.seq == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = biquad plugin = \"%s\""
		" label = biquad-cascade-f32 config = { extent = 2 section_count = 1 per_mode = false"
		" initial_coefficients = [ 0.5 0.25 0 -0.5 0.125 ] input_schema = org.example.vector/1 output_schema = org.example.vector/1 } } ]"
		" inputs = [ \"biquad:input\" \"biquad:coefficients\" ] outputs = [ \"biquad:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	values[0] = 1; values[1] = 2;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(calibrated[0] == 0.5f && calibrated[1] == 1.0f && output.header.seq == 62);
	values[1] = NAN; input.header.seq = 63;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) < 0);
	assert(calibrated[0] == 0.5f && calibrated[1] == 1.0f && output.header.seq == 0);
	values[0] = 0; values[1] = 0;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(calibrated[0] == 0.5f && calibrated[1] == 1.0f && output.header.seq == 63);
	float coefficients[5] = { 1, 0, 0, 0, 0 };
	struct raw_test_buffer parameter;
	init_raw_buffer(&parameter, coefficients, sizeof(coefficients));
	values[0] = 2; values[1] = -1; input.header.seq = 64;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(calibrated[0] == 2 && calibrated[1] == -1 && output.header.seq == 64);
	coefficients[4] = NAN;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	input.header.seq = 65;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(calibrated[0] == 2 && calibrated[1] == -1 && output.header.seq == 65);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_closed_loop_integrator(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1200];
	float residual[2] = { 1.0f, -2.0f }, constraint[2] = { NAN, NAN };
	float correction[2] = { 71.0f, 71.0f }, state[2] = { 71.0f, 71.0f };
	struct raw_test_buffer input, feedback, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer, &feedback.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = integrate plugin = \"%s\""
		" label = closed-loop-integrator-f32 config = { state_length = 2 } } ]"
		" inputs = [ \"integrate:residual-error\" \"integrate:constraint-feedback\" ]"
		" outputs = [ \"integrate:correction\" \"integrate:controller-state\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, residual, sizeof(residual)); init_raw_buffer(&feedback, constraint, sizeof(constraint));
	init_raw_buffer(&output, correction, sizeof(correction)); init_raw_buffer(&telemetry, state, sizeof(state));
	input.header.seq = 71;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);
	assert(correction[0] == 1.0f && correction[1] == -2.0f && state[0] == 0.0f && state[1] == 0.0f);
	constraint[0] = 0; constraint[1] = 0; residual[1] = NAN; input.header.seq = 72;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) < 0);
	assert(correction[0] == 1.0f && correction[1] == -2.0f && output.header.seq == 0 && telemetry.header.seq == 0);
	residual[1] = 3.0f;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);
	assert(correction[0] == 1.0f && correction[1] == 3.0f && state[0] == 1.0f && state[1] == -2.0f);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_weighted_centroid(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float pixels[2] = { 1.0f, 1.0f }, centroid[2] = { 71.0f, 71.0f }, flux[1] = { 71.0f };
	bool valid[1] = { false };
	struct raw_test_buffer input, output, flux_output, validity_output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &flux_output.buffer, &validity_output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = centroid plugin = \"%s\""
		" label = weighted-center-of-gravity-f32 config = { pixel_count = 2"
		" initial_coordinates = [ [ 0 0 ] [ 2 0 ] ] initial_weights = [ 1 3 ] } } ]"
		" inputs = [ \"centroid:pixels\" ] outputs = [ \"centroid:centroid-offset\" \"centroid:flux\" \"centroid:validity\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, pixels, sizeof(pixels)); init_raw_buffer(&output, centroid, sizeof(centroid));
	init_raw_buffer(&flux_output, flux, sizeof(flux)); init_raw_buffer(&validity_output, valid, sizeof(valid));
	input.header.seq = 81;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 3) == 0);
	assert(centroid[0] == 1.5f && centroid[1] == 0.0f && flux[0] == 4.0f && valid[0]);
	assert(output.header.seq == 81 && flux_output.header.seq == 81 && validity_output.header.seq == 81);
	pixels[1] = NAN;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 3) == 0);
	assert(!valid[0] && !isfinite(flux[0]));
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_corrector_allocation(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1800];
	float command[1] = { 1.0f }, commands[2] = { 71.0f, 71.0f }, feedback[1] = { 71.0f };
	struct raw_test_buffer input, output, telemetry;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &telemetry.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = allocate plugin = \"%s\""
		" label = corrector-allocation-f32 config = { controller_command_count = 1 stage_command_counts = [ 1 1 ]"
		" update_periods = [ 1 2 ] command_projection = [ 1 1 ] realization_projection = [ 0.5 0.5 ]"
		" section_count = 1 initial_coefficients = [ 1 0 0 0 0 1 0 0 0 0 ] command_limits = [ [ -2 -2 ] [ 2 2 ] ] command_schema = org.example.vector/1  slew_limits = null } } ]"
		" inputs = [ \"allocate:controller-command\" ] outputs = [ \"allocate:commands\" \"allocate:controller-constraint-feedback\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, command, sizeof(command)); init_raw_buffer(&output, commands, sizeof(commands)); init_raw_buffer(&telemetry, feedback, sizeof(feedback));
	input.header.seq = 91;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(commands[0] == 1.0f && commands[1] == 0.5f && feedback[0] == 0.25f);
	command[0] = NAN; input.header.seq = 92;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) < 0);
	assert(commands[0] == 1.0f && commands[1] == 0.5f && feedback[0] == 0.25f && output.header.seq == 0 && telemetry.header.seq == 0);
	command[0] = 2.0f;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(commands[0] == 2.0f && commands[1] == 0.5f && feedback[0] == 0.75f);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(commands[0] == 2.0f && commands[1] == 1.0f && feedback[0] == 0.5f);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_shack_summary_and_weighted_image(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1800];
	float slopes[4] = { 3, 4, 0, 0 }, flux[2] = { 2, 6 }, summary[8] = { 0 };
	bool valid[2] = { true, true };
	struct raw_test_buffer input, flux_input, valid_input, output;
	struct spa_buffer *inputs[] = { &input.buffer, &flux_input.buffer, &valid_input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = summary plugin = \"%s\""
		" label = shack-hartmann-summary-f32 config = { subaperture_count = 2 } } ]"
		" inputs = [ \"summary:slopes\" \"summary:flux\" \"summary:validity\" ] outputs = [ \"summary:summary\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, slopes, sizeof(slopes)); init_raw_buffer(&flux_input, flux, sizeof(flux));
	init_raw_buffer(&valid_input, valid, sizeof(valid)); init_raw_buffer(&output, summary, sizeof(summary));
	input.header.seq = 101;
	assert(spa_fgn_graph_activate(graph) == 0); assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(summary[0] == 2 && summary[1] == 2 && summary[2] == 4 && summary[6] == 1.5f && summary[7] == 2.0f && output.header.seq == 101);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = weighted plugin = \"%s\""
		" label = shack-hartmann-weighted-centroid-f32 config = { image_size = [ 1 2 ]  image_schema = pipewireao/calibrated-pixels-f32/1"
		" subaperture_size = [ 1 2 ]  subaperture_count = 1 initial_subaperture_origins = [ [ 0 0 ] ]"
		" coordinate_scale = 1 pixel_threshold = 0 flux_threshold = 0 initial_weights = [ [ 1 3 ] ]  reference_slopes = null  active = null } } ]"
		" inputs = [ \"weighted:image\" ] outputs = [ \"weighted:slopes\" \"weighted:flux\" \"weighted:validity\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float pixels[2] = { 1, 1 }, measured[2] = { 71, 71 }, weighted_flux[1] = { 71 };
	bool weighted_valid[1] = { false };
	struct raw_test_buffer flux_output, valid_output;
	struct spa_buffer *weighted_outputs[] = { &output.buffer, &flux_output.buffer, &valid_output.buffer };
	init_raw_buffer(&input, pixels, sizeof(pixels)); init_raw_buffer(&output, measured, sizeof(measured));
	init_raw_buffer(&flux_output, weighted_flux, sizeof(weighted_flux)); init_raw_buffer(&valid_output, weighted_valid, sizeof(weighted_valid));
	input.header.seq = 102;
	assert(spa_fgn_graph_activate(graph) == 0); assert(spa_fgn_graph_process(graph, inputs, 1, weighted_outputs, 3) == 0);
	assert(weighted_flux[0] == 4 && weighted_valid[0] && isfinite(measured[0]) && measured[1] == 0);
	assert(output.header.seq == 102 && flux_output.header.seq == 102 && valid_output.header.seq == 102);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_scc_residual_and_reconstruction(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1600];
	float difference[3] = { 1, 2, 3 }, residual[2] = { 71, 71 }, fraction[1] = { 71 };
	bool upstream[3] = { true, true, true }, selected_valid[2] = { false, false };
	uint8_t pair_status[1] = { 1 };
	struct raw_test_buffer input, validity_input, status_input, output, validity_output, fraction_output;
	struct spa_buffer *inputs[] = { &input.buffer, &validity_input.buffer, &status_input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &validity_output.buffer, &fraction_output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = residual plugin = \"%s\""
		" label = scc-pixel-residual-f32 config = { pixel_count = 3 mask = [ true false true ]"
		" initial_reference_image = [ 0.5 0 -0.25 ] minimum_valid_fraction = 0.5 } } ]"
		" inputs = [ \"residual:difference\" \"residual:difference-validity\" \"residual:pair-status\" ]"
		" outputs = [ \"residual:selected-residuals\" \"residual:selected-validity\" \"residual:valid-fraction\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, difference, sizeof(difference)); init_raw_buffer(&validity_input, upstream, sizeof(upstream));
	init_raw_buffer(&status_input, pair_status, sizeof(pair_status)); init_raw_buffer(&output, residual, sizeof(residual));
	init_raw_buffer(&validity_output, selected_valid, sizeof(selected_valid)); init_raw_buffer(&fraction_output, fraction, sizeof(fraction));
	input.header.seq = 111;
	assert(spa_fgn_graph_activate(graph) == 0); assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 3) == 0);
	assert(residual[0] == 0.5f && residual[1] == 3.25f && selected_valid[0] && selected_valid[1] && fraction[0] == 1);
	pair_status[0] = 0; input.header.seq = 112;
	res = spa_fgn_graph_process(graph, inputs, 3, outputs, 3);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res == -ENODATA);
#endif
	assert(output.chunk.size == 0 && validity_output.chunk.size == 0 && fraction_output.chunk.size == 0);
	assert(residual[0] == 0.5f && residual[1] == 3.25f && output.header.seq == 0);
	pair_status[0] = 1; upstream[2] = false;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 3) == 0);
	assert(residual[0] == 0.5f && residual[1] == 0 && selected_valid[0] && !selected_valid[1] && fraction[0] == 0.5f);
	upstream[0] = false; input.header.seq = 113;
	res = spa_fgn_graph_process(graph, inputs, 3, outputs, 3);
#ifdef SPA_FGN_SAMPLE_REJECTED
	assert(res == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
#else
	assert(res == -ENODATA);
#endif
	assert(output.chunk.size == 0 && validity_output.chunk.size == 0 && fraction_output.chunk.size == 0);
	/* JFG computes complete-pair diagnostic outputs even when validity is insufficient. */
	assert(residual[0] == 0 && residual[1] == 0 && !selected_valid[0] && !selected_valid[1] && fraction[0] == 0);
	assert(output.header.seq == 0 && fraction_output.header.seq == 0);
	upstream[0] = true;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 3) == 0);
	assert(residual[0] == 0.5f && residual[1] == 0 && fraction[0] == 0.5f && output.header.seq == 113);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = reconstruct plugin = \"%s\""
		" label = dense-vector-reconstructor-f32 config = {"
		" input_schema = pipewireao/scc-selected-pixel-residuals-f32/1 output_schema = pipewireao/controller-residual-error-f32/1"
		" reconstructor_schema = pipewireao/scc-reconstructor-f32/1 output_count = 2 input_count = 3"
		" initial_reconstructor = [ 1 2 3 -1 0.5 0.25 ] } } ]"
		" inputs = [ \"reconstruct:ordered-input\" ] outputs = [ \"reconstruct:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float selected[3] = { 1, 2, 4 }, error[2] = { 71, 71 };
	init_raw_buffer(&input, selected, sizeof(selected)); init_raw_buffer(&output, error, sizeof(error));
	input.header.seq = 113;
	assert(spa_fgn_graph_activate(graph) == 0); assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(error[0] == 17 && error[1] == 1 && output.header.seq == 113);
	selected[2] = 3.4028234663852886e38f; input.header.seq = 114;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) < 0);
	/* Dense reconstruction retains computed output on numerical rejection, as JFG does. */
	assert(isinf(error[0]) && isfinite(error[1]) && output.header.seq == 0);
	selected[2] = 4; input.header.seq = 115;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(error[0] == 17 && error[1] == 1 && output.header.seq == 115);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_whitened_pyramid(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	uint16_t pixels[16] = { 1, 2, 0, 0, 3, 4 };
	float fit[25] = { [1] = 1, [16] = 1, 1, 1, 1, [24] = 2 };
	float result[8] = { 0 }, expected[] = { 2, 6, 2, 8, 2, 6, 2, 8 };
	struct raw_test_buffer input, parameter, output;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = sensor plugin = \"%s\""
		" label = pyramid-whitening-u16-f32 config = { image_size = [ 4 4 ]"
		" pupil_size = [ 2 2 ] pupil_origins = [ [ 0 0 ] [ 0 2 ] [ 2 0 ] [ 2 2 ] ]"
		" output_schema = org.example.signal/1 calibration_schema = org.example.fit/1 } } ]"
		" inputs = [ \"sensor:raw\" \"sensor:whitening\" ] outputs = [ \"sensor:differences\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, pixels, sizeof(pixels));
	init_raw_buffer(&output, result, sizeof(result));
	init_raw_buffer(&parameter, fit, sizeof(fit));
	input.header.seq = 31;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(output.header.seq == 31 && memcmp(result, expected, sizeof(expected)) == 0);
	fit[1] = NAN;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	memset(result, 0, sizeof(result));
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(memcmp(result, expected, sizeof(expected)) == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_fixed_zero(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1024];
	float active[] = { 1, -2, 3 }, command[5] = { NAN, NAN, NAN, NAN, NAN };
	float expected[] = { 1, 0, -2, 0, 3 };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = dm plugin = \"%s\""
		" label = fixed-zero-vdm-to-pdm-f32 config = { physical_count = 5 fixed_sites = [ 4 2 ]"
		" input_schema = org.example.active/1 output_schema = org.example.physical/1 } } ]"
		" inputs = [ \"dm:active\" ] outputs = [ \"dm:demanded\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, active, sizeof(active));
	init_raw_buffer(&output, command, sizeof(command));
	input.header.seq = 32;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(output.header.seq == 32 && memcmp(command, expected, sizeof(expected)) == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_compact_reconstruction(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float x = 2.0f, y = -1.0f;
	/* U, V, sparse weight, input offset, L, right factor, grid offset */
	float fit[] = { 2, 3, -1, 0, 4, 5, 0 };
	struct raw_test_buffer input, parameter, output;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = project plugin = \"%s\""
		" label = compact-reconstructor-f32 config = { channels = 1 side = 1"
		" grid = 1 rank = 1 sparse = 1 modes = 1 outputs = 1"
		" initial_reconstructor = null input_schema = org.example.signal/1"
		" output_schema = org.example.command/1 reconstructor_schema = org.example.fit/1 } } ]"
		" inputs = [ \"project:ordered-input\" \"project:reconstructor\" ]"
		" outputs = [ \"project:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, &x, sizeof(x));
	init_raw_buffer(&output, &y, sizeof(y));
	init_raw_buffer(&parameter, fit, sizeof(fit));
	input.header.seq = 19;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0 && y == 0.0f);
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) ==
		SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(y == 50.0f && output.header.seq == 19);
	fit[3] = 1;
	assert(spa_fgn_graph_update_parameter(graph, 1, &parameter.buffer) < 0);
	x = 1.0f;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0 && y == 25.0f);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_piston_correction(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2048];
	float y[] = { 1, 2, -3 }, u[] = { 3, 0, 1 }, x[] = { 2, -1 }, result[3] = { 0 };
	struct raw_test_buffer increment, adopted, signals, output;
	struct spa_buffer *inputs[] = {
		&increment.buffer, &adopted.buffer, NULL, &signals.buffer, NULL
	};
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = guard plugin = \"%s\""
		" label = neighbour-regularization-f32 config = { widths = [ 1 2 1 ]"
		" indices = [ 1 0 2 1 ] initial_calibration = [ 1 0.25 0.75 1 2 1 2 ]"
		" increment_schema = org.example.increment/1 adopted_schema = org.example.command/1"
		" calibration_schema = org.example.weights/1 } }"
		" { type = ndarray name = modes plugin = \"%s\""
		" label = differential-piston-f32 config = { actuators = 3 measurements = 2 modes = 2"
		" increment_schema = org.example.increment/1 measurement_schema = org.example.signal/1"
		" calibration_schema = org.example.modes/1"
		" initial_calibration = [ 2 -1 1 3 1 0 0 1 -1 -1 1 0 0 0 1 0 ] } } ]"
		" links = [ { output = \"guard:output\" input = \"modes:increment\" } ]"
		" inputs = [ \"guard:increment\" \"guard:adopted\" \"guard:calibration\""
		" \"modes:measurements\" \"modes:calibration\" ] outputs = [ \"modes:output\" ] }",
		plugin, plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&increment, y, sizeof(y));
	init_raw_buffer(&adopted, u, sizeof(u));
	init_raw_buffer(&signals, x, sizeof(x));
	init_raw_buffer(&output, result, sizeof(result));
	increment.header.seq = 73;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 5, outputs, 1) == 0);
	assert(result[0] == 2 && result[1] == -6 && result[2] == -1 && output.header.seq == 73);
	x[1] = NAN;
	increment.header.seq = 74;
	assert(spa_fgn_graph_process(graph, inputs, 5, outputs, 1) == SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
	assert(result[0] == 2 && result[1] == -6 && result[2] == -1 && output.header.seq == 0 && output.chunk.size == 0);
	x[1] = 0;
	increment.header.seq = 75;
	assert(spa_fgn_graph_process(graph, inputs, 5, outputs, 1) == 0);
	assert(result[0] == 3 && result[1] == -3 && result[2] == -1 && output.header.seq == 75);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

/* Independent prediction of the three target means in test_piston_correction. */
static void test_neighbour_means(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1024];
	float target[] = { 4, 2, -2 }, means[3] = { 0 };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = mean plugin = \"%s\""
		" label = local-filter-bank-f32 config = { input_count = 3"
		" widths = [ 1 2 1 ] ranks = [ 1 1 1 ] indices = [ 1 0 2 1 ]"
		" initial_coefficients = [ 1 0.25 0.75 1 ] input_schema = org.example.target/1"
		" output_schema = org.example.prediction/1 coefficient_schema = org.example.weights/1 } } ]"
		" inputs = [ \"mean:ordered-input\" \"mean:coefficients\" ] outputs = [ \"mean:output\" ] }",
		plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, target, sizeof(target));
	init_raw_buffer(&output, means, sizeof(means));
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(means[0] == 2 && means[1] == -0.5f && means[2] == 2);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
