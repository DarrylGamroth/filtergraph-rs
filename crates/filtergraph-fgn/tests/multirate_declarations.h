/* SPDX-License-Identifier: MIT */

static void test_exposure_mean(const char *plugin)
{
	enum { modes = 48 };
	const char *residual_schema = "pipewireao/controller-residual-error-f32/1";
	const struct spa_fgn_format *format;
	struct spa_fgn_graph *graph = NULL;
	float residual[modes], command[modes];
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	char config[2048];
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = exposure plugin = \"%s\""
		" label = exposure-mean-f32 config = { extent = %d schema = %s"
		" fast_period_ns = 400000 slow_period_ns = 1000000 exposure_ns = 1000000"
		" rate = [ 1000 1 ] } }"
		" { type = ndarray name = controller plugin = \"%s\""
		" label = leaky-integrator-f32 config = { extent = %d initial_state = 8.0"
		" input_schema = %s output_schema = pipewireao/controller-command-f32/1"
		" rate = [ 1000 1 ] } props = { gain = 0.5 pole = 0.5 } } ]"
		" links = [ { output = \"exposure:mean\" input = \"controller:input\" } ]"
		" inputs = [ \"exposure:input\" ] outputs = [ \"controller:output\" ] }",
		plugin, modes, residual_schema, plugin, modes, residual_schema);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 0, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE &&
		format->n_dimensions == 1 && format->shape[0] == modes &&
		format->rate_num == 2500 && format->rate_denom == 1 &&
		strcmp(format->schema, residual_schema) == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 0, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE &&
		format->n_dimensions == 1 && format->shape[0] == modes &&
		format->rate_num == 1000 && format->rate_denom == 1);

	init_raw_buffer(&input, residual, sizeof(residual));
	init_raw_buffer(&output, command, sizeof(command));
	for (size_t mode = 0; mode < modes; mode++)
		command[mode] = 71.0f;
	assert(spa_fgn_graph_activate(graph) == 0);

	/* The split tick 2 contributes to exposures 0 and 1. Missing tick 5
	 * invalidates exposure 2. The controller adopts only published vectors. */
	for (uint64_t tick = 0; tick < 10; tick++) {
		static const float integrator_positive[] = { 6.0f, 11.0f, 26.0f };
		static const float integrator_negative[] = { 2.0f, -7.0f, -24.0f };
		if (tick == 5)
			continue;
		input.header.seq = tick;
		input.header.pts = 1000000 + tick * 400000;
		for (size_t mode = 0; mode < modes; mode++)
			residual[mode] = (mode % 2 == 0 ? 5.0f : -5.0f) * (float)tick;

		if (tick == 2) {
			/* Reject before completing either part of a split tick. */
			residual[modes - 1] = NAN;
			assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == -EINVAL);
			assert(output.chunk.size == 0 && command[0] == 71.0f);
			residual[modes - 1] = -10.0f;
		}

		res = spa_fgn_graph_process(graph, inputs, 1, outputs, 1);
		if (res < 0)
			fprintf(stderr, "exposure graph tick %llu failed: %s (%d)\n",
				(unsigned long long)tick, strerror(-res), res);
		assert(res >= 0);
		if (tick == 2 || tick == 4 || tick == 9) {
			size_t publication = tick == 2 ? 0 : tick == 4 ? 1 : 2;
			assert(output.chunk.size == sizeof(command));
			assert(output.header.seq == (publication == 2 ? 3 : publication));
			assert(output.header.offset == 0 && output.header.pts == SPA_TIME_INVALID);
			assert(output.header.flags == (SPA_META_HEADER_FLAG_MARKER |
				(publication == 2 ? SPA_META_HEADER_FLAG_DISCONT : 0)));
			for (size_t mode = 0; mode < modes; mode++)
				assert(command[mode] == (mode % 2 == 0 ?
					integrator_positive[publication] : integrator_negative[publication]));
		} else {
			assert(output.chunk.size == 0);
			assert(command[0] == (tick < 2 ? 71.0f : tick < 4 ? 6.0f : 11.0f));
		}
	}
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
