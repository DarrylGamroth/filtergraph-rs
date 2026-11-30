/* SPDX-License-Identifier: MIT */

/* Included after the graph-host test's shared buffer helpers. */
static void test_leaky_rejection_and_reset(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2048];
	float values[2] = { 2.0f, -2.0f }, result[2] = { -123.0f, -123.0f };
	struct raw_test_buffer input, output;
	struct spa_buffer *inputs[] = { &input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = control plugin = \"%s\""
		" label = leaky-integrator-f32 config = { extent = 2 initial_state = 1.25"
		" input_schema = pipewireao/controller-residual-error-f32/1"
		" output_schema = pipewireao/controller-command-f32/1 }"
		" props = { gain = 0.5 pole = 0.75 } } ]"
		" inputs = [ \"control:input\" ] outputs = [ \"control:output\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&output, result, sizeof(result));
	input.header.seq = 10;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) ==
		SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(result[0] == 1.9375f && result[1] == -0.0625f);
	assert(output.header.seq == 10);
	values[1] = NAN;
	input.header.seq = 11;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == -EINVAL);
	assert(result[0] == 1.9375f && result[1] == -0.0625f);
	assert(output.chunk.size == 0 && output.header.seq == 0);
	values[1] = -2.0f;
	input.header.seq = 12;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(result[0] == 2.453125f && result[1] == -1.046875f);
	assert(output.chunk.size == sizeof(result) && output.header.seq == 12);
	assert(spa_fgn_graph_reset(graph) == 0);
	input.header.seq = 13;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(result[0] == 1.9375f && result[1] == -0.0625f);
	assert(output.header.seq == 13);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_modal_lqg(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1400];
	float residual[2] = { 3.0f, 4.0f }, applied[2] = { 1.0f, -1.0f };
	float command[2] = { 71.0f, 71.0f };
	uint8_t valid = 1;
	struct raw_test_buffer residual_buffer, applied_buffer, valid_buffer, output, parameter;
	struct spa_buffer *inputs[] = {
		&residual_buffer.buffer, &applied_buffer.buffer, &valid_buffer.buffer, NULL,
	};
	struct spa_buffer *outputs[] = { &output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = lqg plugin = \"%s\""
		" label = modal-lqg-f32 config = { mode_count = 2"
		" initial_coefficients = [ 0.5 0.25  0 0  0 0  0 0  0 0  0 0"
		"                          1 1  0 0  1 2  0 0  1 -1 ] } } ]"
		" inputs = [ \"lqg:residual\" \"lqg:applied-command\" \"lqg:measurement-valid\""
		"            \"lqg:coefficients\" ] outputs = [ \"lqg:command\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&residual_buffer, residual, sizeof(residual));
	init_raw_buffer(&applied_buffer, applied, sizeof(applied));
	init_raw_buffer(&valid_buffer, &valid, sizeof(valid));
	init_raw_buffer(&output, command, sizeof(command));
	residual_buffer.header.seq = 101;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 2.0f && command[1] == 6.0f);
	assert(output.header.seq == 101);

	residual[0] = 9.0f;
	residual[1] = NAN;
	applied[1] = NAN;
	residual_buffer.header.seq = 102;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == -EINVAL);
	assert(command[0] == 2.0f && command[1] == 6.0f);
	assert(output.chunk.size == 0 && output.header.seq == 0);
	valid = 0;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 1.0f && command[1] == 1.5f);
	assert(output.header.seq == 102);

	valid = 1;
	residual_buffer.header.seq = 103;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == -EINVAL);
	assert(command[0] == 1.0f && command[1] == 1.5f);
	assert(output.chunk.size == 0 && output.header.seq == 0);
	residual[0] = 3.0f;
	residual[1] = 4.0f;
	applied[1] = -1.0f;
	residual_buffer.header.seq = 104;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 2.0f && command[1] == 6.0f);
	assert(output.header.seq == 104);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 3.0f && command[1] == 7.5f);

	/* The sparse native ndarray parameter packs all eleven coefficients of
	 * each mode together. The chosen gains distinguish layout and reset. */
	float coefficients[22] = {
		0.5f, 0, 0, 0, 0, 0, 1, 0, 3, 0, 1,
		0.25f, 0, 0, 0, 0, 0, 1, 0, -2, 0, -1,
	};
	init_raw_buffer(&parameter, coefficients, sizeof(coefficients));
	residual_buffer.header.seq = 105;
	assert(spa_fgn_graph_update_parameter(graph, 3, &parameter.buffer) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(command[0] == 6.0f && command[1] == -6.0f);
	assert(output.header.seq == 105);

	coefficients[21] = INFINITY;
	assert(spa_fgn_graph_update_parameter(graph, 3, &parameter.buffer) < 0);
	valid = 0;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 3.0f && command[1] == -1.5f);
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == 0);
	assert(command[0] == 0.0f && command[1] == 0.0f);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
