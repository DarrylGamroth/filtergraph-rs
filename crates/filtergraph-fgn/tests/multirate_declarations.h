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

static struct spa_fgn_graph *new_exposure_controller(const char *plugin,
		const char *coefficients, const char *outputs,
		const char *matcher_config, const char *controller_config)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2300];
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = match plugin = \"%s\""
		" label = exposure-match-f32 config = { residual_extent = 1 command_extent = 1"
		" validity_extent = 1 residual_schema = pipewireao/controller-residual-error-f32/1"
		" command_schema = pipewireao/applied-modal-command-f32/1"
		" validity_schema = pipewireao/modal-measurement-valid-bool/1 rate = [ 1000 1 ] %s } }"
		" { type = ndarray name = lqg plugin = \"%s\""
		" label = modal-lqg-f32 config = { mode_count = 1 rate = [ 1000 1 ]"
		" initial_coefficients = [ %s ] %s } } ]"
		" links = [ { output = \"match:matched-residual\" input = \"lqg:residual\" }"
		" { output = \"match:matched-applied-command\" input = \"lqg:applied-command\" }"
		" { output = \"match:matched-validity\" input = \"lqg:measurement-valid\" } ]"
		" inputs = [ \"match:residual\" \"match:applied-command\" \"match:validity\" ]"
		" outputs = [ %s ] }", plugin, matcher_config, plugin,
		coefficients, controller_config, outputs);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	return graph;
}

static void test_exposure_match(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	const char *node_name;
	const struct spa_fgn_port_info *info;
	const struct spa_fgn_format *format;
	float residual = 10.0f, applied = 99.0f, command = 71.0f;
	float matched_residual = 71.0f, matched_applied = 71.0f;
	uint8_t valid = 2, matched_valid = 0;
	struct raw_test_buffer residual_in, applied_in, valid_in;
	struct raw_test_buffer residual_out, applied_out, valid_out, command_out;
	struct spa_buffer *inputs[] = { NULL, NULL, NULL };
	struct spa_buffer *outputs[] = {
		&residual_out.buffer, &applied_out.buffer, &valid_out.buffer, &command_out.buffer,
	};
	graph = new_exposure_controller(plugin, "0.5 0 0 0 0 0 1 0 1 0 1",
			"\"match:matched-residual\" \"match:matched-applied-command\""
			" \"match:matched-validity\" \"lqg:command\"", "", "");
	for (uint32_t port = 0; port < 3; port++) {
		assert(spa_fgn_graph_get_port_info(graph, SPA_DIRECTION_INPUT, port, &node_name, &info) == 0);
		assert(strcmp(node_name, "match") == 0);
		assert(info->flags == SPA_FGN_PORT_FLAG_OPTIONAL && info->n_metas == 5);
		assert(spa_fgn_graph_get_port_info(graph, SPA_DIRECTION_OUTPUT, port, &node_name, &info) == 0);
		assert(strcmp(node_name, "match") == 0);
		assert(info->flags == SPA_FGN_PORT_FLAG_CONDITIONAL && info->n_metas == 5);
		assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, port, &format) == 0);
		assert(format->rate_num == 1000 && format->rate_denom == 1 && format->shape[0] == 1);
	}
	init_raw_buffer(&residual_in, &residual, sizeof(residual));
	init_raw_buffer(&applied_in, &applied, sizeof(applied));
	init_raw_buffer(&valid_in, &valid, sizeof(valid));
	init_raw_buffer(&residual_out, &matched_residual, sizeof(matched_residual));
	init_raw_buffer(&applied_out, &matched_applied, sizeof(matched_applied));
	init_raw_buffer(&valid_out, &matched_valid, sizeof(matched_valid));
	init_raw_buffer(&command_out, &command, sizeof(command));

	struct spa_meta_exposure_timing exposure = {
		.flags = SPA_META_EXPOSURE_START_VALID | SPA_META_EXPOSURE_DURATION_VALID,
		.clock = SPA_META_CLOCK_MODEL, .start_nsec = 700, .duration_nsec = 1000,
	};
	struct spa_meta_exposure_timing matched_exposure = { 0 }, command_exposure = { 0 };
	struct spa_meta_electrical_trigger trigger = {
		.flags = SPA_META_RECORD_VALID, .classification = SPA_META_TRIGGER_HIGH,
	};
	struct spa_meta_electrical_trigger matched_trigger = { 0 };
	struct spa_meta residual_in_metas[] = {
		residual_in.meta, { SPA_META_ExposureTiming, sizeof(exposure), &exposure },
	};
	struct spa_meta residual_out_metas[] = {
		residual_out.meta, { SPA_META_ExposureTiming, sizeof(matched_exposure), &matched_exposure },
	};
	struct spa_meta command_out_metas[] = {
		command_out.meta, { SPA_META_ExposureTiming, sizeof(command_exposure), &command_exposure },
	};
	struct spa_meta applied_in_metas[] = {
		applied_in.meta, { SPA_META_ElectricalTrigger, sizeof(trigger), &trigger },
	};
	struct spa_meta applied_out_metas[] = {
		applied_out.meta, { SPA_META_ElectricalTrigger, sizeof(matched_trigger), &matched_trigger },
	};
	residual_in.buffer.metas = residual_in_metas;
	residual_in.buffer.n_metas = 2;
	residual_out.buffer.metas = residual_out_metas;
	residual_out.buffer.n_metas = 2;
	command_out.buffer.metas = command_out_metas;
	command_out.buffer.n_metas = 2;
	applied_in.buffer.metas = applied_in_metas;
	applied_in.buffer.n_metas = 2;
	applied_out.buffer.metas = applied_out_metas;
	assert(spa_fgn_graph_activate(graph) == 0);

	/* Capture the first residual, even when a duplicate arrives with different data. */
	residual_in.header.seq = applied_in.header.seq = valid_in.header.seq = 10;
	residual_in.header.pts = 100;
	residual_in.header.offset = 7;
	residual_in.header.flags = SPA_META_HEADER_FLAG_MARKER;
	inputs[0] = &residual_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(residual_out.chunk.size == 0 && command_out.chunk.size == 0 && command == 71.0f);
	residual = 97.0f;
	residual_in.header.pts = 900;
	exposure.start_nsec = 900;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0 && command == 71.0f);

	/* Malformed Bool8 rejects the entire batch. The next applied value must win. */
	inputs[0] = NULL;
	inputs[1] = &applied_in.buffer;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == -EINVAL);
	assert(command_out.chunk.size == 0);
	applied = 2.0f;
	applied_in.header.pts = 110;
	inputs[2] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0);

	/* Complete 10 before storing 11. Absent output fact storage allows partial
	 * arrivals and rejects a matching callback before it consumes the window. */
	residual = 20.0f;
	residual_in.header = (struct spa_meta_header) { .seq = 11, .pts = 200 };
	residual_in.buffer.n_metas = 1;
	valid_in.header.pts = 120;
	valid = 1;
	inputs[0] = &residual_in.buffer;
	inputs[1] = NULL;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == -ENOENT);
	assert(applied_out.chunk.size == 0 && command_out.chunk.size == 0 && command == 71.0f);
	applied_out.buffer.n_metas = 2;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(matched_residual == 10.0f && matched_applied == 2.0f && matched_valid == 1);
	assert(command_out.chunk.size == sizeof(command) && command == 8.0f);
	assert(residual_out.header.seq == 10 && applied_out.header.seq == 10 && valid_out.header.seq == 10);
	assert(residual_out.header.pts == 100 && applied_out.header.pts == 110 && valid_out.header.pts == 120);
	assert(residual_out.header.offset == 7 && residual_out.header.flags == SPA_META_HEADER_FLAG_MARKER);
	assert(matched_exposure.start_nsec == 700 && matched_exposure.duration_nsec == 1000);
	assert(command_out.header.pts == 100 && command_exposure.start_nsec == 700);
	assert(matched_trigger.flags == SPA_META_RECORD_VALID && matched_trigger.classification == SPA_META_TRIGGER_HIGH);

	/* Matched false validity invokes prediction once. Missing validity invokes neither path. */
	applied_in.header = (struct spa_meta_header) { .seq = 11, .pts = 210 };
	applied_in.buffer.n_metas = 1;
	applied = NAN;
	valid = 0;
	valid_in.header = (struct spa_meta_header) { .seq = 11, .pts = 220 };
	inputs[0] = NULL;
	inputs[1] = &applied_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 4.0f);
	assert(command_out.header.seq == 11 && matched_valid == 0);
	assert(matched_exposure.flags == 0 && matched_trigger.flags == 0);
	valid_in.header.flags = SPA_META_HEADER_FLAG_DISCONT;
	inputs[0] = &residual_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0 && command == 4.0f);
	valid_in.header.flags = 0;

	residual_in.header.seq = applied_in.header.seq = 12;
	residual = 999.0f;
	inputs[0] = &residual_in.buffer;
	inputs[2] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0 && command == 4.0f);
	for (size_t port = 0; port < 3; port++)
		inputs[port] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0 && command == 4.0f);

	residual_in.header.seq = applied_in.header.seq = valid_in.header.seq = 13;
	residual = 18.0f;
	applied = 6.0f;
	valid = 1;
	inputs[0] = &residual_in.buffer;
	inputs[1] = &applied_in.buffer;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 12.0f);
	assert(command_out.header.seq == 13 && command_out.header.flags == SPA_META_HEADER_FLAG_DISCONT);
	inputs[0] = inputs[1] = NULL;
	valid_in.header.seq = 12;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == 0 && command == 12.0f);

	assert(spa_fgn_graph_reset(graph) == 0);
	residual_in.header.seq = applied_in.header.seq = 12;
	residual = 5.0f;
	applied = 1.0f;
	inputs[0] = &residual_in.buffer;
	inputs[1] = &applied_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 4) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 4.0f);
	assert(command_out.header.seq == 12 && command_out.header.flags == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_acquisition_exposure_match(const char *plugin)
{
	/* Matcher outputs are internal. The controller must receive acquisition
	 * identity across the links even when only its command is exposed. */
	struct spa_fgn_graph *graph = new_exposure_controller(plugin,
			"0.5 0 0 0 0 0 1 0 1 0 1", "\"lqg:command\"", "match = acquisition buffer_depth = 2",
			"reset_on_acquisition_generation = residual");
	for (uint32_t port = 0; port < 3; port++) {
		const char *node_name;
		const struct spa_fgn_port_info *info;
		bool supports_identity = false;
		assert(spa_fgn_graph_get_port_info(graph, SPA_DIRECTION_INPUT, port, &node_name, &info) == 0);
		for (uint32_t i = 0; i < info->n_metas; i++) {
			if (info->metas[i].type == SPA_META_AcquisitionIdentity) {
				assert(!(info->metas[i].flags & SPA_META_REQUIREMENT_REQUIRED));
				supports_identity = true;
			}
		}
		assert(supports_identity);
	}
	float residual = 10.0f, applied = 2.0f, command = 71.0f;
	uint8_t valid = 1;
	struct raw_test_buffer residual_in, applied_in, valid_in, command_out;
	struct raw_test_buffer *ports[] = { &residual_in, &applied_in, &valid_in, &command_out };
	struct spa_meta_acquisition_identity identities[4] = { 0 };
	struct spa_meta metas[4][2];
	struct spa_buffer *inputs[] = { &residual_in.buffer, &applied_in.buffer, &valid_in.buffer };
	struct spa_buffer *outputs[] = { &command_out.buffer };
	init_raw_buffer(&residual_in, &residual, sizeof(residual));
	init_raw_buffer(&applied_in, &applied, sizeof(applied));
	init_raw_buffer(&valid_in, &valid, sizeof(valid));
	init_raw_buffer(&command_out, &command, sizeof(command));
	for (size_t port = 0; port < 4; port++) {
		metas[port][0] = ports[port]->meta;
		metas[port][1] = (struct spa_meta) {
			SPA_META_AcquisitionIdentity, sizeof(identities[port]), &identities[port],
		};
		ports[port]->buffer.metas = metas[port];
		ports[port]->buffer.n_metas = 2;
		if (port < 3) {
			identities[port] = (struct spa_meta_acquisition_identity) {
				.flags = SPA_META_RECORD_VALID, .domain = { 1 }, .generation = 4, .sequence = 40,
			};
			ports[port]->header.seq = 100 + 10 * port;
			ports[port]->header.pts = 200 + 10 * port;
		}
	}
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 8.0f);
	assert(command_out.header.seq == 100 && command_out.header.pts == 200);
	assert(identities[3].generation == 4 && identities[3].sequence == 40);

	/* A next-generation sample with a smaller Header sequence arrives with
	 * the older generation's last participant. The older match finishes
	 * with existing state before the newer generation reaches the controller. */
	for (size_t port = 0; port < 3; port++)
		identities[port].sequence = 41;
	residual_in.header.seq = 101;
	inputs[2] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == 0 && command == 8.0f);
	identities[0].generation = 5;
	identities[0].sequence = 1;
	residual_in.header.seq = 1;
	inputs[1] = NULL;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 12.0f);
	assert(command_out.header.seq == 101 && identities[3].generation == 4);
	identities[0].generation = 4;
	identities[0].sequence = 999;
	residual_in.header.flags = SPA_META_HEADER_FLAG_DISCONT;
	inputs[2] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == 0 && command == 12.0f);
	identities[0].generation = 5;
	identities[0].sequence = 1;
	residual_in.header.flags = 0;

	/* Complete generation 5 and verify that discontinuity alone does not
	 * reset the next exposure. Per-port Headers have independent sequences. */
	for (size_t port = 1; port < 3; port++) {
		identities[port].generation = 5;
		identities[port].sequence = 1;
	}
	inputs[0] = NULL;
	inputs[1] = &applied_in.buffer;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 8.0f);
	assert(command_out.header.seq == 1 && identities[3].generation == 5);
	assert(command_out.header.flags & SPA_META_HEADER_FLAG_DISCONT);
	for (size_t port = 0; port < 3; port++)
		identities[port].sequence = 2;
	valid_in.header.flags = SPA_META_HEADER_FLAG_DISCONT;
	inputs[0] = &residual_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 12.0f);
	assert(command_out.header.flags & SPA_META_HEADER_FLAG_DISCONT);

	/* The first complete match of generation 6 cannot publish through the
	 * controller with missing output storage. Its successor still resets. */
	for (size_t port = 0; port < 3; port++) {
		identities[port].generation = 6;
		identities[port].sequence = 1;
	}
	valid_in.header.flags = 0;
	command_out.buffer.n_metas = 1;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == -ENOENT);
	assert(command_out.chunk.size == 0 && command == 12.0f);
	command_out.buffer.n_metas = 2;
	for (size_t port = 0; port < 3; port++)
		identities[port].sequence = 2;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 8.0f);
	assert(identities[3].generation == 6 && identities[3].sequence == 2);
	/* A rejected same-generation publication must leave controller state at 8. */
	for (size_t port = 0; port < 3; port++)
		identities[port].sequence = 3;
	command_out.buffer.n_metas = 1;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == -ENOENT);
	assert(command_out.chunk.size == 0 && command == 8.0f);
	command_out.buffer.n_metas = 2;
	for (size_t port = 0; port < 3; port++)
		identities[port].sequence = 4;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 12.0f);

	/* Two residuals can lead the other ports. A single callback supplies the
	 * oldest one's missing contributors and begins another later exposure. */
	inputs[1] = inputs[2] = NULL;
	for (uint64_t sequence = 5; sequence <= 6; sequence++) {
		identities[0].sequence = sequence;
		residual_in.header.seq = 400 + sequence;
		residual = 10.0f * (sequence - 4);
		assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
		assert(command_out.chunk.size == 0 && command == 12.0f);
	}
	identities[0].sequence = 7;
	residual_in.header.seq = 407;
	residual = 30.0f;
	identities[1].sequence = identities[2].sequence = 5;
	inputs[1] = &applied_in.buffer;
	inputs[2] = &valid_in.buffer;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && command == 14.0f);
	assert(command_out.header.seq == 405 && identities[3].sequence == 5);
	inputs[0] = NULL;
	for (uint64_t sequence = 6; sequence <= 7; sequence++) {
		identities[1].sequence = identities[2].sequence = sequence;
		assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
		assert(command_out.chunk.size == sizeof(command));
		assert(command == (sequence == 6 ? 25.0f : 40.5f));
		assert(command_out.header.seq == 400 + sequence && identities[3].sequence == sequence);
	}

	/* An unidentified arrival must reach the matcher and retire the staged exposure. */
	identities[0].sequence = 8;
	inputs[0] = &residual_in.buffer;
	inputs[1] = inputs[2] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == 0);
	inputs[0] = NULL;
	inputs[1] = &applied_in.buffer;
	applied_in.buffer.n_metas = 1;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == 0);
	inputs[2] = &valid_in.buffer;
	applied_in.buffer.n_metas = 2;
	identities[1].sequence = identities[2].sequence = 8;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == 0 && command == 40.5f);

	inputs[0] = &residual_in.buffer;
	for (uint32_t port = 0; port < 3; port++)
		identities[port].sequence = 9;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	assert(command_out.chunk.size == sizeof(command) && identities[3].sequence == 9);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

/* The fast graph publishes completed exposures. The slow graph can receive
 * its sensor and that publication in different native process callbacks. */
static void test_multirate_exposure_controller(const char *plugin)
{
	struct spa_fgn_graph *fast = NULL;
	struct spa_fgn_graph *slow = new_exposure_controller(plugin,
			"0.5 0 0 0 1 0 0.5 0 -1 0 1", "\"lqg:command\"", "", "");
	char config[1024];
	int len = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = exposure plugin = \"%s\""
		" label = exposure-mean-f32 config = { extent = 1 rate = [ 1000 1 ]"
		" schema = pipewireao/applied-modal-command-f32/1 fast_period_ns = 400000"
		" slow_period_ns = 1000000 exposure_offset_ns = 100000 exposure_ns = 800000 } } ]"
		" inputs = [ \"exposure:input\" ] outputs = [ \"exposure:mean\" ] }", plugin);
	assert(len > 0 && (size_t)len < sizeof(config));
	assert(spa_fgn_graph_new(config, &fast) == 0);

	const struct spa_fgn_format *fast_in, *fast_out, *slow_in;
	assert(spa_fgn_graph_get_port_format(fast, SPA_DIRECTION_INPUT, 0, &fast_in) == 0);
	assert(spa_fgn_graph_get_port_format(fast, SPA_DIRECTION_OUTPUT, 0, &fast_out) == 0);
	assert(spa_fgn_graph_get_port_format(slow, SPA_DIRECTION_INPUT, 1, &slow_in) == 0);
	assert(fast_in->rate_num == 2500 && fast_in->rate_denom == 1);
	assert(fast_out->rate_num == 1000 && fast_out->rate_denom == 1);
	assert(slow_in->rate_num == fast_out->rate_num && slow_in->rate_denom == fast_out->rate_denom);
	assert(strcmp(slow_in->schema, fast_out->schema) == 0);

	float applied, mean, residual = 7.0f, command = 0.0f;
	uint8_t valid = 1;
	struct raw_test_buffer tick_buf, mean_buf, residual_buf, valid_buf, command_buf;
	init_raw_buffer(&tick_buf, &applied, sizeof(applied));
	init_raw_buffer(&mean_buf, &mean, sizeof(mean));
	init_raw_buffer(&residual_buf, &residual, sizeof(residual));
	init_raw_buffer(&valid_buf, &valid, sizeof(valid));
	init_raw_buffer(&command_buf, &command, sizeof(command));
	struct spa_buffer *fast_inputs[] = { &tick_buf.buffer }, *fast_outputs[] = { &mean_buf.buffer };
	struct spa_buffer *slow_inputs[] = { &residual_buf.buffer, NULL, &valid_buf.buffer };
	struct spa_buffer *slow_outputs[] = { &command_buf.buffer };
	assert(spa_fgn_graph_activate(fast) == 0);
	assert(spa_fgn_graph_activate(slow) == 0);

	residual_buf.header.seq = valid_buf.header.seq = 0;
	assert(spa_fgn_graph_process(slow, slow_inputs, 3, slow_outputs, 1) == 0);
	assert(command_buf.chunk.size == 0 && command == 0.0f);
	const float expected_means[] = { 3.0f, 13.0f, 23.0f, 33.0f };
	const float residuals[] = { 7.0f, 19.0f, NAN, 35.0f };
	const float expected_commands[] = { -2.0f, -3.5f, -1.75f, -1.0f };
	uint64_t publications = 0;
	for (uint64_t tick = 0; tick < 10; tick++) {
		applied = (float)(4 * tick);
		tick_buf.header.seq = tick;
		assert(spa_fgn_graph_process(fast, fast_inputs, 1, fast_outputs, 1) == 0);
		if (mean_buf.chunk.size == 0)
			continue;
		uint64_t k = mean_buf.header.seq;
		assert(k == publications && k < 4 && mean == expected_means[k]);
		slow_inputs[0] = NULL;
		slow_inputs[1] = &mean_buf.buffer;
		slow_inputs[2] = NULL;
		assert(spa_fgn_graph_process(slow, slow_inputs, 3, slow_outputs, 1) == 0);
		if (k > 0) {
			assert(command_buf.chunk.size == 0 && command == expected_commands[k-1]);
			residual_buf.header.seq = valid_buf.header.seq = k;
			residual = residuals[k];
			valid = (k != 2);
			slow_inputs[0] = &residual_buf.buffer;
			slow_inputs[1] = NULL;
			slow_inputs[2] = &valid_buf.buffer;
			assert(spa_fgn_graph_process(slow, slow_inputs, 3, slow_outputs, 1) == 0);
		}
		assert(command_buf.chunk.size == sizeof(command) && command_buf.header.seq == k);
		assert(command == expected_commands[k]);
		publications++;
	}
	assert(publications == 4);
	assert(spa_fgn_graph_deactivate(slow) == 0);
	assert(spa_fgn_graph_deactivate(fast) == 0);
	spa_fgn_graph_free(slow);
	spa_fgn_graph_free(fast);
}
