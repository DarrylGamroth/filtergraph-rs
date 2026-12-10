/* SPDX-License-Identifier: MIT */
/* Current JFG physical-reference snapshot and finite-only validity contracts. */
static void test_scientific_contract_declarations(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[2200];
	float residual[3] = { 2, -3, 0.25f }, compensated[3] = { 71, 71, 71 };
	float physical[3] = { 73, 73, 73 }, offset[3] = { 1, -2, 0.5f };
	float q[6] = { 1, 2, -1, 0.5f, -2, 3 }, c[6] = { 1, -0.5f, 2, 1, -1, 3 };
	struct raw_test_buffer input, output, physical_output, offset_buffer, q_buffer, c_buffer;
	struct spa_buffer *inputs[] = { &input.buffer, NULL, NULL, NULL };
	struct spa_buffer *outputs[] = { &output.buffer, &physical_output.buffer };
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = reference plugin = \"%s\" label = physical-offset-reference-f32"
		" config = { residual_count = 3 physical_count = 3 mode_count = 2 reference_sign = -1"
		" residual_schema = org.example.residual/1 physical_schema = org.example.physical/1"
		" physical_to_modes_schema = org.example.q/1 modes_to_reference_schema = org.example.c/1 } } ]"
		" inputs = [ \"reference:reconstructed-residual\" \"reference:offset\" \"reference:physical-to-modes\" \"reference:modes-to-reference\" ]"
		" outputs = [ \"reference:compensated-residual\" \"reference:physical-offset\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	init_raw_buffer(&input, residual, sizeof(residual)); init_raw_buffer(&output, compensated, sizeof(compensated));
	init_raw_buffer(&physical_output, physical, sizeof(physical)); init_raw_buffer(&offset_buffer, offset, sizeof(offset));
	init_raw_buffer(&q_buffer, q, sizeof(q)); init_raw_buffer(&c_buffer, c, sizeof(c)); input.header.seq = 901;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 2) == 0);
	assert(compensated[0] == 2 && physical[0] == 0);
	struct spa_fgn_parameter_update updates[] = {
		{ .input_port = 2, .buffer = &q_buffer.buffer },
		{ .input_port = 3, .buffer = &c_buffer.buffer },
		{ .input_port = 1, .buffer = &offset_buffer.buffer },
	};
	assert(spa_fgn_graph_set_parameters(graph, updates, 3) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 2) == SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(compensated[0] == 8.5f && compensated[1] == -2 && compensated[2] == -21.25f);
	assert(physical[0] == 1 && physical[1] == -2 && physical[2] == 0.5f);
	assert(output.header.seq == 901 && physical_output.header.seq == 901);
	offset[0] = NAN; assert(spa_fgn_graph_update_parameter(graph, 1, &offset_buffer.buffer) < 0);
	residual[0] = NAN; input.header.seq = 902;
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 2) < 0);
	assert(compensated[0] == 8.5f && physical[0] == 1 && output.header.seq == 0 && physical_output.header.seq == 0);
	residual[0] = 2; assert(spa_fgn_graph_reset(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 2) == 0);
	assert(compensated[0] == 8.5f && physical[0] == 1 && output.header.seq == 902);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);

	res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = finite plugin = \"%s\" label = pixel-validity-f32"
		" config = { extent = 6 input_schema = org.example.adu/1 } } ]"
		" inputs = [ \"finite:input\" ] outputs = [ \"finite:validity\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float pixels[6] = { 0, -0.0f, -3.5f, NAN, INFINITY, -INFINITY };
	uint8_t validity[6] = { 0 };
	init_raw_buffer(&input, pixels, sizeof(pixels)); init_raw_buffer(&output, validity, sizeof(validity));
	input.header.seq = 911;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 1) == 0);
	assert(validity[0] && validity[1] && validity[2] && !validity[3] && !validity[4] && !validity[5]);
	assert(output.header.seq == 911);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

static void test_acquisition_chopped_declaration(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[1200];
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = chopped plugin = \"%s\" label = chopped-image-difference-f32"
		" config = { pixel_count = 2 trigger_high_is_fringed = true input_schema = org.example.adu/1 require_acquisition_identity = true } } ]"
		" inputs = [ \"chopped:image\" \"chopped:input-validity\" ]"
		" outputs = [ \"chopped:difference\" \"chopped:output-validity\" \"chopped:pair-status\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config)); assert(spa_fgn_graph_new(config, &graph) == 0);
	float image[2] = { 10, 20 }, difference[2] = { 71, 71 };
	uint8_t valid[2] = { 1, 1 }, output_validity[2] = { 1, 1 }, status[1] = { 99 };
	struct spa_meta_acquisition_identity acquisition = { .flags = SPA_META_RECORD_VALID,
        .domain = { 1 }, .generation = 1 };
    struct spa_meta_exposure_timing exposure = { .flags = SPA_META_EXPOSURE_DURATION_VALID,
        .duration_nsec = 20 };
    struct spa_meta_optical_chopping optical = { .flags = SPA_META_RECORD_VALID };
    struct spa_meta metas[4];
	struct raw_test_buffer input, validity_input, output, validity_output, status_output;
	struct spa_buffer *inputs[] = { &input.buffer, &validity_input.buffer };
	struct spa_buffer *outputs[] = { &output.buffer, &validity_output.buffer, &status_output.buffer };
	init_raw_buffer(&input, image, sizeof(image)); init_raw_buffer(&validity_input, valid, sizeof(valid));
	init_raw_buffer(&output, difference, sizeof(difference)); init_raw_buffer(&validity_output, output_validity, sizeof(output_validity));
	init_raw_buffer(&status_output, status, sizeof(status));
	metas[0] = input.meta;
    metas[1] = (struct spa_meta){ SPA_META_AcquisitionIdentity, sizeof(acquisition), &acquisition };
    metas[2] = (struct spa_meta){ SPA_META_ExposureTiming, sizeof(exposure), &exposure };
    metas[3] = (struct spa_meta){ SPA_META_OpticalChopping, sizeof(optical), &optical };
    input.buffer.metas = metas; input.buffer.n_metas = 4;
    struct spa_meta output_metas[3][4];
    struct spa_meta_acquisition_identity output_identity[3] = { 0 };
    struct spa_meta_exposure_timing output_exposure[3] = { 0 };
    struct spa_meta_optical_chopping output_optical[3] = { 0 };
    for (size_t i = 0; i < 3; i++) {
        output_metas[i][0] = outputs[i]->metas[0];
        output_metas[i][1] = (struct spa_meta){ SPA_META_AcquisitionIdentity, sizeof(output_identity[i]), &output_identity[i] };
        output_metas[i][2] = (struct spa_meta){ SPA_META_ExposureTiming, sizeof(output_exposure[i]), &output_exposure[i] };
        output_metas[i][3] = (struct spa_meta){ SPA_META_OpticalChopping, sizeof(output_optical[i]), &output_optical[i] };
        outputs[i]->metas = output_metas[i]; outputs[i]->n_metas = 4;
    }
    assert(spa_fgn_graph_activate(graph) == 0);
	const uint64_t sequences[] = { 1, 2, 4, 5, 6, 7, 8 };
	const uint32_t kinds[] = { SPA_META_OPTICAL_FRINGED, SPA_META_OPTICAL_UNFRINGED,
        SPA_META_OPTICAL_FRINGED, SPA_META_OPTICAL_UNFRINGED, SPA_META_OPTICAL_MIXED,
        SPA_META_OPTICAL_FRINGED, SPA_META_OPTICAL_UNFRINGED };
	const uint8_t statuses[] = { 0, 1, 0, 1, 0, 0, 1 };
	for (size_t i = 0; i < sizeof(sequences)/sizeof(sequences[0]); i++) {
		input.header.seq = sequences[i]; image[0] = (float)sequences[i];
		acquisition.sequence = sequences[i];
        optical.classification = kinds[i];
        input.header.dts_offset = -41;
		assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 3) == 0);
		assert(status[0] == statuses[i] && output_validity[0] == statuses[i]);
		assert(output.header.seq == sequences[i]);
		assert(output.header.dts_offset == -41 && validity_output.header.dts_offset == -41 &&
				status_output.header.dts_offset == -41);
	}
	float retained_difference = difference[0];
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 3) < 0);
	assert(difference[0] == retained_difference && status[0] == 1 && output.header.seq == 0);
	assert(spa_fgn_graph_reset(graph) == 0);
	input.header.seq = 1; acquisition.generation = 2; acquisition.sequence = 1;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 3) == 0 && status[0] == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0); spa_fgn_graph_free(graph);
}

struct chopped_detector_frame {
	struct raw_test_buffer raw;
	struct spa_meta metas[6];
	struct spa_meta_acquisition_identity identity;
	struct spa_meta_exposure_timing exposure;
	struct spa_meta_reference_timestamp reference;
	struct spa_meta_optical_chopping optical;
	struct spa_meta_electrical_trigger trigger;
};

static void init_chopped_detector_frame(struct chopped_detector_frame *frame,
		void *data, uint32_t bytes)
{
	memset(frame, 0, sizeof(*frame));
	init_raw_buffer(&frame->raw, data, bytes);
	frame->metas[0] = frame->raw.meta;
	frame->metas[1] = (struct spa_meta){ SPA_META_AcquisitionIdentity,
		sizeof(frame->identity), &frame->identity };
	frame->metas[2] = (struct spa_meta){ SPA_META_ExposureTiming,
		sizeof(frame->exposure), &frame->exposure };
	frame->metas[3] = (struct spa_meta){ SPA_META_ReferenceTimestamp,
		sizeof(frame->reference), &frame->reference };
	frame->metas[4] = (struct spa_meta){ SPA_META_OpticalChopping,
		sizeof(frame->optical), &frame->optical };
	frame->metas[5] = (struct spa_meta){ SPA_META_ElectricalTrigger,
		sizeof(frame->trigger), &frame->trigger };
	frame->raw.buffer.metas = frame->metas;
	frame->raw.buffer.n_metas = SPA_N_ELEMENTS(frame->metas);
}

static void assert_chopped_detector_metadata(const struct chopped_detector_frame *input,
		const struct chopped_detector_frame *output)
{
	const struct spa_meta_header *source = &input->raw.header;
	const struct spa_meta_header *header = &output->raw.header;

	assert(header->flags == (source->flags & ~SPA_META_HEADER_FLAG_CORRUPTED));
	assert(header->seq == source->seq && header->offset == source->offset &&
		header->pts == source->pts);
	assert(spa_acquisition_identity_equal(&input->identity, &output->identity));
	assert(output->exposure.flags == SPA_META_EXPOSURE_DURATION_VALID);
	assert(output->exposure.duration_nsec == input->exposure.duration_nsec);
	assert(output->exposure.clock == 0 && output->exposure.start_nsec == 0);
	for (size_t i = 3; i < SPA_N_ELEMENTS(output->metas); i++)
		assert(spa_meta_bytes_zero(output->metas[i].data, output->metas[i].size));
}

static void test_chopped_detector_declaration(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	const char *node_name;
	const struct spa_fgn_port_info *port;
	const struct spa_fgn_format *format;
	char config[1200];
	int res = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = chopped plugin = \"%s\""
		" label = chopped-detector-difference-f32"
		" config = { image_size = [ 2 3 ] input_schema = org.example.adu/1 } } ]"
		" inputs = [ \"chopped:image\" ]"
		" outputs = [ \"chopped:difference\" \"chopped:pair-status\" ] }", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_n_inputs(graph) == 1 && spa_fgn_graph_get_n_outputs(graph) == 2);
	assert(spa_fgn_graph_get_port_info(graph, SPA_DIRECTION_INPUT, 0, &node_name, &port) == 0);
	size_t required = 0;
	for (size_t i = 0; i < port->n_metas; i++) {
		const struct spa_meta_requirement *meta = &port->metas[i];
		bool expected = meta->type == SPA_META_AcquisitionIdentity ||
			meta->type == SPA_META_ExposureTiming ||
			meta->type == SPA_META_OpticalChopping;
		assert(meta->flags == (expected ? SPA_META_REQUIREMENT_REQUIRED : 0));
		required += expected;
	}
	assert(required == 3);
	for (uint32_t i = 0; i < 2; i++) {
		assert(spa_fgn_graph_get_port_info(graph, SPA_DIRECTION_OUTPUT, i, &node_name, &port) == 0);
		bool has_identity = false, has_exposure = false;
		for (size_t j = 0; j < port->n_metas; j++) {
			has_identity |= port->metas[j].type == SPA_META_AcquisitionIdentity;
			has_exposure |= port->metas[j].type == SPA_META_ExposureTiming;
		}
		assert(has_identity && has_exposure);
	}
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 0, &format) == 0);
	assert(strcmp(format->schema, "org.example.adu/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 0, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2);
	assert(format->shape[0] == 2 && format->shape[1] == 3);
	assert(strcmp(format->schema, "pipewireao/scc-chopped-image-difference-f32/1") == 0);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_OUTPUT, 1, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_U8 && format->n_dimensions == 1);
	assert(format->shape[0] == 1);
	assert(strcmp(format->schema, "pipewireao/scc-chopped-difference-status-u8/1") == 0);

	float image[6] = { 10, NAN, 0, -FLT_MAX, 3, 0 };
	const float fringed[6] = { 17, 2, INFINITY, FLT_MAX, -2, FLT_TRUE_MIN };
	float difference[6], retained[6];
	uint8_t status = 99;
	struct chopped_detector_frame input, output[2];
	struct spa_buffer *inputs[] = { &input.raw.buffer };
	struct spa_buffer *outputs[] = { &output[0].raw.buffer, &output[1].raw.buffer };
	init_chopped_detector_frame(&input, image, sizeof(image));
	init_chopped_detector_frame(&output[0], difference, sizeof(difference));
	init_chopped_detector_frame(&output[1], &status, sizeof(status));
	input.raw.header = (struct spa_meta_header){
		.flags = SPA_META_HEADER_FLAG_DISCONT,
		.offset = UINT32_MAX, .pts = INT64_MIN + 1, .seq = UINT64_MAX - 3,
	};
	input.identity = (struct spa_meta_acquisition_identity){
		.flags = SPA_META_RECORD_VALID, .domain = { [0] = 0x93, [15] = 0x69 },
		.generation = UINT64_MAX, .sequence = UINT64_MAX - 4,
	};
	input.exposure = (struct spa_meta_exposure_timing){
		.flags = SPA_META_EXPOSURE_START_VALID | SPA_META_EXPOSURE_DURATION_VALID,
		.clock = SPA_META_CLOCK_MODEL, .start_nsec = INT64_MIN, .duration_nsec = UINT64_MAX,
	};
	input.reference = (struct spa_meta_reference_timestamp){
		.clock = SPA_META_CLOCK_TAI, .timestamp_nsec = UINT64_MAX - 1, .duration_nsec = UINT64_MAX,
	};
	input.optical = (struct spa_meta_optical_chopping){
		.flags = SPA_META_RECORD_VALID, .classification = SPA_META_OPTICAL_UNFRINGED,
	};
	input.trigger = (struct spa_meta_electrical_trigger){
		.flags = SPA_META_RECORD_VALID, .classification = SPA_META_TRIGGER_HIGH,
	};
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(status == 0);
	for (size_t i = 0; i < SPA_N_ELEMENTS(difference); i++)
		assert(isnan(difference[i]));
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert_chopped_detector_metadata(&input, &output[i]);

	memcpy(image, fringed, sizeof(image));
	input.identity.sequence++;
	input.raw.header.seq++;
	input.raw.header.offset--;
	input.raw.header.pts = INT64_MAX;
	input.raw.header.flags = SPA_META_HEADER_FLAG_MARKER;
	input.optical.classification = SPA_META_OPTICAL_FRINGED;
	input.trigger.classification = SPA_META_TRIGGER_LOW;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(status == 1 && output[0].raw.chunk.size == sizeof(difference) &&
		output[1].raw.chunk.size == sizeof(status));
	assert(difference[0] == 7 && isnan(difference[1]) && isnan(difference[2]));
	assert(isnan(difference[3]) && difference[4] == -5 && difference[5] == FLT_TRUE_MIN);
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert_chopped_detector_metadata(&input, &output[i]);

	memcpy(retained, difference, sizeof(retained));
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) < 0);
	assert(status == 1 && memcmp(difference, retained, sizeof(retained)) == 0);
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert(output[i].raw.chunk.size == 0 && output[i].raw.header.seq == 0);

	input.identity.sequence++;
	input.raw.header.seq++;
	input.raw.header.pts = SPA_TIME_INVALID;
	input.raw.header.flags = 0;
	input.optical.classification = SPA_META_OPTICAL_UNFRINGED;
	image[0] = 4;
	uint32_t exposure_flags = input.exposure.flags;
	uint64_t duration = input.exposure.duration_nsec;
	input.exposure.flags = SPA_META_EXPOSURE_START_VALID;
	input.exposure.duration_nsec = 0;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) < 0);
	assert(status == 1 && memcmp(difference, retained, sizeof(retained)) == 0);
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert(output[i].raw.chunk.size == 0 && output[i].raw.header.seq == 0);

	input.exposure.flags = exposure_flags;
	input.exposure.duration_nsec = duration;
	input.raw.buffer.n_metas--;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(status == 1 && difference[0] == 13);
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert_chopped_detector_metadata(&input, &output[i]);

	input.identity.sequence++;
	input.raw.header.seq = UINT64_MAX;
	input.raw.header.flags = SPA_META_HEADER_FLAG_CORRUPTED;
	input.optical.classification = SPA_META_OPTICAL_FRINGED;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(status == 0);
	for (size_t i = 0; i < SPA_N_ELEMENTS(difference); i++)
		assert(isnan(difference[i]));
	for (size_t i = 0; i < SPA_N_ELEMENTS(output); i++)
		assert_chopped_detector_metadata(&input, &output[i]);

	input.identity.sequence++;
	input.raw.header.flags = 0;
	input.optical.classification = SPA_META_OPTICAL_UNFRINGED;
	assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
	assert(status == 0 && isnan(difference[0]));

	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
