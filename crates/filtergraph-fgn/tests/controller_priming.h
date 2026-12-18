/* SPDX-License-Identifier: MIT */

#include <spa/param/props.h>
#include <spa/pod/parser.h>
#include <spa/pod/iter.h>

static bool controller_bool(struct spa_fgn_graph *graph, const char *name)
{
	uint8_t data[4096];
	struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(data, sizeof(data));
	struct spa_pod_parser parser;
	struct spa_pod_frame values;
	const struct spa_pod_prop *params;
	struct spa_pod *props;
	struct spa_pod *value;
	const char *key;
	bool primed;

	assert(spa_fgn_graph_get_props(graph, &builder, &props) == 1);
	params = spa_pod_find_prop(props, NULL, SPA_PROP_params);
	assert(params != NULL);
	spa_pod_parser_pod(&parser, &params->value);
	assert(spa_pod_parser_push_struct(&parser, &values) == 0);
	while (spa_pod_parser_get_string(&parser, &key) == 0) {
		assert(spa_pod_parser_get_pod(&parser, &value) == 0);
		if (strcmp(key, name) == 0) {
			assert(spa_pod_get_bool(value, &primed) == 0);
			return primed;
		}
	}
	abort();
}

static int set_controller_bool(struct spa_fgn_graph *graph, const char *name, bool value)
{
	uint8_t data[256];
	struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(data, sizeof(data));
	struct spa_pod_frame object, values;

	spa_pod_builder_push_object(&builder, &object, SPA_TYPE_OBJECT_Props, SPA_PARAM_Props);
	spa_pod_builder_prop(&builder, SPA_PROP_params, 0);
	spa_pod_builder_push_struct(&builder, &values);
	spa_pod_builder_add(&builder, SPA_POD_String(name), SPA_POD_Bool(value), 0);
	spa_pod_builder_pop(&builder, &values);
	return spa_fgn_graph_set_props(graph, spa_pod_builder_pop(&builder, &object));
}

#ifdef SPA_FGN_MEASUREMENT_SOURCE_SUPPORTED
struct priming_metadata {
	struct spa_meta_acquisition_identity identity;
	struct spa_meta_exposure_timing timing;
	struct spa_meta_reference_timestamp reference;
	struct spa_meta records[4];
};

static void priming_metadata_init(struct priming_metadata *sample, struct raw_test_buffer *buffer)
{
	*sample = (struct priming_metadata) {
		.identity = { .flags = SPA_META_RECORD_VALID, .domain = { 1 }, .generation = 1 },
		.timing = { .flags = SPA_META_EXPOSURE_DURATION_VALID, .duration_nsec = 10000 },
		.records = {
			buffer->meta,
			{ SPA_META_AcquisitionIdentity, sizeof(sample->identity), &sample->identity },
			{ SPA_META_ExposureTiming, sizeof(sample->timing), &sample->timing },
			{ SPA_META_ReferenceTimestamp, sizeof(sample->reference), &sample->reference },
		},
	};
	buffer->buffer.metas = sample->records;
	buffer->buffer.n_metas = SPA_N_ELEMENTS(sample->records);
}

static void test_sensor_priming(const char *plugin, bool pyramid)
{
	struct spa_fgn_graph *graph = NULL;
	struct raw_test_buffer image, command;
	struct priming_metadata acquisition, publication;
	float pixels[16] = { 0 }, value = 0;
	struct spa_buffer *outputs[] = { &command.buffer };
	const char *sensor_label = pyramid ? "pyramid-pupil-image-f32" : "shack-hartmann-image-f32";
	const char *measurement = pyramid ? "reconstruction-pixels" : "slopes";
	const char *sensor_config = pyramid
		? "{ image_size=[4 4] pupil_size=[2 2] pupil_origins=[[0 0] [0 2] [2 0] [2 2]]"
		  " pupil_mask=[true false false false] rate=[1000 1] }"
		: "{ image_size=[2 4] image_schema=test.detector/1 subaperture_size=[2 2]"
		  " subaperture_count=2 coordinate_scale=1 pixel_threshold=0 flux_threshold=0"
		  " active=[false true] initial_subaperture_origins=null reference_slopes=null rate=[1000 1] }";
	const char *schemas = pyramid
		? "input_schema=pipewireao/pyramid-reconstruction-pixels-f32/1 reconstructor_schema=pipewireao/pwfs-reconstructor-f32/1"
		: "input_schema=pipewireao/shack-hartmann-slopes-f32/1 reconstructor_schema=pipewireao/shwfs-reconstructor-f32/1";
	const char *parameters = pyramid ?
		"\"sensor:pupil-origins\" \"sensor:pupil-mask\"" :
		"\"sensor:subaperture-origins\" \"sensor:coordinates\" \"sensor:reference-slopes\""
		" \"sensor:thresholds\" \"sensor:active\"";
	struct spa_buffer *inputs[7] = { &image.buffer };
	const uint32_t n_inputs = pyramid ? 4 : 7;
	char config[4096];
	int result = snprintf(config, sizeof(config),
		"{ nodes=["
		" { type=ndarray name=sensor plugin=\"%s\" label=%s config=%s }"
		" { type=ndarray name=reconstruct plugin=\"%s\" label=dense-vector-reconstructor-f32"
		" config={ input_count=4 output_count=1 %s initial_reconstructor=[1 0 0 0]"
		" output_schema=pipewireao/controller-residual-error-f32/1 rate=[1000 1] } }"
		" { type=ndarray name=controller plugin=\"%s\" label=leaky-integrator-f32"
		" measurement-source=sensor config={ extent=1 initial_state=0 prime_on_input=input"
		" input_schema=pipewireao/controller-residual-error-f32/1"
		" output_schema=pipewireao/controller-command-f32/1 rate=[1000 1] } props={ closed=false } } ]"
		" links=[{ output=\"sensor:%s\" input=\"reconstruct:ordered-input\" }"
		" { output=\"reconstruct:output\" input=\"controller:input\" }]"
		" inputs=[\"sensor:image\" %s \"reconstruct:reconstructor\"] outputs=[\"controller:output\"] }",
		plugin, sensor_label, sensor_config, plugin, schemas,
		plugin, measurement, parameters);
	assert(result > 0 && (size_t)result < sizeof(config));
	result = spa_fgn_graph_new(config, &graph);
	if (result < 0)
		fprintf(stderr, "%s priming fixture: %s (%d)\n", sensor_label, strerror(-result), result);
	assert(result == 0);
	init_raw_buffer(&image, pixels, pyramid ? sizeof(pixels) : sizeof(float)*8);
	init_raw_buffer(&command, &value, sizeof(value));
	priming_metadata_init(&acquisition, &image);
	priming_metadata_init(&publication, &command);
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_prepare_process_thread(graph) == 0);
	for (uint64_t seq = 1; seq <= 5; seq++) {
		memset(pixels, 0, sizeof(pixels));
		if (pyramid) {
			if (seq == 2 || seq == 5)
				for (uint32_t i = 0; i < SPA_N_ELEMENTS(pixels); i++)
					pixels[i] = 2.0f;
			else if (seq != 3)
				pixels[1] = 2.0f;
		} else if (seq == 1) {
			pixels[0] = pixels[1] = 2.0f;
		} else if (seq != 3) {
			pixels[2] = pixels[3] = 2.0f;
		}
		image.header.seq = acquisition.identity.sequence = seq;
		result = spa_fgn_graph_process(graph, inputs, n_inputs, outputs, 1);
		if (result < 0)
			fprintf(stderr, "%s priming sample %llu: %s (%d)\n", sensor_label,
					(unsigned long long)seq, strerror(-result), result);
		assert(result >= 0);
		assert(controller_bool(graph, "controller:closed.primed") ==
				(seq == 2 || seq == 5 || (seq == 4 && !pyramid)));
		assert(!controller_bool(graph, "controller:closed"));
		assert(value == 0);
	}
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_scc_rejection_withdraws_priming(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	struct raw_test_buffer difference, validity, pair, command;
	struct priming_metadata acquisition, publication;
	float pixels[] = { 2.0f }, value = 0;
	uint8_t valid = 1, status = 1;
	struct spa_buffer *inputs[] = { &difference.buffer, &validity.buffer, &pair.buffer, NULL, NULL, NULL };
	struct spa_buffer *outputs[] = { &command.buffer };
	char config[4096];
	int result = snprintf(config, sizeof(config),
		"{ nodes=[ { type=ndarray name=scc plugin=\"%s\" label=scc-pixel-residual-f32"
		" config={pixel_count=1 mask=[true] initial_reference_image=[0] minimum_valid_fraction=1} }"
		" { type=ndarray name=reconstruct plugin=\"%s\" label=dense-vector-reconstructor-f32"
		" config={ input_count=1 output_count=1 initial_reconstructor=[1]"
		" input_schema=pipewireao/scc-selected-pixel-residuals-f32/1"
		" output_schema=pipewireao/controller-residual-error-f32/1 reconstructor_schema=test.reconstructor/1 } }"
		" { type=ndarray name=controller plugin=\"%s\" label=leaky-integrator-f32"
		" config={ extent=1 initial_state=0 prime_on_input=input"
		" input_schema=pipewireao/controller-residual-error-f32/1"
		" output_schema=pipewireao/controller-command-f32/1 } props={closed=false} } ]"
		" links=[{ output=\"scc:selected-residuals\" input=\"reconstruct:ordered-input\" }"
		" { output=\"reconstruct:output\" input=\"controller:input\" }] "
		" inputs=[\"scc:difference\" \"scc:difference-validity\" \"scc:pair-status\" \"scc:reference-image\" \"scc:mask\" \"reconstruct:reconstructor\"]"
		" outputs=[\"controller:output\"] }", plugin, plugin, plugin);
	assert(result > 0 && (size_t)result < sizeof(config));
	result = spa_fgn_graph_new(config, &graph);
	if (result < 0)
		fprintf(stderr, "SCC rejection fixture: %s (%d)\n", strerror(-result), result);
	assert(result == 0);
	init_raw_buffer(&difference, pixels, sizeof(pixels));
	init_raw_buffer(&validity, &valid, sizeof(valid));
	init_raw_buffer(&pair, &status, sizeof(status));
	init_raw_buffer(&command, &value, sizeof(value));
	priming_metadata_init(&acquisition, &difference);
	priming_metadata_init(&publication, &command);
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_prepare_process_thread(graph) == 0);
	for (uint64_t seq = 1; seq <= 3; seq++) {
		status = seq == 2 ? 0 : 1;
		difference.header.seq = acquisition.identity.sequence = seq;
		assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, 1) ==
				(SPA_FGN_PROCESS_RESULT_PROPS_CHANGED |
				 (seq == 2 ? SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED : 0)));
		assert(controller_bool(graph, "controller:closed.primed") == (seq != 2));
		assert(!controller_bool(graph, "controller:closed"));
	}
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

static void test_independent_controller_retention(const char *plugin, bool preserve_acquisition)
{
	struct spa_fgn_graph *graph = NULL;
	struct raw_test_buffer left, right, combined, observation;
	struct priming_metadata left_sample, right_sample, output_sample, observation_sample;
	float residual = 1.0f, left_residual = 1.0f, command = 0.0f, observed = 0.0f;
	struct spa_buffer *inputs[] = { &left.buffer, &right.buffer };
	struct spa_buffer *outputs[] = { &combined.buffer, &observation.buffer };
	char config[4096];
	const char *format =
		"{ independent-inputs=true nodes=["
		" { type=ndarray name=left plugin=\"%s\" label=leaky-integrator-f32"
		" config={extent=1 initial_state=0.25 prime_on_input=input"
		" input_schema=pipewireao/controller-residual-error-f32/1 output_schema=test.command/1} props={closed=false} }"
		" { type=ndarray name=right plugin=\"%s\" label=leaky-integrator-f32"
		" config={extent=1 initial_state=0.5 prime_on_input=input"
		" input_schema=pipewireao/controller-residual-error-f32/1 output_schema=test.command/1} props={closed=false} }"
		" { type=ndarray name=combined plugin=\"%s\" label=vector-linear-combination-f32"
		" config={extent=1 schema=test.command/1 left_scale=1.0 right_scale=1.0} } ]"
		" links=[{output=\"left:output\" input=\"combined:left\" retain=true}"
		" {output=\"right:output\" input=\"combined:right\" retain=true}]"
		" inputs=[\"left:input\" \"right:input\"] outputs=[\"combined:output\" \"left:output\"] }";
	int res = snprintf(config, sizeof(config), format, plugin, plugin, plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	res = spa_fgn_graph_new(config, &graph);
	if (res < 0)
		fprintf(stderr, "independent controller fixture: %s (%d)\n", strerror(-res), res);
	assert(res == 0);
	init_raw_buffer(&left, &left_residual, sizeof(left_residual));
	init_raw_buffer(&right, &residual, sizeof(residual));
	init_raw_buffer(&combined, &command, sizeof(command));
	init_raw_buffer(&observation, &observed, sizeof(observed));
	priming_metadata_init(&left_sample, &left);
	priming_metadata_init(&right_sample, &right);
	priming_metadata_init(&output_sample, &combined);
	priming_metadata_init(&observation_sample, &observation);
	left_sample.identity.sequence = right_sample.identity.sequence = 1;
	right_sample.identity.domain[0] = 2;
	left_sample.reference = (struct spa_meta_reference_timestamp) {
		.clock = SPA_META_CLOCK_MONOTONIC, .timestamp_nsec = 10, .duration_nsec = 2,
	};
	right_sample.reference = (struct spa_meta_reference_timestamp) {
		.clock = SPA_META_CLOCK_MONOTONIC, .timestamp_nsec = 20, .duration_nsec = 2,
	};
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_prepare_process_thread(graph) == 0);
	inputs[0] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, SPA_N_ELEMENTS(outputs)) >= 0);
	assert(command == 0.5f);
	assert(combined.header.seq == 1);
	assert(combined.header.flags & SPA_META_HEADER_FLAG_MARKER);
	assert(output_sample.identity.flags == SPA_META_RECORD_VALID);
	assert(output_sample.identity.generation == 1);
	assert(output_sample.identity.sequence == 1);
	uint8_t domain[16];
	memcpy(domain, output_sample.identity.domain, sizeof(domain));
	assert(memcmp(domain, right_sample.identity.domain, sizeof(domain)) != 0);
	assert(output_sample.timing.flags == 0);
	assert(output_sample.reference.timestamp_nsec == 20);
	assert(!controller_bool(graph, "left:closed.primed"));
	assert(controller_bool(graph, "right:closed.primed"));
	inputs[0] = &left.buffer;
	inputs[1] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, SPA_N_ELEMENTS(outputs)) >= 0);
	assert(command == 0.75f);
	assert(combined.header.seq == 2);
	assert(output_sample.identity.sequence == 2);
	assert(output_sample.reference.timestamp_nsec == 10);
	assert(observation.chunk.size == sizeof(observed));
	if (preserve_acquisition) {
		assert(observation_sample.reference.clock == left_sample.reference.clock);
		assert(observation_sample.reference.timestamp_nsec == left_sample.reference.timestamp_nsec);
		assert(observation_sample.reference.duration_nsec == left_sample.reference.duration_nsec);
	} else {
		assert(observation_sample.reference.clock == 0);
	}
	assert(memcmp(domain, output_sample.identity.domain, sizeof(domain)) == 0);
	assert(controller_bool(graph, "left:closed.primed"));
	assert(controller_bool(graph, "right:closed.primed"));
	assert(set_controller_bool(graph, "right:closed", true) == 0);
	left_sample.identity.sequence++;
	assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, SPA_N_ELEMENTS(outputs)) >= 0);
	assert(controller_bool(graph, "right:closed"));
	assert(!controller_bool(graph, "right:closed.primed"));
	assert(!controller_bool(graph, "left:closed"));
	assert(command == 0.75f);
	assert(combined.header.seq == 3);
	assert(output_sample.identity.sequence == 3);
	inputs[0] = NULL;
	assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, SPA_N_ELEMENTS(outputs)) >= 0);
	assert(combined.chunk.size == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(set_controller_bool(graph, "right:closed", false) == 0);
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_prepare_process_thread(graph) == 0);
	inputs[0] = &left.buffer;
	inputs[1] = &right.buffer;
	left_sample.identity.sequence++;
	right_sample.identity.sequence++;
	right_sample.reference.timestamp_nsec = 30;
	assert(spa_fgn_graph_process(graph, inputs, SPA_N_ELEMENTS(inputs), outputs, SPA_N_ELEMENTS(outputs)) >= 0);
	assert(combined.header.seq == 1);
	assert(output_sample.identity.generation == 2);
	assert(output_sample.reference.timestamp_nsec == 30);
	assert(memcmp(domain, output_sample.identity.domain, sizeof(domain)) == 0);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

#endif

static void test_controller_priming(const char *plugin)
{
	struct spa_fgn_graph *graph = NULL;
	char config[4096];
	const char *controllers[] = { "left:closed.primed", "right:closed.primed" };
	struct test_buffer residual[2], command[2];
	struct spa_meta_acquisition_identity identity = {
		.flags = SPA_META_RECORD_VALID, .domain = { 1 }, .generation = 1,
	};
	struct spa_meta_exposure_timing exposure = {
		.flags = SPA_META_EXPOSURE_DURATION_VALID, .duration_nsec = 10000,
	};
	struct spa_meta metas[3];
	struct spa_meta command_metas[3];
	struct spa_meta_acquisition_identity command_identity = { 0 };
	struct spa_meta_exposure_timing command_exposure = { 0 };
	struct spa_buffer *inputs[] = { &residual[0].buffer, &residual[1].buffer };
	struct spa_buffer *outputs[] = { &command[0].buffer, &command[1].buffer };
	const char *description =
		"{ nodes = [ { type = ndarray name = left plugin = \"%s\" label = leaky-integrator-f32"
		" config = { extent = 2 initial_state = 0.0 prime_on_input = input"
		" input_schema = pipewireao/controller-residual-error-f32/1"
		" output_schema = pipewireao/controller-command-f32/1 } props = { closed = %s } }"
		" { type = ndarray name = right plugin = \"%s\" label = leaky-integrator-f32"
		" config = { extent = 2 initial_state = 0.0 prime_on_input = input"
		" input_schema = pipewireao/controller-residual-error-f32/1"
		" output_schema = pipewireao/controller-command-f32/1 } props = { closed = false } } ]"
		" inputs = [ \"left:input\" \"right:input\" ]"
		" outputs = [ \"left:output\" \"right:output\" ] }";
	int res = snprintf(config, sizeof(config), description, plugin, "true", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == -EINVAL);
	res = snprintf(config, sizeof(config), description, plugin, "false", plugin);
	assert(res > 0 && (size_t)res < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	uint32_t priming_declarations = 0;
	for (uint32_t index = 0; ; index++) {
		uint8_t data[1024];
		struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(data, sizeof(data));
		struct spa_pod *pod;
		const char *name;
		const struct spa_pod_prop *prop;

		res = spa_fgn_graph_enum_prop_info(graph, index, &builder, &pod);
		assert(res >= 0);
		if (res == 0)
			break;
		prop = spa_pod_find_prop(pod, NULL, SPA_PROP_INFO_name);
		assert(prop != NULL && spa_pod_get_string(&prop->value, &name) == 0);
		if (strcmp(name, controllers[0]) == 0 || strcmp(name, controllers[1]) == 0) {
			prop = spa_pod_find_prop(pod, NULL, SPA_PROP_INFO_type);
			assert(prop != NULL && (prop->flags & SPA_POD_PROP_FLAG_READONLY) != 0);
			assert(spa_pod_is_bool(&prop->value));
			priming_declarations++;
		}
	}
	assert(priming_declarations == 2);
	for (uint32_t i = 0; i < 2; i++) {
		init_buffer(&residual[i]);
		init_buffer(&command[i]);
		residual[i].values[0] = 3.0f;
		residual[i].values[1] = -2.0f;
		assert(!controller_bool(graph, controllers[i]));
	}
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(!controller_bool(graph, controllers[0]));
	assert(!controller_bool(graph, controllers[1]));

	metas[0] = residual[0].meta;
	metas[1] = (struct spa_meta){ SPA_META_AcquisitionIdentity, sizeof(identity), &identity };
	metas[2] = (struct spa_meta){ SPA_META_ExposureTiming, sizeof(exposure), &exposure };
	residual[0].buffer.metas = metas;
	residual[0].buffer.n_metas = 3;
	command_metas[0] = command[0].meta;
	command_metas[1] = (struct spa_meta){ SPA_META_AcquisitionIdentity, sizeof(command_identity), &command_identity };
	command_metas[2] = (struct spa_meta){ SPA_META_ExposureTiming, sizeof(command_exposure), &command_exposure };
	command[0].buffer.metas = command_metas;
	command[0].buffer.n_metas = 3;
	residual[0].header.flags = SPA_META_HEADER_FLAG_MARKER;
	residual[0].header.seq = identity.sequence = 1;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(controller_bool(graph, controllers[0]));
	assert(!controller_bool(graph, controllers[1]));
	assert(command[0].values[0] == 0.0f && command[0].values[1] == 0.0f);
	residual[0].header.seq = identity.sequence = 2;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);

	residual[0].header.flags = SPA_META_HEADER_FLAG_CORRUPTED;
	residual[0].header.seq = identity.sequence = 3;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(!controller_bool(graph, controllers[0]));
	residual[0].header.flags = 0;
	residual[0].header.seq = identity.sequence = 4;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(controller_bool(graph, controllers[0]));
	assert(set_controller_bool(graph, controllers[0], false) == -EPERM);
	assert(controller_bool(graph, controllers[0]));
	assert(spa_fgn_graph_deactivate(graph) == 0);
	assert(!controller_bool(graph, controllers[0]));
	assert(!controller_bool(graph, "left:closed"));
	assert(spa_fgn_graph_activate(graph) == 0);
	residual[0].header.seq = identity.sequence = 5;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(!controller_bool(graph, controllers[0]));
	assert(!controller_bool(graph, "left:closed"));
	residual[0].header.seq = identity.sequence = 6;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(controller_bool(graph, controllers[0]));
	residual[0].header.seq = identity.sequence = 7;
	residual[0].values[0] = NAN;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == -EINVAL);
	assert(!controller_bool(graph, controllers[0]));
	residual[0].header.seq = identity.sequence = 8;
	residual[0].values[0] = 3.0f;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(controller_bool(graph, controllers[0]));
	assert(set_controller_bool(graph, "left:closed", true) == 0);
	residual[0].header.seq = identity.sequence = 9;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(controller_bool(graph, "left:closed"));
	assert(!controller_bool(graph, controllers[0]));
	assert(command[0].values[0] == 3.0f && command[0].values[1] == -2.0f);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(controller_bool(graph, "left:closed"));
	assert(!controller_bool(graph, controllers[0]));
	assert(!controller_bool(graph, controllers[1]));
	assert(spa_fgn_graph_activate(graph) == 0);
	residual[0].header.seq = identity.sequence = 10;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) == 0);
	assert(command[0].values[0] == 3.0f && command[0].values[1] == -2.0f);
	assert(set_controller_bool(graph, "left:closed", false) == 0);
	residual[0].header.seq = identity.sequence = 11;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 2) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	assert(!controller_bool(graph, "left:closed"));
	assert(controller_bool(graph, controllers[0]));
	assert(spa_fgn_graph_reset(graph) == 0);
	assert(!controller_bool(graph, "left:closed"));
	assert(!controller_bool(graph, controllers[0]));
	spa_fgn_graph_free(graph);
}
