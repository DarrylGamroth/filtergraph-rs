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
