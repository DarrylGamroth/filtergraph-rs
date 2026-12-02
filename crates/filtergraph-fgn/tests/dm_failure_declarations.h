/* SPDX-License-Identifier: MIT */
/* Failed GEMVs withhold metadata; staged optimization also preserves data. */
static void test_dm_failure_declarations(const char *plugin)
{
    static const struct {
        const char *label, *geometry, *input, *output, *first_parameter, *second_parameter;
    } cases[] = {
        { "controller-to-vdm-f32", "controller_command_count=2 active_vdm_count=2", "controller-command", "vdm-command", "controller-to-vdm", NULL },
        { "vdm-to-pdm-f32", "active_vdm_count=2 full_vdm_count=2 physical_actuator_count=2", "vdm-command", "requested-pdm-command", "active-to-full", "vdm-to-pdm" },
        { "pdm-feedback-to-vdm-f32", "active_vdm_count=2 full_vdm_count=2 physical_actuator_count=2", "pdm-constraint-feedback", "vdm-constraint-feedback", "full-to-active", "pdm-to-vdm" },
        { "vdm-feedback-to-controller-f32", "controller_command_count=2 active_vdm_count=2", "vdm-constraint-feedback", "controller-constraint-feedback", "vdm-to-controller", NULL },
    };
    for (unsigned c=0;c<SPA_N_ELEMENTS(cases);c++) {
        char config[1800], extra[120];
        struct spa_fgn_graph *graph=NULL;
        struct raw_test_buffer input,output,first,second;
        float values[2]={1,2},result[2]={71,71};
        float identity[4]={1,0,0,1},twice[4]={2,0,0,2};
        struct spa_buffer *inputs[]={&input.buffer,NULL,NULL},*outputs[]={&output.buffer};
        if (cases[c].second_parameter)
            snprintf(extra,sizeof(extra),"\"dm:%s\"",cases[c].second_parameter);
        else extra[0]='\0';
        int n=snprintf(config,sizeof(config),
            "{ nodes=[ { type=ndarray name=dm plugin=\"%s\" label=%s config={ %s } } ]"
            " inputs=[ \"dm:%s\" \"dm:%s\" %s ] outputs=[ \"dm:%s\" ] }",
            plugin,cases[c].label,cases[c].geometry,cases[c].input,cases[c].first_parameter,extra,cases[c].output);
        assert(n>0 && (size_t)n<sizeof(config));assert(spa_fgn_graph_new(config,&graph)==0);
        init_raw_buffer(&input,values,sizeof(values));init_raw_buffer(&output,result,sizeof(result));
        init_raw_buffer(&first,cases[c].second_parameter ? identity : twice,sizeof(twice));
        init_raw_buffer(&second,twice,sizeof(twice));input.header.seq=241;
        assert(spa_fgn_graph_activate(graph)==0);
        struct spa_fgn_parameter_update updates[]={
            {.input_port=1,.buffer=&first.buffer}, {.input_port=2,.buffer=&second.buffer},
        };
        unsigned ports=cases[c].second_parameter ? 3 : 2;
        assert(spa_fgn_graph_set_parameters(graph,updates,ports-1)==0);
        assert(spa_fgn_graph_process(graph,inputs,ports,outputs,1)==SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
        assert(result[0]==2 && result[1]==4 && output.header.seq==241);
        values[0]=NAN;input.header.seq=242;
        assert(spa_fgn_graph_process(graph,inputs,ports,outputs,1)<0);
        assert(result[0]==2 && result[1]==4 && output.header.seq==0);
        values[0]=values[1]=FLT_MAX;
        assert(spa_fgn_graph_process(graph,inputs,ports,outputs,1)<0);
        assert((!isfinite(result[0]) || !isfinite(result[1])) && output.header.seq==0);
        values[0]=1;values[1]=2;
        assert(spa_fgn_graph_process(graph,inputs,ports,outputs,1)==0);
        assert(result[0]==2 && result[1]==4 && output.header.seq==242);
        assert(spa_fgn_graph_deactivate(graph)==0);spa_fgn_graph_free(graph);
    }
    char config[1600];struct spa_fgn_graph *graph=NULL;
    int n=snprintf(config,sizeof(config),
        "{ nodes=[ { type=ndarray name=opt plugin=\"%s\" label = pdm-stroke-optimization-f32"
        " config = { actuator_count=2 null_mode_count=1 preferred_command=[0 0] command_to_null_modes=[1 1] null_modes_to_command=[1 1] } } ]"
        " inputs=[\"opt:requested\"] outputs=[\"opt:optimized\"] }",plugin);
    assert(n>0 && (size_t)n<sizeof(config));assert(spa_fgn_graph_new(config,&graph)==0);
    float values[2]={1,2},result[2]={71,71};struct raw_test_buffer input,output;
    struct spa_buffer *inputs[]={&input.buffer},*outputs[]={&output.buffer};
    init_raw_buffer(&input,values,sizeof(values));init_raw_buffer(&output,result,sizeof(result));input.header.seq=251;
    assert(spa_fgn_graph_activate(graph)==0);assert(spa_fgn_graph_process(graph,inputs,1,outputs,1)==0);
    assert(result[0]==-2 && result[1]==-1 && output.header.seq==251);
    values[0]=values[1]=FLT_MAX;input.header.seq=252;
    assert(spa_fgn_graph_process(graph,inputs,1,outputs,1)<0);
    assert(result[0]==-2 && result[1]==-1 && output.header.seq==0);
    values[0]=1;values[1]=2;assert(spa_fgn_graph_reset(graph)==0);
    assert(spa_fgn_graph_process(graph,inputs,1,outputs,1)==0);
    assert(result[0]==-2 && result[1]==-1 && output.header.seq==252);
    assert(spa_fgn_graph_deactivate(graph)==0);spa_fgn_graph_free(graph);
}

static void test_sparse_feedback_declaration(const char *plugin)
{
	enum { active_vdm_count = 1024, full_vdm_count = 256 };
	struct spa_fgn_graph *graph = NULL;
	struct raw_test_buffer input, output, full_to_active, pdm_to_vdm;
	struct spa_buffer *inputs[] = { &input.buffer, NULL, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	float feedback[full_vdm_count] = { 0.0f };
	float result[active_vdm_count];
	float *projection = malloc(active_vdm_count * full_vdm_count * sizeof(float));
	float *identity = calloc(full_vdm_count * full_vdm_count, sizeof(float));
	const float weight = 0x1p-36f;
	char config[1800];
	int n = snprintf(config, sizeof(config),
		"{ nodes = [ { type = ndarray name = feedback plugin = \"%s\""
		" label = pdm-feedback-to-vdm-f32"
		" config = { active_vdm_count = %u full_vdm_count = %u"
		" physical_actuator_count = %u sparse_feedback = true } } ]"
		" inputs = [ \"feedback:pdm-constraint-feedback\""
		" \"feedback:full-to-active\" \"feedback:pdm-to-vdm\" ]"
		" outputs = [ \"feedback:vdm-constraint-feedback\" ] }",
		plugin, (unsigned)active_vdm_count, (unsigned)full_vdm_count,
		(unsigned)full_vdm_count);
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(projection != NULL && identity != NULL);
	for (size_t row = 0; row < active_vdm_count; row++) {
		for (size_t column = 0; column < full_vdm_count; column++)
			projection[row * full_vdm_count + column] = 1.0f;
		if (row % 2 != 0)
			projection[row * full_vdm_count + full_vdm_count - 1] = -2.0f;
		result[row] = 71.0f;
	}
	for (size_t row = 0; row < full_vdm_count; row++)
		identity[row * full_vdm_count + row] = 1.0f;
	init_raw_buffer(&input, feedback, sizeof(feedback));
	init_raw_buffer(&output, result, sizeof(result));
	init_raw_buffer(&full_to_active, projection, active_vdm_count * sizeof(feedback));
	init_raw_buffer(&pdm_to_vdm, identity, full_vdm_count * sizeof(feedback));
	const struct spa_fgn_parameter_update updates[] = {
		{ .input_port = 1, .buffer = &full_to_active.buffer },
		{ .input_port = 2, .buffer = &pdm_to_vdm.buffer },
	};
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_set_parameters(graph, updates, SPA_N_ELEMENTS(updates)) == 0);
	input.header.seq = 261;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) ==
			SPA_FGN_PROCESS_RESULT_PROPS_CHANGED);
	for (size_t row = 0; row < active_vdm_count; row++)
		assert(result[row] == 0.0f && !signbit(result[row]));
	assert(output.chunk.size == sizeof(result) && output.header.seq == 261);

	/* Unit calibration coefficients and small weights isolate the support limit. */
	for (size_t column = 0; column < 65; column++)
		feedback[column] = weight;
	input.header.seq = 262;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	for (size_t row = 0; row < active_vdm_count; row++)
		assert(result[row] == 65.0f * weight);
	assert(output.chunk.size == sizeof(result) && output.header.seq == 262);

	memset(feedback, 0, sizeof(feedback));
	feedback[full_vdm_count - 1] = NAN;
	input.header.seq = 263;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) < 0);
	assert(output.chunk.size == 0 && output.header.seq == 0);
	feedback[full_vdm_count - 1] = FLT_MAX;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) < 0);
	assert(output.chunk.size == 0 && output.header.seq == 0);

	feedback[full_vdm_count - 1] = weight;
	input.header.seq = 264;
	input.header.pts = 987654;
	assert(spa_fgn_graph_process(graph, inputs, 3, outputs, 1) == 0);
	for (size_t row = 0; row < active_vdm_count; row++)
		assert(result[row] == (row % 2 != 0 ? -2.0f * weight : weight));
	assert(output.chunk.size == sizeof(result) && output.header.seq == 264 &&
			output.header.pts == 987654);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
	free(identity);
	free(projection);
}
