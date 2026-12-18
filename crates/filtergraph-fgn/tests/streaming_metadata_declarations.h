/* SPDX-License-Identifier: MIT */
static void test_incremental_fp16_declaration(const char *plugin, unsigned helpers, bool linked)
{
	enum { ROWS = 65, COLUMNS = 4 };
	static const struct {
		uint32_t terminal_count;
		bool replace_matrix;
		bool change_acquisition;
		int terminal_status;
		float result_multiplier;
	} samples[] = {
		{ 2, false, false, 0, 6.0f },
		{ 1, false, false, -EINVAL, 0.0f },
		{ 2, false, false, 0, 6.0f },
		{ 2, true, false, SPA_FGN_PROCESS_RESULT_PROPS_CHANGED, 0.0f },
		{ 2, false, false, 0, -4.0f },
		{ 2, false, true, 0, 0.0f },
		{ 2, false, false, 0, -4.0f },
	};
	struct spa_fgn_graph *graph = NULL;
	struct spa_fgn_graph_info info = { .struct_size = sizeof(info) };
	const struct spa_fgn_format *format;
	char config[2400], copy_node[1000] = "";
	float matrix[ROWS][COLUMNS], result[ROWS], expected[ROWS];
	float values[2];
	uint32_t indices[2], count;
	struct raw_test_buffer input, columns, counts, output, parameter;
	struct spa_buffer *inputs[] = { &input.buffer, &columns.buffer, &counts.buffer, NULL };
	struct spa_buffer *outputs[] = { &output.buffer };
	if (linked) {
		int length = snprintf(copy_node, sizeof(copy_node),
			" { type = ndarray name = copy plugin = \"%s\" label = ndarray-copy-f32"
			" config = { extent = %u schema = test.output/1 rate = [ 10 1 ] } }",
			plugin, (unsigned)ROWS);
		assert(length > 0 && (size_t)length < sizeof(copy_node));
	}
	int n = snprintf(config, sizeof(config),
		"{ workers = { helpers = %u } nodes = [ { type = ndarray name = r plugin = \"%s\""
		" label = incremental-dense-reconstructor-f32 config = { measurement_count = %u"
		" measurement_block_capacity = 2 blocks_per_sample = 2 reconstructed_count = %u"
		" coefficient_storage = fp16 initial_reconstructor = null"
		" measurements_schema = test.measurements/1 column_indices_schema = test.columns/1"
		" measurement_count_schema = test.count/1 reconstructed_schema = test.output/1"
		" reconstructor_schema = test.matrix/1 rate = [ 10 1 ] } }%s ]%s"
		" inputs = [ \"r:measurements\" \"r:columns\" \"r:count\" \"r:reconstructor\" ]"
		" outputs = [ \"%s\" ] }", helpers, plugin, (unsigned)COLUMNS, (unsigned)ROWS, copy_node,
		linked ? " links = [ { output = \"r:reconstructed\" input = \"copy:input\" } ]" : "",
		linked ? "copy:output" : "r:reconstructed");
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_get_info(graph, &info) == 0 && info.n_lanes == helpers + 1);
	assert(spa_fgn_graph_get_port_format(graph, SPA_DIRECTION_INPUT, 3, &format) == 0);
	assert(format->element_type == SPA_ELEMENT_TYPE_F32_LE && format->n_dimensions == 2 &&
			format->shape[0] == ROWS && format->shape[1] == COLUMNS);
	assert(strcmp(format->schema, "test.matrix/1") == 0);

	/* Distinct row scales expose incorrect coefficient and scale offsets in helper shards. */
	for (int row = 0; row < ROWS; row++) {
		float scale = ldexpf(1.0f, row - ROWS / 2);
		matrix[row][0] = 1.00048828125f * scale;
		matrix[row][1] = scale;
		matrix[row][2] = scale;
		matrix[row][3] = 3.0f * scale;
		result[row] = expected[row] = 71.0f;
	}
	init_raw_buffer(&input, values, sizeof(values));
	init_raw_buffer(&columns, indices, sizeof(indices));
	init_raw_buffer(&counts, &count, sizeof(count));
	init_raw_buffer(&output, result, sizeof(result));
	init_raw_buffer(&parameter, matrix, sizeof(matrix));
	struct spa_meta_acquisition_identity identity = {
		.flags = SPA_META_RECORD_VALID, .domain = { 1 }, .generation = 7,
	};
	struct spa_meta_exposure_timing exposure = {
		.flags = SPA_META_EXPOSURE_START_VALID | SPA_META_EXPOSURE_DURATION_VALID,
		.clock = SPA_META_CLOCK_MODEL, .duration_nsec = 17,
	};
	struct spa_meta_acquisition_identity output_identity = { 0 };
	struct spa_meta_exposure_timing output_exposure = { 0 };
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
	input.buffer.metas = input_metas;
	input.buffer.n_metas = SPA_N_ELEMENTS(input_metas);
	output.buffer.metas = output_metas;
	output.buffer.n_metas = SPA_N_ELEMENTS(output_metas);
	parameter.header.seq = 1;
	assert(spa_fgn_graph_activate(graph) == 0);
	assert(spa_fgn_graph_update_parameter(graph, 3, &parameter.buffer) == 0);

	for (size_t i = 0; i < SPA_N_ELEMENTS(samples); i++) {
		input.header = (struct spa_meta_header){ .seq = 120 + 2 * i, .pts = SPA_TIME_INVALID };
		identity.sequence = 900 + i;
		exposure.start_nsec = 1000 + 20 * (int64_t)i;
		/* FP16 rounds the midpoint in column 0 down to the row's power of two.
		 * Received order adds it after 2^24 times that value, rounding it out
		 * before cancellation. FP32 coefficients or column sorting change the result. */
		values[0] = 0x1p24f;
		values[1] = 1.0f;
		indices[0] = 2;
		indices[1] = 0;
		count = 2;
		assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) ==
				(i == 0 ? SPA_FGN_PROCESS_RESULT_PROPS_CHANGED : 0));
		assert(output.chunk.size == 0 && output.header.seq == 0);
		assert(output_identity.flags == 0 && output_exposure.flags == 0);
		assert(memcmp(result, expected, sizeof(result)) == 0);

		if (samples[i].replace_matrix) {
			for (int row = 0; row < ROWS; row++)
				matrix[row][3] = ldexpf(-2.0f, row - ROWS / 2);
			parameter.header.seq++;
			assert(spa_fgn_graph_update_parameter(graph, 3, &parameter.buffer) == 0);
		}
		values[0] = -0x1p24f;
		values[1] = 2.0f;
		indices[0] = 1;
		indices[1] = 3;
		count = samples[i].terminal_count;
		/* Correlate qualified blocks by acquisition even if the Header sequence changes. */
		if (samples[i].change_acquisition)
			identity.sequence += 100;
		else
			input.header.seq++;
		input.header.offset = 1;
		input.header.flags = SPA_META_HEADER_FLAG_MARKER;
		input.header.pts = 456700 + (int64_t)i;
		assert(spa_fgn_graph_process(graph, inputs, 4, outputs, 1) == samples[i].terminal_status);
		if (samples[i].result_multiplier == 0.0f) {
			assert(output.chunk.size == 0 && output.header.seq == 0);
			assert(output_identity.flags == 0 && output_exposure.flags == 0);
		} else {
			assert(output.chunk.size == sizeof(result));
			assert(output.header.seq == input.header.seq && output.header.pts == input.header.pts);
			assert(output.header.offset == 0 && (output.header.flags & SPA_META_HEADER_FLAG_MARKER));
			if (i > 0)
				assert(output.header.flags & SPA_META_HEADER_FLAG_DISCONT);
			assert(output_identity.flags == identity.flags && output_identity.generation == identity.generation &&
					output_identity.sequence == identity.sequence &&
					memcmp(output_identity.domain, identity.domain, sizeof(identity.domain)) == 0);
			assert(output_exposure.flags == exposure.flags && output_exposure.clock == exposure.clock &&
					output_exposure.start_nsec == exposure.start_nsec &&
					output_exposure.duration_nsec == exposure.duration_nsec);
			for (int row = 0; row < ROWS; row++)
				expected[row] = ldexpf(samples[i].result_multiplier, row - ROWS / 2);
		}
		assert(memcmp(result, expected, sizeof(result)) == 0);
	}
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}

/* Host admission rejects missing Header before callbacks. Corrupted valid
 * Headers exercise scientific abandonment; explicit reset recovers host rejection. */
static void test_streaming_metadata_declarations(const char *plugin)
{
    char config[2200];struct spa_fgn_graph *graph=NULL;
    int n=snprintf(config,sizeof(config),
        "{ nodes=[ { type=ndarray name=r plugin=\"%s\" label = incremental-dense-reconstructor-f32"
        " config = { measurement_count=2 measurement_block_capacity=1 blocks_per_sample=2 reconstructed_count=1 initial_reconstructor=[-0.5 1.5]"
        " measurements_schema=test.measurements/1 column_indices_schema=test.columns/1 measurement_count_schema=test.count/1 reconstructed_schema=test.output/1 reconstructor_schema=test.matrix/1 rate=[10 1] } } ]"
        " inputs=[\"r:measurements\" \"r:columns\" \"r:count\"] outputs=[\"r:reconstructed\"] }",plugin);
    assert(n>0 && (size_t)n<sizeof(config));
    int prepared=spa_fgn_graph_new(config,&graph);
    if(prepared<0)fprintf(stderr,"streaming metadata graph: %s (%d)\n%s\n",strerror(-prepared),prepared,config);
    assert(prepared==0);
    float value[1]={1},result[1]={71};uint32_t column[1]={0},count[1]={1};
    struct raw_test_buffer input,columns,counts,output;
    struct spa_buffer *inputs[]={&input.buffer,&columns.buffer,&counts.buffer},*outputs[]={&output.buffer};
    init_raw_buffer(&input,value,sizeof(value));init_raw_buffer(&columns,column,sizeof(column));
    init_raw_buffer(&counts,count,sizeof(count));init_raw_buffer(&output,result,sizeof(result));
    input.header.seq=31;assert(spa_fgn_graph_activate(graph)==0);
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);assert(output.chunk.size==0);
    input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER|SPA_META_HEADER_FLAG_CORRUPTED;column[0]=1;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);assert(output.chunk.size==0 && result[0]==71);
    input.header.offset=0;input.header.flags=0;column[0]=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);assert(output.chunk.size==0);
    input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER;column[0]=1;input.buffer.n_metas=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==-EINVAL);
    assert(output.chunk.size==0);
    assert(spa_fgn_graph_reset(graph)==0);
    input.buffer.n_metas=1;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    assert(output.chunk.size==0 && result[0]==71);
    input.header.seq=32;input.header.offset=0;input.header.flags=0;column[0]=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER;column[0]=1;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    assert(output.chunk.size==sizeof(result) && result[0]==1.0f && output.header.seq==32);
    assert(output.header.flags & SPA_META_HEADER_FLAG_DISCONT);
    value[0]=FLT_MAX;column[0]=0;input.header.seq=33;input.header.offset=0;input.header.flags=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    column[0]=1;input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER;
    /* The fused -0.5*MAX + 1.5*MAX update is finite in current JFG. */
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    assert(result[0]==FLT_MAX && output.header.seq==33);
    /* A genuinely nonfinite fused result still withholds data and metadata. */
    value[0]=0;column[0]=0;input.header.seq=34;input.header.offset=0;input.header.flags=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    value[0]=FLT_MAX;column[0]=1;input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED);
    assert(output.chunk.size==0 && result[0]==FLT_MAX && output.header.seq==0);
    value[0]=1;column[0]=0;input.header.seq=35;input.header.offset=0;input.header.flags=0;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    column[0]=1;input.header.offset=1;input.header.flags=SPA_META_HEADER_FLAG_MARKER;
    assert(spa_fgn_graph_process(graph,inputs,3,outputs,1)==0);
    assert(result[0]==1.0f && output.header.seq==35);
    assert(output.header.flags & SPA_META_HEADER_FLAG_DISCONT);
    assert(spa_fgn_graph_deactivate(graph)==0);spa_fgn_graph_free(graph);

    n=snprintf(config,sizeof(config),
        "{ nodes=[ { type=ndarray name=p plugin=\"%s\" label = pwfs-row-reconstructor-f32"
        " config = { image_size = [ 4 2 ]  row_block_rows=1 pupil_size = [ 1 1"
        " ]  pupil_origins=[[0 0] [1 0] [2 0] [3 0]] pupil_mask=[true] reconstructed_count=1"
        " initial_reconstructor=[1 0 0 0] reconstructed_schema=test.output/1 rate=[10 1] } } ]"
        " inputs=[\"p:row-block\"] outputs=[\"p:reconstruction-pixels\" \"p:mean-pupil-intensity\" \"p:reconstructed\"] }",plugin);
    assert(n>0 && (size_t)n<sizeof(config));assert(spa_fgn_graph_new(config,&graph)==0);
    float block[2]={2,2},pixels[4]={71,71,71,71},mean[1]={71},reconstructed[1]={71};
    struct raw_test_buffer block_buffer,pixel_buffer,mean_buffer,reconstructed_buffer;
    struct spa_buffer *p_inputs[]={&block_buffer.buffer};
    struct spa_buffer *p_outputs[]={&pixel_buffer.buffer,&mean_buffer.buffer,&reconstructed_buffer.buffer};
    init_raw_buffer(&block_buffer,block,sizeof(block));init_raw_buffer(&pixel_buffer,pixels,sizeof(pixels));
    init_raw_buffer(&mean_buffer,mean,sizeof(mean));init_raw_buffer(&reconstructed_buffer,reconstructed,sizeof(reconstructed));
    block_buffer.header.seq=41;assert(spa_fgn_graph_activate(graph)==0);
    assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==0);
    block_buffer.header.offset=1;block_buffer.header.flags=SPA_META_HEADER_FLAG_CORRUPTED;
    assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==0);
    assert(pixel_buffer.chunk.size==0 && mean_buffer.chunk.size==0 && reconstructed_buffer.chunk.size==0);
    block_buffer.header.offset=0;block_buffer.header.flags=0;
    assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==0);
    block_buffer.header.offset=1;block_buffer.buffer.n_metas=0;
    assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==-EINVAL);
    assert(pixel_buffer.chunk.size==0 && mean_buffer.chunk.size==0 && reconstructed_buffer.chunk.size==0);
    assert(spa_fgn_graph_reset(graph)==0);
    block_buffer.buffer.n_metas=1;
    for (uint32_t row=1;row<4;row++) {
        block_buffer.header.offset=row;block_buffer.header.flags=row==3 ? SPA_META_HEADER_FLAG_MARKER : 0;
        assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==0);
        assert(pixel_buffer.chunk.size==0 && mean_buffer.chunk.size==0 && reconstructed_buffer.chunk.size==0);
    }
    assert(mean[0]==71 && reconstructed[0]==71);
    block_buffer.header.seq=42;
    for (uint32_t row=0;row<4;row++) {
        block_buffer.header.offset=row;block_buffer.header.flags=row==3 ? SPA_META_HEADER_FLAG_MARKER : 0;
        assert(spa_fgn_graph_process(graph,p_inputs,1,p_outputs,3)==0);
    }
    assert(mean[0]==2 && reconstructed[0]==0 && mean_buffer.header.seq==42);
    assert(mean_buffer.header.flags & SPA_META_HEADER_FLAG_DISCONT);
    assert(spa_fgn_graph_deactivate(graph)==0);spa_fgn_graph_free(graph);
}
