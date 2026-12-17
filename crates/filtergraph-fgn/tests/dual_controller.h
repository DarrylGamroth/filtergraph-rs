/* The same synthetic two-mode loop exercises both stock libraries. */
#define DUAL_MATRIX(entries) "{ input_count = 2 output_count = 2 initial_reconstructor = [ " entries " ]" \
	" input_schema = pipewireao/controller-residual-error-f32/1 output_schema = pipewireao/controller-command-f32/1" \
	" reconstructor_schema = test/matrix-f32/1 coefficient_storage = fp32 }"
#define DUAL_CONTROL(modes) "{ gain = 1 pole = 1 anti_windup_gain = 1 reference = [ 0 0 ]" \
	" reconstruction = " DUAL_MATRIX("1 0 0 1") " projection = " DUAL_MATRIX(modes) \
	" selector = " DUAL_MATRIX(modes) " }"
#define DUAL_SENSOR "{ shape = [ 1 2 ] schema = test/camera-f32/1 mask = [ true true ] rate = [ 100 1 ] }"

static void test_dual_controller(const char *plugin, bool host_centroid, const char *strategy)
{
	struct spa_fgn_graph *graph = NULL;
	char config[8192];
	int n = snprintf(config, sizeof(config),
		"{ independent-inputs = true nodes = [ { type = ndarray name = control plugin = \"%s\""
		" label = dual-controller-f32 config = { domain = [ 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ]"
		" rate = [ 100 1 ] host_centroid = %s %s scc = " DUAL_SENSOR " low_order = " DUAL_SENSOR
		" reference_difference = [ 0 0 ] x = [ 0 0 ] y = [ 0 1 ] origin = [ 0 0 ] flux_threshold = 0"
		" controls = [ " DUAL_CONTROL("1 0 0 0") " " DUAL_CONTROL("0 0 0 1") " ]"
		" full_size = 2 active_to_full = [ 1 0 0 1 ] pdm_to_vdm = [ 1 0 0 1 ]"
		" shape_offset = [ 0 0 ] vdm_to_pdm = [ 1 0 0 1 ] feedback = " DUAL_MATRIX("1 0 0 1")
		" command = { actuator_count = 2 command_limits = [ -0.5 0.5 ] slew_limit = null initial_current = null } } } ]"
		" inputs = [ \"control:scc\" \"control:low-order\" ] outputs = [ \"control:demanded\" ] }",
		plugin, host_centroid ? "true" : "false", strategy);
	assert(n > 0 && (size_t)n < sizeof(config));
	assert(spa_fgn_graph_new(config, &graph) == 0);
	assert(spa_fgn_graph_activate(graph) == 0);
	struct raw_test_buffer scc, low, out;
	float high_pixels[] = { 2, 0 }, low_pixels[] = { 3, 1 }, target[] = { 9, 9 };
	init_raw_buffer(&scc, high_pixels, sizeof(high_pixels));
	init_raw_buffer(&low, low_pixels, sizeof(low_pixels));
	init_raw_buffer(&out, target, sizeof(target));
	struct spa_meta_acquisition_identity a = {
		.flags = SPA_META_RECORD_VALID, .domain = { 1 }, .generation = 1, .sequence = 10,
	}, b = a, command = { 0 };
	b.domain[0] = 2;
	struct spa_meta_exposure_timing exposure = {
		.flags = SPA_META_EXPOSURE_DURATION_VALID, .duration_nsec = 100,
	};
	struct spa_meta_optical_chopping chop = {
		.flags = SPA_META_RECORD_VALID, .classification = SPA_META_OPTICAL_FRINGED,
	};
	struct spa_meta high_meta[] = { scc.meta, { SPA_META_AcquisitionIdentity, sizeof(a), &a },
		{ SPA_META_ExposureTiming, sizeof(exposure), &exposure },
		{ SPA_META_OpticalChopping, sizeof(chop), &chop } };
	struct spa_meta low_meta[] = { low.meta, { SPA_META_AcquisitionIdentity, sizeof(b), &b } };
	struct spa_meta out_meta[] = { out.meta, { SPA_META_AcquisitionIdentity, sizeof(command), &command } };
	scc.buffer.metas = high_meta;
	scc.buffer.n_metas = 4;
	low.buffer.metas = low_meta;
	low.buffer.n_metas = 2;
	out.buffer.metas = out_meta;
	out.buffer.n_metas = 2;
	struct spa_buffer *inputs[] = { &scc.buffer, NULL }, *outputs[] = { &out.buffer };
	/* SCC priming and a repeated acquisition must leave the target alone. */
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(out.chunk.size == 0 && target[0] == 9);
	inputs[0] = NULL;
	inputs[1] = &low.buffer;
	out.buffer.n_metas = 1;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) < 0);
	out.buffer.n_metas = 2;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(out.chunk.size == sizeof(target) && target[0] == 0 && target[1] == 0.25f);
	assert(command.domain[0] == 3 && command.sequence == 1 && out.header.seq == 1);
	low.header.seq++;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0 && out.chunk.size == 0);
	/* A media gap can still have a full-size payload. Neither it nor a
	 * corrupted chunk may consume the next acquisition or update control. */
	b.sequence++;
	low.header.flags = SPA_META_HEADER_FLAG_GAP;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0 && out.chunk.size == 0);
	low.header.flags = 0;
	low.chunk.flags = SPA_CHUNK_FLAG_EMPTY;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0 && out.chunk.size == 0);
	/* A healthy pair can finish even when the low-order buffer is corrupt. */
	low.chunk.flags = SPA_CHUNK_FLAG_CORRUPTED;
	inputs[0] = &scc.buffer;
	a.sequence++;
	chop.classification = SPA_META_OPTICAL_UNFRINGED;
	high_pixels[0] = 1;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(command.sequence == 2 && target[0] == 0.5f && target[1] == 0.25f);
	inputs[0] = NULL;
	low.chunk.flags = 0;
	low_pixels[0] = low_pixels[1] = 0;
	assert(spa_fgn_graph_process(graph, inputs, 2, outputs, 1) == 0);
	assert(command.sequence == 3 && target[0] == 0.5f && target[1] == 0.25f);
	assert(spa_fgn_graph_deactivate(graph) == 0);
	spa_fgn_graph_free(graph);
}
#undef DUAL_SENSOR
#undef DUAL_CONTROL
#undef DUAL_MATRIX
