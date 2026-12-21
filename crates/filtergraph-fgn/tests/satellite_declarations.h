// A symmetric five-pixel cross has flux 180 and RMS width sqrt(2/9).
// Identical F and U imply a null field and no defined phase.
static void test_satellite_declarations(const char *plugin)
{
	const char *labels[] = { " label = satellite-orders-f32", " label = satellite-orders-u16" };
	for (size_t k = 0; k < SPA_N_ELEMENTS(labels); k++) {
		struct spa_fgn_graph *graph = NULL;
		char config[4096];
		int n = snprintf(config, sizeof(config),
			"{ nodes = [ { type = ndarray name = fit plugin = \"%s\" %s"
			" config = { image_size = [ 32 40 ] input_schema = test.adu/1"
			" predictions_xy = [ 31 17 21 27 11 17 21 7 ] carrier_xy = [ 0.125 0.25 ]"
			" search_px = 2 aperture_px = 2 background_px = 3 min_snr = 3"
			" min_minor_px = 0 saturation = 500 max_interval_ns = 10 } }"
			" { type = ndarray name = square plugin = \"%s\" label = satellite-grid-f64"
			" config = { radii_lod = [ 5 ] spot_fractions = [ 0.01 ]"
			" max_residual_px = 0.1 lambda_over_d_mas = 40 } }"
			" { type = ndarray name = ref plugin = \"%s\" label = satellite-reference-f64"
			" config = { families = 1 cosine = [ 1 0 1 0 1 0 1 0 ]"
			" sine = [ 0 1 0 1 0 1 0 1 ] intensity = [ 0 0 0 0 0 0 0 0 ]"
			" healthy_excursion = [ 0.01 ] healthy_residual = [ 0.01 ] probability = 0.5 } } ]"
			" links = [ { output = \"fit:orders\" input = \"square:orders\" }"
			" { output = \"fit:orders\" input = \"ref:orders\" }"
			" { output = \"square:grid\" input = \"ref:grid\" } ]"
			" inputs = [ \"fit:image\" ] outputs = [ \"fit:orders\" \"fit:event\" \"square:grid\" \"ref:health\" ] }",
			plugin, labels[k], plugin, plugin);
		assert(n > 0 && (size_t)n < sizeof(config));
		assert(spa_fgn_graph_new(config, &graph) == 0);
		float pixels[32 * 40] = { 0 };
		uint16_t raw[32 * 40];
		const size_t centers[] = { 16*40+30, 26*40+20, 16*40+10, 6*40+20 };
		for (size_t i = 0; i < 4; i++) {
			size_t j = centers[i];
			pixels[j] = 100;
			pixels[j-1] = pixels[j+1] = pixels[j-40] = pixels[j+40] = 20;
		}
		for (size_t i = 0; i < SPA_N_ELEMENTS(raw); i++)
			raw[i] = (uint16_t)pixels[i];
		double orders[40], grid[9], health[8];
		uint8_t event = 99;
		struct chopped_detector_frame input, out[4];
		struct spa_buffer *inputs[] = { &input.raw.buffer };
		struct spa_buffer *outputs[] = { &out[0].raw.buffer, &out[1].raw.buffer,
			&out[2].raw.buffer, &out[3].raw.buffer };
		init_chopped_detector_frame(&input, k ? (void *)raw : (void *)pixels, k ? sizeof(raw) : sizeof(pixels));
		init_chopped_detector_frame(&out[0], orders, sizeof(orders));
		init_chopped_detector_frame(&out[1], &event, sizeof(event));
		init_chopped_detector_frame(&out[2], grid, sizeof(grid));
		init_chopped_detector_frame(&out[3], health, sizeof(health));
		input.identity = (struct spa_meta_acquisition_identity){ .flags = SPA_META_RECORD_VALID,
			.domain = { 1 }, .generation = 1 };
		input.exposure = (struct spa_meta_exposure_timing){ .flags = SPA_META_EXPOSURE_DURATION_VALID,
			.duration_nsec = 10 };
		input.optical.flags = SPA_META_RECORD_VALID;
		assert(spa_fgn_graph_activate(graph) == 0);
		for (int i = 1; i <= 4; i++) {
			input.identity.sequence = i;
			input.raw.header.seq = 90 + i;
			input.raw.header.pts = (i-1)*10 + (i == 4);
			input.optical.classification = i%2 ? SPA_META_OPTICAL_FRINGED : SPA_META_OPTICAL_UNFRINGED;
			assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 4) == 0);
			if (i%2) {
				assert(event == 0 && isnan(grid[1]) && health[0] == 0);
				continue;
			}
			assert(grid[0] == 0 && grid[1] == 21 && grid[2] == 17 && grid[3] == 2);
			assert(grid[4] == 0 && grid[5] == 0 && grid[6] == 180 && grid[7] == 18000 && grid[8] == 20);
			assert(fabs(orders[5] - sqrt(2.0 / 9.0)) < 1e-14 && orders[5] == orders[6]);
			if (i == 2)
				assert(event == 2 && health[0] == 2 && health[1] == 0 && isnan(health[2]));
			else
				assert(event == 1 && orders[7] == 8 && health[0] == 0 && isnan(health[1]));
		}
		assert(spa_fgn_graph_deactivate(graph) == 0);
		spa_fgn_graph_free(graph);

		// The same detector pixels can be measured independently, with no chop record.
		const char *plain[] = { " label = aperture-photometry-f32", " label = aperture-photometry-u16" };
		n = snprintf(config, sizeof(config),
			"{ nodes = [ { type = ndarray name = phot plugin = \"%s\" %s"
			" config = { image_size = [ 32 40 ] input_schema = test.adu/1"
			" predictions_xy = [ 31 17 21 27 11 17 ] search_px = 2 aperture_px = 2"
			" background_px = 3 min_snr = 3 min_minor_px = 0 saturation = 500 } }"
			" { type = ndarray name = fit plugin = \"%s\" label = focal-plane-registration-f64"
			" config = { reference_xy_lod = [ 5 0 0 5 -5 0 ] spot_fraction = 0.01"
			" max_residual_px = 0.1 lambda_over_d_mas = 40 } } ]"
			" links = [ { output = \"phot:apertures\" input = \"fit:apertures\" } ]"
			" inputs = [ \"phot:image\" ] outputs = [ \"phot:apertures\" \"fit:registration\" ] }",
			plugin, plain[k], plugin);
		assert(n > 0 && (size_t)n < sizeof(config));
		graph = NULL;
		assert(spa_fgn_graph_new(config, &graph) == 0);
		double apertures[21], registration[9];
		init_chopped_detector_frame(&out[0], apertures, sizeof(apertures));
		init_chopped_detector_frame(&out[1], registration, sizeof(registration));
		input.raw.buffer.n_metas = 3; /* Header, acquisition identity and exposure timing. */
		assert(spa_fgn_graph_activate(graph) == 0);
		assert(spa_fgn_graph_process(graph, inputs, 1, outputs, 2) == 0);
		assert_chopped_detector_metadata(&input, &out[0]);
		assert_chopped_detector_metadata(&input, &out[1]);
		assert(apertures[0] == 0 && apertures[3] == 180 && apertures[17] == 180);
		assert(registration[0] == 0 && fabs(registration[1] - 21) < 1e-12 && fabs(registration[2] - 17) < 1e-12);
		assert(fabs(registration[3] - 2) < 1e-12 && registration[7] == 18000);
		assert(spa_fgn_graph_deactivate(graph) == 0);
		spa_fgn_graph_free(graph);
	}
}
