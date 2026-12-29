#include "Args.h"

#include "Config.h"

#include "Core/Parser.h"
#include "Core/Function.h"
#include "Core/Allocators/StackAllocator.h"

#include "Math/Math.h"

static int parse_arg_int(StringView str) {
	return Parser(str).parse_int();
}

static float parse_arg_float(StringView str) {
	return Parser(str).parse_float();
}

static bool parse_arg_bool(StringView str) {
	if (
		str == "true" ||
		str == "True" ||
		str == "TRUE" ||
		str == "1") {
		return true;
	} else if (
		str == "false" ||
		str == "False" ||
		str == "FALSE" ||
		str == "0") {
		return false;
	} else {
		IO::print("Invalid boolean argument '{}'!\n"_sv, str);
		return true;
	}
};

static uint64_t parse_arg_nonnegative_u64(StringView str) {
	return static_cast<uint64_t>(Math::max(parse_arg_int(str), 0));
}

struct Option {
	StringView name_short;
	StringView name_full;

	StringView help_text;

	int num_args;

	Function<void(const Array<StringView> &, size_t)> action;

	template<typename Action>
	Option(StringView name_short, StringView name_full, StringView help_text, int num_args, Action && action)
		: name_short(name_short), name_full(name_full), help_text(help_text), num_args(num_args), action(std::forward<Action>(action)) { }
};

static void parse_args(const Array<StringView> & args, Allocator * allocator) {
	Array<Option> options(allocator);

	options.emplace_back("I"_sv, "integrator"_sv, "Choose the interagor type. Supported options: pathtracer, ao"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "pathtracer") {
			cpu_config.integrator = IntegratorType::PATHTRACER;
		} else if (args[i + 1] == "ao") {
			cpu_config.integrator = IntegratorType::AO;
		} else {
			IO::print("'{}' is not a recognized integrator type! Supported options: pathtracer, ao\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});

	options.emplace_back("W"_sv, "width"_sv,   "Sets the render framebuffer width"_sv,                     1, [](const Array<StringView> & args, size_t i) { cpu_config.initial_width       = parse_arg_int(args[i + 1]); });
	options.emplace_back("H"_sv, "height"_sv,  "Sets the render framebuffer height"_sv,                    1, [](const Array<StringView> & args, size_t i) { cpu_config.initial_height      = parse_arg_int(args[i + 1]); });
	options.emplace_back("w"_sv, "window-width"_sv,  "Sets the presentation window width"_sv,              1, [](const Array<StringView> & args, size_t i) { cpu_config.initial_window_width  = parse_arg_int(args[i + 1]); });
	options.emplace_back("h"_sv, "window-height"_sv, "Sets the presentation window height"_sv,             1, [](const Array<StringView> & args, size_t i) { cpu_config.initial_window_height = parse_arg_int(args[i + 1]); });
	options.emplace_back("b"_sv, "bounce"_sv,  "Sets the number of pathtracing bounces"_sv,                1, [](const Array<StringView> & args, size_t i) { gpu_config.num_bounces         = Math::clamp(parse_arg_int(args[i + 1]), 0, MAX_BOUNCES - 1); });
	options.emplace_back("N"_sv, "samples"_sv, "Sets a target number of samples to use"_sv,                1, [](const Array<StringView> & args, size_t i) { cpu_config.output_sample_index = parse_arg_int(args[i + 1]); });
	options.emplace_back("o"_sv, "output"_sv,  "Sets path to output file. Supported formats: ppm, exr"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.output_filename     = args[i + 1]; });
	options.emplace_back(StringView { }, "camera-keyframe-sample"_sv, "Selects a one-based sample and sample count along camera_keyframes for an ordinary render"_sv, 2, [](const Array<StringView> & args, size_t i) {
		cpu_config.camera_keyframe_sample_index = parse_arg_int(args[i + 1]) - 1;
		cpu_config.camera_keyframe_sample_count = parse_arg_int(args[i + 2]);
	});
	options.emplace_back(StringView { }, "counter-camera-view"_sv, "Selects a one-based counter camera view for an ordinary render"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_camera_view_index = parse_arg_int(args[i + 1]) - 1; });

	options.emplace_back("s"_sv, "scene"_sv, "Sets path to scene file. Supported formats: scene JSON, Mitsuba XML, OBJ, PLY, glTF, GLB"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.scene_filenames.push_back(args[i + 1]); });
	options.emplace_back("S"_sv, "sky"_sv,   "Sets path to sky file. Supported formats: HDR"_sv,                         1, [](const Array<StringView> & args, size_t i) { cpu_config.sky_filename = args[i + 1]; });

	options.emplace_back("b"_sv, "bvh"_sv, "Sets type of BLAS BVH used. Supported options: sah, sbvh, bvh4, bvh8"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "sah") {
			cpu_config.bvh_type = BVHType::BVH;
		} else if (args[i + 1] == "sbvh") {
			cpu_config.bvh_type = BVHType::SBVH;
		} else if (args[i + 1] == "bvh4") {
			cpu_config.bvh_type = BVHType::BVH4;
		} else if (args[i + 1] == "bvh8") {
			cpu_config.bvh_type = BVHType::BVH8;
		} else {
			IO::print("'{}' is not a recognized BVH type! Supported options: sah, sbvh, bvh4, bvh8\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});

	options.emplace_back(StringView { }, "nee"_sv, "Enables or disables Next Event Estimation"_sv,        1, [](const Array<StringView> & args, size_t i) { gpu_config.enable_next_event_estimation        = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "mis"_sv, "Enables or disables Multiple Importance Sampling"_sv, 1, [](const Array<StringView> & args, size_t i) { gpu_config.enable_multiple_importance_sampling = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "bvh2-to-bvh8-experiment"_sv, "Enables or disables the BVH2 to BVH8 conversion experiment"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_bvh2_to_bvh8_experiment = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "bvh2-to-bvh4-experiment"_sv, "Enables or disables the BVH2 to BVH4 conversion experiment"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_bvh2_to_bvh4_experiment = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "counter-collection"_sv, "Enables or disables BVH2 traversal-counter collection"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_bvh_counter_collection = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "counter-cache-save"_sv, "Saves collected BVH2 traversal counters to a reusable binary cache"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_cache_save_filename = args[i + 1]; });
	options.emplace_back(StringView { }, "counter-cache-load"_sv, "Loads a traversal-counter cache and skips BVH2 counter collection"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_cache_load_filename = args[i + 1]; });
	options.emplace_back(StringView { }, "counter-use-dedicated-views"_sv, "Uses counter_camera_views instead of camera_keyframes while collecting pixel counters"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.use_dedicated_counter_camera_views = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "fps-use-dedicated-views"_sv, "Uses counter_camera_views instead of camera_keyframes for experiment FPS timing"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.use_dedicated_fps_camera_views = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "experiment-use-enclosed-views"_sv, "Uses discrete enclosed_camera_views as fixed, non-interpolated counter/FPS stations"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.use_enclosed_camera_views = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "enclosed-counter-station"_sv, "Restricts enclosed-view counter collection to one zero-based station; -1 cycles all stations"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enclosed_counter_station_index = Math::max(parse_arg_int(args[i + 1]), -1); });
	options.emplace_back(StringView { }, "dump-bounce-ray-counts"_sv, "Writes BVH2 path-ray totals per bounce and exits after collection"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_bounce_ray_count_dump = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "experiment-fps"_sv, "Enables or disables post-conversion FPS measurement"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_experiment_fps_measurement = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "profile-fps-cuda-kernels"_sv, "Brackets only measured FPS frames with cudaProfilerStart/Stop"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.profile_fps_cuda_kernels = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "exit-after-experiment"_sv, "Exits automatically after the experiment state machine finishes"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.exit_after_experiment = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "experiment-tag"_sv, "Adds a sanitized tag to experiment CSV filenames"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.experiment_tag = args[i + 1]; });
	options.emplace_back(StringView { }, "counter-collapse"_sv, "Uses traversal counters in BVH8 collapse cost evaluation"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_counter_collapse = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "wald-collapse"_sv, "Uses the greedy Wald-style BVH8 collapse instead of the DP collapse"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_wald_collapse = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "wald-collapse-metric"_sv, "Selects one standalone Wald BVH8 metric: surface-area, subtree-sah, primitive-penalty, or frontier-overlap"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "surface-area") {
			cpu_config.wald_collapse_metric = WaldCollapseMetric::SURFACE_AREA;
		} else if (args[i + 1] == "subtree-sah") {
			cpu_config.wald_collapse_metric = WaldCollapseMetric::SUBTREE_SAH;
		} else if (args[i + 1] == "primitive-penalty") {
			cpu_config.wald_collapse_metric = WaldCollapseMetric::PRIMITIVE_PENALTY;
		} else if (args[i + 1] == "frontier-overlap") {
			cpu_config.wald_collapse_metric = WaldCollapseMetric::FRONTIER_OVERLAP;
		} else {
			IO::print("'{}' is not a recognized Wald collapse metric! Supported options: surface-area, subtree-sah, primitive-penalty, frontier-overlap\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back(StringView { }, "wald-sah-max-depth"_sv, "Uses subtree SAH above this exclusive BVH2 depth; -1 enables all depths"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.wald_sah_max_depth = Math::max(parse_arg_int(args[i + 1]), -1); });
	options.emplace_back(StringView { }, "wald-primitive-weight"_sv, "Sets the nonnegative logarithmic subtree primitive penalty weight"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.wald_primitive_weight = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "wald-primitive-max-penalty"_sv, "Caps the additive subtree primitive penalty"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.wald_primitive_max_penalty = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "wald-overlap-beta-max"_sv, "Sets the maximum frontier-overlap weight in [0,1]"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.wald_overlap_beta_max = Math::clamp(parse_arg_float(args[i + 1]), 0.0f, 1.0f); });
	options.emplace_back(StringView { }, "wald-overlap-beta-power"_sv, "Sets the nonnegative subtree-coverage exponent for adaptive overlap weighting"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.wald_overlap_beta_power = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "counter-cost-lambda"_sv, "Sets the nonnegative weight of the measured counter term in DP/Wald collapse"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_cost_lambda = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "counter-cost-mode"_sv, "Combines normalized surface area and counters using additive, counter-only, or max"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "additive") {
			cpu_config.counter_cost_mode = CounterCostMode::ADDITIVE;
		} else if (args[i + 1] == "counter-only") {
			cpu_config.counter_cost_mode = CounterCostMode::COUNTER_ONLY;
		} else if (args[i + 1] == "max") {
			cpu_config.counter_cost_mode = CounterCostMode::MAXIMUM;
		} else {
			IO::print("'{}' is not a recognized counter cost mode! Supported options: additive, counter-only, max\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back(StringView { }, "separate-primary-shadow-counters"_sv, "Collects path-ray and shadow-ray BVH counters separately"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.separate_primary_shadow_counters = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "shadow-counter-weight"_sv, "Sets the nonnegative shadow weight in the normalized primary/shadow counter mixture"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.shadow_counter_weight = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "normalize-primary-shadow-counters"_sv, "Selects root-normalized primary/shadow probabilities; false reproduces P + w*S counts"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.normalize_primary_shadow_counters = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "counter-collapse-max-depth"_sv, "Uses counters only above this exclusive BVH2 depth; -1 enables all depths"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_collapse_max_depth = Math::max(parse_arg_int(args[i + 1]), -1); });
	options.emplace_back(StringView { }, "legacy-counter-primitive-cost"_sv, "Uses the original DP counter-collapse cost for 2- and 3-primitive leaves"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.legacy_counter_primitive_cost = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "gu-rdtc"_sv, "Uses Gu et al. CBTC-RD greedy BVH8 contraction"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_gu_rdtc = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "gu-rdtc-threshold"_sv, "Sets Gu et al. CBTC-RD visit-count threshold t (minimum 1)"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.gu_rdtc_threshold = Math::max(parse_arg_nonnegative_u64(args[i + 1]), 1ull); });
	options.emplace_back(StringView { }, "counter-bounces"_sv, "Sets pathtracing bounces used while collecting BVH counters"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_collection_bounces = Math::clamp(parse_arg_int(args[i + 1]), 0, MAX_BOUNCES - 1); });
	options.emplace_back(StringView { }, "counter-disable-russian-roulette"_sv, "Disables Russian roulette only while collecting BVH counters"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.disable_russian_roulette_during_counter_collection = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "counter-vertex-rays"_sv, "Uses unique-vertex hemisphere paths instead of camera paths while collecting counters"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_vertex_counter_rays = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "counter-rays-per-vertex"_sv, "Sets cosine-hemisphere paths emitted per unique scene vertex"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_rays_per_vertex = Math::max(parse_arg_int(args[i + 1]), 1); });
	options.emplace_back(StringView { }, "vertex-counter-shadow-nee"_sv, "Generates NEE shadow rays for synthetic vertex counter paths"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_vertex_counter_shadow_nee = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "vertex-counter-area-weight"_sv, "Blends uniform and representative-area vertex-counter sampling in [0,1]"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.vertex_counter_area_weight = Math::clamp(parse_arg_float(args[i + 1]), 0.0f, 1.0f); });
	options.emplace_back(StringView { }, "closest-hit-path-counter"_sv, "Uses closest-hit and shadow any-hit paths instead of all BVH visits for counter-driven collapse"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_closest_hit_path_counter = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "measurement-bounces"_sv, "Sets pathtracing bounces used for post-conversion FPS measurement"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.measurement_bounces = Math::clamp(parse_arg_int(args[i + 1]), 0, MAX_BOUNCES - 1); });
	options.emplace_back(StringView { }, "rays-per-pixel"_sv, "Sets complete camera paths dispatched per pixel in each Pathtracer frame"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.rays_per_pixel_per_frame = Math::max(parse_arg_int(args[i + 1]), 1); });
	options.emplace_back(StringView { }, "counter-quaternions-per-position"_sv, "Uses this many globally sampled uniform camera quaternions at every counter-path position; zero preserves original camera rotations"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_quaternions_per_position = Math::max(parse_arg_int(args[i + 1]), 0); });
	options.emplace_back(StringView { }, "counter-quaternion-distribution"_sv, "Selects uniform or world-horizon-sine counter quaternion sampling"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "uniform") {
			cpu_config.counter_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
		} else if (args[i + 1] == "world-horizon-sine") {
			cpu_config.counter_quaternion_distribution = CounterQuaternionDistribution::WORLD_HORIZON_SINE;
		} else if (args[i + 1] == "path-cone" || args[i + 1] == "path-window") {
			cpu_config.counter_quaternion_distribution = CounterQuaternionDistribution::PATH_CONE_REJECTION;
		} else if (args[i + 1] == "world-pitch-window") {
			cpu_config.counter_quaternion_distribution = CounterQuaternionDistribution::WORLD_PITCH_REJECTION;
		} else {
			IO::print("'{}' is not a recognized counter quaternion distribution! Supported options: uniform, world-horizon-sine, path-window, world-pitch-window\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back(StringView { }, "counter-quaternion-horizon-power"_sv, "Sets the nonnegative sin(theta) exponent for world-horizon-sine sampling"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_quaternion_horizon_power = Math::max(parse_arg_float(args[i + 1]), 0.0f); });
	options.emplace_back(StringView { }, "counter-quaternion-horizon-mix"_sv, "Mixes uniform (0) and world-horizon-sine (1) direction sampling"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_quaternion_horizon_mix = Math::clamp(parse_arg_float(args[i + 1]), 0.0f, 1.0f); });
	options.emplace_back(StringView { }, "counter-quaternion-roll-mode"_sv, "Selects uniform camera roll or world-up zero roll for counter quaternion sampling"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "uniform") {
			cpu_config.counter_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
		} else if (args[i + 1] == "world-up") {
			cpu_config.counter_quaternion_roll_mode = CounterQuaternionRollMode::WORLD_UP;
		} else {
			IO::print("'{}' is not a recognized counter quaternion roll mode! Supported options: uniform, world-up\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	// Legacy circular-window flags remain accepted by setting equal yaw/pitch limits.
	options.emplace_back(StringView { }, "counter-camera-valid-half-angle"_sv, "Sets equal path-window camera yaw/pitch rejection limits in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) {
		const float angle = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f);
		cpu_config.counter_camera_valid_yaw_degrees = angle;
		cpu_config.counter_camera_valid_pitch_degrees = angle;
	});
	options.emplace_back(StringView { }, "counter-single-ray-valid-half-angle"_sv, "Sets equal path-window single-ray yaw/pitch rejection limits in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) {
		const float angle = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f);
		cpu_config.counter_single_ray_valid_yaw_degrees = angle;
		cpu_config.counter_single_ray_valid_pitch_degrees = angle;
	});
	options.emplace_back(StringView { }, "counter-camera-valid-yaw"_sv, "Sets the path-window camera yaw rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_camera_valid_yaw_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 180.0f); });
	options.emplace_back(StringView { }, "counter-camera-valid-pitch"_sv, "Sets the path-window camera pitch rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_camera_valid_pitch_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f); });
	options.emplace_back(StringView { }, "counter-single-ray-valid-yaw"_sv, "Sets the path-window single-ray yaw rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_single_ray_valid_yaw_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 180.0f); });
	options.emplace_back(StringView { }, "counter-single-ray-valid-pitch"_sv, "Sets the path-window single-ray pitch rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_single_ray_valid_pitch_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f); });
	options.emplace_back(StringView { }, "counter-quaternion-single-ray"_sv, "Emits one counter-only forward path per position/quaternion instead of rendering a complete pixel frame"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_quaternion_single_ray = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "fps-uniform-quaternions"_sv, "Measures every FPS camera-keyframe position at this many globally fixed uniform rotations after one counter/collapse pass; zero preserves original camera rotations"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.fps_uniform_quaternion_count = Math::max(parse_arg_int(args[i + 1]), 0); });
	options.emplace_back(StringView { }, "fps-quaternion-distribution"_sv, "Selects uniform or path-cone FPS quaternion sampling"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "uniform") {
			cpu_config.fps_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
		} else if (args[i + 1] == "path-cone" || args[i + 1] == "path-window") {
			cpu_config.fps_quaternion_distribution = CounterQuaternionDistribution::PATH_CONE_REJECTION;
		} else if (args[i + 1] == "world-pitch-window") {
			cpu_config.fps_quaternion_distribution = CounterQuaternionDistribution::WORLD_PITCH_REJECTION;
		} else {
			IO::print("'{}' is not a recognized FPS quaternion distribution! Supported options: uniform, path-window, world-pitch-window\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back(StringView { }, "fps-quaternion-roll-mode"_sv, "Selects uniform camera roll or world-up zero roll for FPS quaternion validation"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "uniform") {
			cpu_config.fps_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
		} else if (args[i + 1] == "world-up") {
			cpu_config.fps_quaternion_roll_mode = CounterQuaternionRollMode::WORLD_UP;
		} else {
			IO::print("'{}' is not a recognized FPS quaternion roll mode! Supported options: uniform, world-up\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back(StringView { }, "fps-camera-valid-half-angle"_sv, "Sets equal path-window FPS yaw/pitch rejection limits in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) {
		const float angle = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f);
		cpu_config.fps_camera_valid_yaw_degrees = angle;
		cpu_config.fps_camera_valid_pitch_degrees = angle;
	});
	options.emplace_back(StringView { }, "fps-camera-valid-yaw"_sv, "Sets the path-window FPS yaw rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.fps_camera_valid_yaw_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 180.0f); });
	options.emplace_back(StringView { }, "fps-camera-valid-pitch"_sv, "Sets the path-window FPS pitch rejection limit in degrees"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.fps_camera_valid_pitch_degrees = Math::clamp(parse_arg_float(args[i + 1]), 0.1f, 90.0f); });
	options.emplace_back(StringView { }, "counter-frames"_sv, "Sets the number of camera-path positions used to collect BVH2 counters"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.counter_collection_frames = parse_arg_nonnegative_u64(args[i + 1]); });
	options.emplace_back(StringView { }, "fps-warmup-frames"_sv, "Sets the number of rebuilt-BVH warmup frames"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.fps_warmup_frames = parse_arg_nonnegative_u64(args[i + 1]); });
	options.emplace_back(StringView { }, "fps-frames"_sv, "Sets the number of rebuilt-BVH frames used for FPS measurement"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.fps_measurement_frames = parse_arg_nonnegative_u64(args[i + 1]); });

	options.emplace_back(StringView { }, "force-rebuild"_sv, "BVH will not be loaded from disk but rebuild from scratch"_sv, 0, [](const Array<StringView> & args, size_t i) { cpu_config.bvh_force_rebuild = true; });

	options.emplace_back("O"_sv,  "optimize"_sv,    "Enables or disables BVH optimzation post-processing step"_sv,               1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_bvh_optimization       = parse_arg_bool(args[i + 1]); });
	options.emplace_back("Ot"_sv, "opt-time"_sv,    "Sets time limit (in seconds) for BVH optimization"_sv,                      1, [](const Array<StringView> & args, size_t i) { cpu_config.bvh_optimizer_max_time        = parse_arg_int (args[i + 1]); });
	options.emplace_back("Ob"_sv, "opt-batches"_sv, "Sets a limit on the maximum number of batches used in BVH optimization"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.bvh_optimizer_max_num_batches = parse_arg_int (args[i + 1]); });

	options.emplace_back(StringView { }, "sah-node"_sv,   "Sets the SAH cost of an internal BVH node"_sv,                                                             1, [](const Array<StringView> & args, size_t i) { cpu_config.sah_cost_node = parse_arg_float(args[i + 1]); });
	options.emplace_back(StringView { }, "sah-leaf"_sv,   "Sets the SAH cost of a leaf BVH node"_sv,                                                                  1, [](const Array<StringView> & args, size_t i) { cpu_config.sah_cost_leaf = parse_arg_float(args[i + 1]); });
	options.emplace_back(StringView { }, "sbvh-alpha"_sv, "Sets the SBVH alpha constant. An alpha of 1 results in a regular BVH, alpha of 0 results in full SBVH"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.sbvh_alpha    = parse_arg_float(args[i + 1]); });

	options.emplace_back(StringView { }, "mipmap"_sv,     "Enables or disables texture mipmapping"_sv,                                                     1, [](const Array<StringView> & args, size_t i) { gpu_config.enable_mipmapping = parse_arg_bool(args[i + 1]); });
	options.emplace_back(StringView { }, "mip-filter"_sv, "Sets the downsampling filter for creating mipmaps: Supported options: box, lanczos, kaiser"_sv, 1, [](const Array<StringView> & args, size_t i) {
		if (args[i + 1] == "box") {
			cpu_config.mipmap_filter = MipmapFilterType::BOX;
		} else if (args[i + 1] == "lanczos") {
			cpu_config.mipmap_filter = MipmapFilterType::LANCZOS;
		} else if (args[i + 1] == "kaiser") {
			cpu_config.mipmap_filter = MipmapFilterType::KAISER;
		} else {
			IO::print("'{}' is not a recognized Mipmap Filter!\n"_sv, args[i + 1]);
			IO::exit(1);
		}
	});
	options.emplace_back("c"_sv, "compress"_sv, "Enables or disables texture block compression"_sv, 1, [](const Array<StringView> & args, size_t i) { cpu_config.enable_block_compression = parse_arg_bool(args[i + 1]); });

	options.emplace_back("h"_sv, "help"_sv, "Displays this message"_sv, 0, [&options](const Array<StringView> & args, size_t i) {
		for (int o = 0; o < options.size(); o++) {
			const Option & option = options[o];

			if (option.name_short.is_empty()) {
				IO::print("\t--{:16}{}\n"_sv, option.name_full, option.help_text);
			} else {
				IO::print("-{},\t--{:16}{}\n"_sv, option.name_short, option.name_full, option.help_text);
			}
		}
		IO::exit(EXIT_SUCCESS);
	});

	for (size_t i = 1; i < args.size(); i++) {
		StringView arg = args[i];
		String arg_name = Format(allocator).format("Arg {} ({})"_sv, i, arg);

		Parser parser(arg, arg_name.view());

		if (parser.match('-')) {
			bool use_full_name = parser.match('-');

			bool match = false;
			for (int o = 0; o < options.size(); o++) {
				const Option & option = options[o];

				const char * prev_cur = parser.cur;

				if (use_full_name) {
					match = parser.match(option.name_full);
				} else if (!option.name_short.is_empty()) {
					match = parser.match(option.name_short);
				}

				if (match) {
					if (parser.reached_end()) {
						if (i + option.num_args >= args.size()) {
							IO::print("Not enough arguments provided to option '{}'!\n"_sv, option.name_full);
							return;
						}

						option.action(args, i);
						i += option.num_args;

						break;
					} else {
						parser.cur = prev_cur;
						match = false;
					}
				}
			}

			if (!match) {
				IO::print("Unrecognized command line option '{}'\nUse --help for a list of valid options\n"_sv, arg);
			}
		} else {
			// Without explicit option, assume scene name
			cpu_config.scene_filenames.push_back(arg);
		}
	}
}

void Args::parse(int num_args, char ** args) {
	StackAllocator<KILOBYTES(4)> allocator;
	Array<StringView> arguments(num_args, &allocator);
	for (int i = 0; i < num_args; i++) {
		arguments[i] = StringView::from_c_str(args[i]);
	}
	parse_args(arguments, &allocator);
}
