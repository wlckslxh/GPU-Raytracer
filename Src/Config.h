#pragma once
#include "CUDA/Common.h"

#include "Core/Array.h"
#include "Core/String.h"

inline GPUConfig gpu_config = { };

enum struct IntegratorType {
	PATHTRACER,
	AO
};

enum struct OutputFormat {
	EXR,
	PPM
};

enum struct CounterCostMode {
	ADDITIVE,
	COUNTER_ONLY,
	MAXIMUM
};

enum struct CounterQuaternionDistribution {
	UNIFORM,
	WORLD_HORIZON_SINE,
	PATH_CONE_REJECTION,
	WORLD_PITCH_REJECTION
};

enum struct CounterQuaternionRollMode {
	UNIFORM,
	WORLD_UP
};

enum struct MipmapFilterType {
	BOX,
	LANCZOS,
	KAISER
};

enum struct BVHType {
	BVH,  // Binary SAH-based BVH
	SBVH, // Binary SAH-based Spatial BVH
	BVH4, // Quaternary BVH,              constructed by collapsing the binary BVH
	BVH8  // Compressed Wide BVH (8 way), constructed by collapsing the binary BVH
};

struct CPUConfig {
	// CUDA render target resolution. Scene film settings and --width/--height modify these.
	int initial_width  = 2560;
	int initial_height = 1440;

	// SDL window size. This only controls presentation and GUI size.
	int initial_window_width  = 1280;
	int initial_window_height = 720;

	Array<String> scene_filenames;
	String        sky_filename;

	IntegratorType integrator = IntegratorType::PATHTRACER;

	OutputFormat screenshot_format = OutputFormat::PPM;

	int    output_sample_index = INVALID;
	String output_filename     = "render.ppm"_sv;
	// Optional one-based sample from an evenly spaced camera_keyframes path.
	// A negative index preserves the normal scene camera preset behavior.
	int camera_keyframe_sample_index = -1;
	int camera_keyframe_sample_count = 0;
	// Optional one-based counter-camera view selected for an ordinary render.
	// A negative value preserves the normal scene camera preset behavior.
	int counter_camera_view_index = -1;

	bool bvh_force_rebuild        = false;
	bool enable_bvh_optimization  = false;
	bool enable_block_compression = true;
	bool enable_scene_update      = false;

	// Reproducible camera-path experiments. Counter collection and FPS timing
	// are deliberately independent: a normal FPS run does not allocate or
	// update traversal counters.
	// Master switch for the BVH2 -> BVH8 conversion/measurement experiment.
	// When false, the renderer keeps and traces the BVH selected by bvh_type.
	bool     enable_bvh2_to_bvh8_experiment = false;
	bool     enable_bvh2_to_bvh4_experiment = false;
	bool     enable_bvh_counter_collection = true;
	// Prefer counter_camera_views during pixel-counter collection when the
	// manifest provides them. Disable this to collect and measure FPS on the
	// same camera_keyframes path.
	bool     use_dedicated_counter_camera_views = true;
	// Keep the historical FPS path by default. Experiments can opt into timing
	// the same dedicated counter-camera path used for counter collection.
	bool     use_dedicated_fps_camera_views = false;
	// Use the manifest's discrete enclosed_camera_views as fixed stations for
	// counter collection and FPS quaternion validation. Stations are cycled;
	// positions and rotations are never interpolated. This is opt-in so all
	// historical camera_keyframes/counter_camera_views experiments are unchanged.
	bool     use_enclosed_camera_views = false;
	// Records the number of camera/path rays traced at every bounce while the
	// source BVH2 is active. This is a measurement-only mode: it stops after
	// collection and does not collapse to BVH8.
	bool     enable_bounce_ray_count_dump = false;
	bool     enable_experiment_fps_measurement = true;
	// Bracket only MEASURING_FPS with the CUDA profiler API. Nsight Systems can
	// use this range to exclude counter collection, collapse, upload and warmup.
	bool     profile_fps_cuda_kernels = false;
	bool     exit_after_experiment = false;
	// Optional filename tag used to keep otherwise identical experiment rows
	// from different camera/evaluation protocols in separate CSV files.
	String   experiment_tag;
	// Controls the BVH2 -> BVH8 experiment conversion performed after counter
	// collection. These are kept in CPUConfig so a batch run can set them per
	// process without editing source files.
	bool     enable_counter_collapse = true;
	bool     enable_wald_collapse = false;
	// Relative weight of the measured traversal term. In additive mode zero
	// recovers the surface-area collapse; one preserves the original blend.
	float    counter_cost_lambda = 1.0f;
	CounterCostMode counter_cost_mode = CounterCostMode::ADDITIVE;
	// Optionally collect primary/path-ray and shadow-ray BVH visits separately,
	// normalize each distribution by its local BVH root, then collapse with
	// (primary_probability + shadow_counter_weight * shadow_probability) /
	// (1 + shadow_counter_weight).
	bool     separate_primary_shadow_counters = false;
	float    shadow_counter_weight = 1.0f;
	// Keep the earlier P + w*S experiment reproducible alongside the newer
	// root-normalized probability mixture.
	bool     normalize_primary_shadow_counters = true;
	// Exclusive BVH2 depth limit for counter-guided collapse. -1 applies the
	// counter at every depth; 0 reproduces the surface-area-only collapse.
	int      counter_collapse_max_depth = -1;
	// Preserve the original counter-collapse leaf cost by default. When false,
	// a collapsed 2- or 3-primitive leaf is additionally charged per primitive.
	bool     legacy_counter_primitive_cost = true;
	// Gu et al. CBTC-RD: use visit-count ratio for sufficiently sampled
	// children, otherwise fall back to the surface-area ratio. This is kept
	// separate from the project's existing counter-aware heuristic.
	bool     enable_gu_rdtc = false;
	uint64_t gu_rdtc_threshold = 32ull;
	// Logical hybrid RDTC encoded entirely as BVH8: important upper nodes may
	// expand to eight children, while stopped binary subtrees are represented by
	// two-child BVH8 nodes. This preserves the existing BVH8 GPU traversal.
	bool     enable_gu_hybrid_bvh8 = false;
	// Physical RDTC hybrid: only the threshold-qualified upper prefix is
	// represented by compact variable-width nodes. Stopped children directly
	// reference the original resident BVH2 and use binary traversal.
	bool     enable_gu_hybrid_bvh2 = false;
	// Match the paper's sparse probe protocol: the camera ray locates a surface
	// without contributing counters, then exactly one continuation ray is
	// counted. NEE shadow traversal and deeper bounces are excluded.
	bool     enable_gu_paper_sampling = false;
	// Gu et al. pre-rendering: trace one camera pixel per tile on each
	// camera-keyframe sample, then build CBTC-RD from those Pass-test counts.
	// The samples-per-pixel setting is independent of the timed render SPP so
	// the paper's 32-sample setup and the renderer's SPP1 setup are both usable.
	bool     enable_gu_sparse_pixel_sampling = false;
	int      gu_sparse_tile_size = 16;
	int      gu_sparse_samples_per_pixel = 32;
	uint32_t gu_sparse_seed = 1u;
	// Writes a separate end-to-end pipeline row containing sparse pre-render,
	// BVH contraction/upload and timed-render costs.  This is independent from
	// the historical FPS CSV schema so older experiment files remain appendable.
	bool     enable_gu_pipeline_timing = false;
	// Executes Gu's sampling pipeline independently for every camera frame:
	// sparse BVH2 pre-render -> CBTC-RD contraction/upload -> full BVH8 render.
	// The source BVH2 remains resident so the next frame can start from it.
	bool     enable_gu_per_frame_pipeline = false;
	// The collection pass and the timed render may intentionally use different
	// path lengths.  This permits, for example, a primary-ray distribution to
	// guide a full path-tracing measurement.
	int      counter_collection_bounces = 1;
	// When enabled, collection traces continue until counter_collection_bounces
	// unless they miss or are absorbed by the scene.  The user's normal Russian
	// roulette setting is restored before the post-conversion FPS pass.
	bool     disable_russian_roulette_during_counter_collection = false;
	// Replace camera rays with counter-only paths emitted from unique scene
	// vertices into the cosine-weighted hemisphere around each vertex normal.
	// These paths reuse traversal and BSDF sampling but never write render AOVs.
	bool     enable_vertex_counter_rays = false;
	int      counter_rays_per_vertex = 1;
	// Generate NEE shadow rays for synthetic vertex paths independently of
	// whether primary and shadow visit counters are stored separately.
	// Synthetic vertex counter paths include NEE shadow-ray visits by default.
	// Pass --vertex-counter-shadow-nee false only for an explicit path-only ablation.
	bool     enable_vertex_counter_shadow_nee = true;
	// Blend uniform unique-vertex sampling with representative world-space
	// surface-area sampling while preserving the original total ray budget.
	// 0 is the historical uniform mode; 1 is pure area-proportional sampling.
	float    vertex_counter_area_weight = 0.0f;
	// Attribute counter samples only to final closest-hit paths for regular
	// rays and first blocking paths for shadow rays.
	bool     enable_closest_hit_path_counter = false;
	int      measurement_bounces = 10;
	// Number of complete camera paths dispatched per pixel in one rendered
	// frame. Each path uses an independent sample index.
	int      rays_per_pixel_per_frame = 1;
	// Zero preserves the historical camera-keyframe orientation. A positive
	// value enables a globally generated set of uniformly distributed camera
	// rotations and reuses all of them at every counter-path position.
	int      counter_quaternions_per_position = 0;
	// UNIFORM preserves the fixed-seed Shoemake sequence used by the existing
	// experiments. WORLD_HORIZON_SINE samples directions around the world-space
	// equator (+Y is the pole) with density proportional to sin(theta)^power.
	CounterQuaternionDistribution counter_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
	float    counter_quaternion_horizon_power = 1.0f;
	// Mixture weight between uniform directions (0) and horizon-weighted
	// directions (1). Roll remains uniform for both camera distributions.
	float    counter_quaternion_horizon_mix = 1.0f;
	// UNIFORM preserves the previous SO(3)/random-roll experiments. WORLD_UP
	// keeps the sampled forward direction but removes camera roll.
	CounterQuaternionRollMode counter_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
	// PATH_CONE_REJECTION keeps only Shoemake-uniform quaternion candidates
	// whose forward axis lies inside this local yaw/pitch window around the
	// interpolated camera-keyframe forward axis. WORLD_PITCH_REJECTION instead
	// treats pitch as absolute elevation from the world XZ plane and leaves yaw
	// unrestricted. Camera and synthetic single-ray collection use separate
	// ranges because a full camera frame covers its FOV.
	float    counter_camera_valid_yaw_degrees = 180.0f;
	float    counter_camera_valid_pitch_degrees = 90.0f;
	float    counter_single_ray_valid_yaw_degrees = 180.0f;
	float    counter_single_ray_valid_pitch_degrees = 90.0f;
	// False renders one complete pixel frame for every position/quaternion pair.
	// True emits exactly one counter-only path along the rotated camera forward
	// direction for every pair, independently of resolution and SPP.
	bool     counter_quaternion_single_ray = false;
	// Zero preserves the historical FPS camera rotations. A positive value
	// measures the same camera-keyframe positions once for each independently
	// generated, globally fixed uniform rotation after a single BVH collapse.
	int      fps_uniform_quaternion_count = 0;
	CounterQuaternionDistribution fps_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
	CounterQuaternionRollMode fps_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
	float    fps_camera_valid_yaw_degrees = 180.0f;
	float    fps_camera_valid_pitch_degrees = 90.0f;
	uint64_t counter_collection_frames = 200ull;
	uint64_t fps_warmup_frames = 10ull;
	uint64_t fps_measurement_frames = 200ull;

	uint64_t counter_collection_render_frames() const {
		// Single-ray quaternion sampling batches every orientation at one path
		// position into the same GPU dispatch. Full-frame sampling still renders
		// one complete frame for every position/orientation pair.
		if (counter_quaternion_single_ray && counter_quaternions_per_position > 0) {
			return counter_collection_frames;
		}
		const uint64_t orientations = counter_quaternions_per_position > 0
			? uint64_t(counter_quaternions_per_position) : 1ull;
		return counter_collection_frames * orientations;
	}

	MipmapFilterType mipmap_filter = MipmapFilterType::BOX;

	BVHType bvh_type = BVHType::BVH8;

	float sah_cost_node = 4.0f;
	float sah_cost_leaf = 1.0f;

	float sbvh_alpha = 10e-5f; // Alpha parameter for SBVH construction, alpha == 1 means regular BVH, alpha == 0 means full SBVH

	int bvh_optimizer_max_time        = 60000; // Time limit in milliseconds
	int bvh_optimizer_max_num_batches = 1000;
};

inline CPUConfig cpu_config = { };
