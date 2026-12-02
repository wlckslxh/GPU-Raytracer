#pragma once
#include "Core/Random.h"
#include "CUDA/Common.h"

#include "Device/CUDAModule.h"
#include "Device/CUDAKernel.h"
#include "Device/CUDAMemory.h"
#include "Device/CUDAEvent.h"
#include "Device/CUDAContext.h"

#include "BVH/Builders/SAHBuilder.h"
#include "BVH/Converters/BVHConverter.h"
#include "BVH/GuHybrid.h"

#include "Renderer/Scene.h"

#include "Util/PMJ.h"


// Mirror CUDA vector types
struct alignas(8)  float2 { float x, y; };
struct             float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };

struct alignas(8)  int2 { int x, y; };
struct             int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };

struct Matrix3x4 {
	float cells[12];
};

struct CUDAVector3_SoA {
	CUDAMemory::Ptr<float> x;
	CUDAMemory::Ptr<float> y;
	CUDAMemory::Ptr<float> z;

	inline void init(int buffer_size) {
		x = CUDAMemory::malloc<float>(buffer_size);
		y = CUDAMemory::malloc<float>(buffer_size);
		z = CUDAMemory::malloc<float>(buffer_size);
	}

	inline void free() {
		CUDAMemory::free(x);
		CUDAMemory::free(y);
		CUDAMemory::free(z);
	}
};

// Arbitrary Output Variable
struct AOV {
	CUDAMemory::Ptr<float4> framebuffer;
	CUDAMemory::Ptr<float4> accumulator;
};

struct Integrator {
	Scene & scene;

	bool invalidated_scene      = true;
	bool invalidated_sky        = true;
	bool invalidated_materials  = true;
	bool invalidated_mediums    = true;
	bool invalidated_camera     = true;
	bool invalidated_gpu_config = true;
	bool invalidated_aovs       = true;
	//jichan add
	bool invalidated_light_sampling = false;

	int screen_width;
	int screen_height;
	int screen_pitch;

	int pixel_count;

	int sample_index = 0;

	enum struct PixelQueryStatus {
		INACTIVE,
		PENDING,
		OUTPUT_READY
	} pixel_query_status = PixelQueryStatus::INACTIVE;

	PixelQuery pixel_query = { INVALID, INVALID, INVALID };

	CUDAModule::Global global_pixel_query;

	CUDAModule cuda_module;

	CUstream memory_stream = { };

	CUgraphicsResource resource_accumulator;
	CUsurfObject       surf_accumulator;

	union alignas(float4) CUDAMaterial {
		struct {
			Vector3 emission;
		} light;
		struct {
			Vector3 diffuse;
			int     texture_id;
		} diffuse;
		struct {
			Vector3 diffuse;
			int     texture_id;
			float   linear_roughness;
		} plastic;
		struct {
			Vector3 base_color;
			int     base_color_texture_id;
			float   metallic;
			float   linear_roughness;
			int     metallic_roughness_texture_id;
			int     alpha_masked;
			float   alpha;
			float   alpha_cutoff;
			int     base_color_texture_is_srgb;
			float   occlusion_strength;
		} pbr_metallic_roughness;
		struct {
			int   medium_id;
			float ior;
			float linear_roughness;
		} dielectric;
		struct {
			Vector3 eta;
			float   linear_roughness;
			Vector3 k;
		} conductor;

		CUDAMaterial() { }
	};

	CUDAMemory::Ptr<Material::Type> ptr_material_types;
	CUDAMemory::Ptr<CUDAMaterial>   ptr_materials;
	CUDAMemory::Ptr<int>            ptr_material_emissive_texture_ids;
	CUDAMemory::Ptr<int>            ptr_material_emissive_texture_is_srgb;
	CUDAMemory::Ptr<int>            ptr_material_normal_texture_ids;
	CUDAMemory::Ptr<int>            ptr_material_occlusion_texture_ids;
	CUDAMemory::Ptr<Vector4>        ptr_material_emissions;

	struct alignas(float4) CUDAMedium {
		Vector3 sigma_a;
		float   g;
		Vector3 sigma_s;
	};
	CUDAMemory::Ptr<CUDAMedium> ptr_media;

	struct CUDATexture {
		CUtexObject texture;
		float       lod_bias;
	};

	Array<CUDATexture>      textures;
	Array<CUmipmappedArray> texture_arrays;

	CUDAMemory::Ptr<CUDATexture> ptr_textures;

	struct CUDATriangle {
		Vector3 position_0;
		Vector3 position_edge_1;
		Vector3 position_edge_2;

		Vector3 normal_0;
		Vector3 normal_edge_1;
		Vector3 normal_edge_2;

		Vector2 tex_coord_0;
		Vector2 tex_coord_edge_1;
		Vector2 tex_coord_edge_2;
	};

	CUDAMemory::Ptr<CUDATriangle> ptr_triangles;
	CUDAMemory::Ptr<int>          ptr_triangle_material_ids;
	CUDAMemory::Ptr<CUDATriangle> ptr_triangles_wide;
	CUDAMemory::Ptr<int>          ptr_triangle_material_ids_wide;

	CUDAMemory::Ptr<BVHNode2>  ptr_bvh_nodes_2;
	CUDAMemory::Ptr<BVHNode4>  ptr_bvh_nodes_4;
	CUDAMemory::Ptr<BVHNode8>  ptr_bvh_nodes_8;
	CUDAMemory::Ptr<GuHybridNode> ptr_gu_hybrid_nodes;
	CUDAMemory::Ptr<uint32_t> ptr_gu_hybrid_mesh_root_refs;
	size_t gu_hybrid_node_capacity = 0;
	Array<GuHybridNode> gu_hybrid_nodes;
	Array<uint32_t> gu_hybrid_mesh_root_refs;
	uint32_t gu_hybrid_tlas_root_ref = 0;
	//jichan add
	CUDAMemory::Ptr<uint64_t>  ptr_bvh_counter;
	CUDAMemory::Ptr<uint64_t>  ptr_bvh_counter_shadow;
	CUDAMemory::Ptr<uint64_t> ptr_triangle_counter;
	CUDAMemory::Ptr<uint64_t> ptr_mesh_counter;
	CUDAMemory::Ptr<int>      ptr_bvh2_parent_indices;
	size_t bvh_counter_count = 0;
	size_t triangle_counter_count = 0;
	size_t mesh_counter_count = 0;
	uint64_t bvh_counter_dumped = 0;
	CUDAMemory::Ptr<bool> ptr_counter_mode;
	CUDAMemory::Ptr<bool> ptr_closest_hit_path_counter_mode;
	Array<uint64_t> bvh_counter_results;
	Array<uint64_t> bvh_counter_shadow_results;
	Array<uint64_t> triangle_counter_results;
	Array<uint64_t> mesh_counter_results;

	CUDAMemory::Ptr<int>       ptr_mesh_bvh_root_indices;
	CUDAMemory::Ptr<int>       ptr_mesh_material_ids;
	CUDAMemory::Ptr<Matrix3x4> ptr_mesh_transforms;
	CUDAMemory::Ptr<Matrix3x4> ptr_mesh_transforms_inv;
	CUDAMemory::Ptr<Matrix3x4> ptr_mesh_transforms_prev;

	int       * pinned_mesh_bvh_root_indices             = nullptr;
	int       * pinned_mesh_material_ids                 = nullptr;
	Matrix3x4 * pinned_mesh_transforms                   = nullptr;
	Matrix3x4 * pinned_mesh_transforms_inv               = nullptr;
	Matrix3x4 * pinned_mesh_transforms_prev              = nullptr;
	float     * pinned_light_mesh_cumulative_probability = nullptr;
	int2      * pinned_light_mesh_triangle_span          = nullptr;
	int       * pinned_light_mesh_transform_indices      = nullptr;

	BVH2                 tlas_raw;
	OwnPtr<BVH>          tlas;
	OwnPtr<SAHBuilder>   tlas_builder;
	OwnPtr<BVHConverter> tlas_converter;

	Array<int> reverse_indices;

	Array<int> mesh_data_bvh_offsets;
	Array<int> mesh_data_triangle_offsets;

	CUDAModule::Global global_camera;
	CUDAModule::Global global_sky_scale;
	CUDAModule::Global global_config;
	CUDAModule::Global global_buffer_sizes;

	CUarray     sky_array;
	CUtexObject sky_texture;

	CUDAMemory::Ptr<PMJ::Point>     ptr_pmj_samples;
	CUDAMemory::Ptr<unsigned short> ptr_blue_noise_textures;

	CUDAEventPool event_pool;

	AOV aovs[size_t(AOVType::COUNT)];
	CUDAModule::Global global_aovs;

	enum class ExperimentState : uint8_t {
		IDLE,
		PREPARING_WIDE_BVH,
		COLLECTING_COUNTERS,
		WARMING_UP_FPS,
		MEASURING_FPS,
		GU_SAMPLING_FRAME,
		GU_RENDERING_FRAME,
		FINISHED
	};
	ExperimentState experiment_state = ExperimentState::IDLE;
	uint64_t measuringFrame = 0;
	uint64_t fps_rotation_index = 0;
	uint64_t fps_station_index = 0;
	double total_frame_time_ms = 0.0;
	float experiment_fps = 0.0f;
	bool experiment_finished = false;
	bool counter_mode = false;
	bool counterCollapse = true;
	bool waldCollapse = false;
	bool guRDTC = false;
	bool russian_roulette_disabled_for_counter_collection = false;
	bool russian_roulette_before_counter_collection = true;
	uint64_t guRDTCThreshold = 32ull;
	uint64_t guHybridOutputNodeCount = 0;
	uint64_t guHybridTwoChildNodeCount = 0;
	uint64_t guHybridStoppedNodeCount = 0;
	uint64_t guHybridExpandedNodeCount = 0;
	uint64_t guHybridVisitedNodeCount = 0;
	uint64_t guHybridSingleLeafRootCount = 0;
	int guHybridMaximumChildCount = 0;
	BVHType source_bvh_type = BVHType::BVH;
	BVHType target_wide_bvh_type = BVHType::BVH8;

	Integrator(Scene & scene) : scene(scene) {
		source_bvh_type = cpu_config.bvh_type;
		counterCollapse = cpu_config.enable_counter_collapse;
		waldCollapse = cpu_config.enable_wald_collapse;
		guRDTC = cpu_config.enable_gu_rdtc;
		guRDTCThreshold = cpu_config.gu_rdtc_threshold;
		if (cpu_config.enable_gu_hybrid_bvh8 && !guRDTC) {
			IO::print("Gu hybrid BVH8 requires --gu-rdtc true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_hybrid_bvh2 && !guRDTC) {
			IO::print("Gu BVH2-preserving hybrid requires --gu-rdtc true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_hybrid_bvh2 && cpu_config.enable_gu_hybrid_bvh8) {
			IO::print("Select either --gu-hybrid-bvh2 or legacy --gu-hybrid-bvh8, not both.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_hybrid_bvh2 && cpu_config.separate_primary_shadow_counters) {
			IO::print("Gu BVH2-preserving hybrid currently requires one distribution-specific counter stream.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_sparse_pixel_sampling && !guRDTC) {
			IO::print("Gu sparse-pixel sampling requires --gu-rdtc true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_sparse_pixel_sampling &&
			(cpu_config.enable_vertex_counter_rays || cpu_config.counter_quaternions_per_position > 0)) {
			IO::print("Gu sparse-pixel sampling cannot be combined with vertex or quaternion counter rays.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_sparse_pixel_sampling && cpu_config.use_enclosed_camera_views) {
			IO::print("Gu sparse-pixel sampling uses camera_keyframes, not enclosed_camera_views.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_paper_sampling && !cpu_config.enable_gu_sparse_pixel_sampling) {
			IO::print("Gu paper sampling requires --gu-sparse-pixels true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_paper_sampling && cpu_config.counter_collection_bounces < 2) {
			IO::print("Gu paper sampling requires --counter-bounces at least 2.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_pipeline_timing && !guRDTC) {
			IO::print("Gu pipeline timing requires --gu-rdtc true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_gu_per_frame_pipeline &&
			(!guRDTC || !cpu_config.enable_gu_sparse_pixel_sampling ||
			 !cpu_config.enable_bvh2_to_bvh8_experiment ||
			 !cpu_config.enable_bvh_counter_collection)) {
			IO::print("Gu per-frame pipeline requires BVH2->BVH8, counter collection, --gu-rdtc true and --gu-sparse-pixels true.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.counter_quaternions_per_position > 0 && cpu_config.enable_vertex_counter_rays) {
			IO::print("Uniform camera-quaternion counter sampling cannot be combined with vertex counter rays.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.counter_quaternion_single_ray && cpu_config.counter_quaternions_per_position <= 0) {
			IO::print("Quaternion single-ray counter mode requires --counter-quaternions-per-position greater than zero.\n"_sv);
			IO::exit(1);
		}
		if (cpu_config.enable_bvh2_to_bvh8_experiment && cpu_config.enable_bvh2_to_bvh4_experiment) {
			IO::print("Only one of --bvh2-to-bvh4-experiment and --bvh2-to-bvh8-experiment may be enabled.\n"_sv);
			IO::exit(1);
		}
		const bool wide_bvh_experiment =
			cpu_config.enable_bvh2_to_bvh8_experiment || cpu_config.enable_bvh2_to_bvh4_experiment;
		if (wide_bvh_experiment) {
			target_wide_bvh_type = cpu_config.enable_bvh2_to_bvh4_experiment ? BVHType::BVH4 : BVHType::BVH8;
			if (target_wide_bvh_type == BVHType::BVH4 && guRDTC) {
				IO::print("Gu RDTC is currently supported only by the BVH8 experiment path.\n"_sv);
				IO::exit(1);
			}
			// A geometric collapse does not consume traversal counters. Do not run
			// the BVH2 collection pass or allocate its counter buffers in that case.
			counter_mode = cpu_config.enable_bvh_counter_collection && (counterCollapse || guRDTC);
			if (cpu_config.enable_gu_per_frame_pipeline) {
				gpu_config.num_bounces = cpu_config.counter_collection_bounces;
				experiment_state = ExperimentState::GU_SAMPLING_FRAME;
			} else if (counter_mode || cpu_config.enable_bounce_ray_count_dump) {
				gpu_config.num_bounces = cpu_config.counter_collection_bounces;
				if (cpu_config.disable_russian_roulette_during_counter_collection) {
					russian_roulette_before_counter_collection = gpu_config.enable_russian_roulette;
					gpu_config.enable_russian_roulette = false;
					russian_roulette_disabled_for_counter_collection = true;
				}
				experiment_state = ExperimentState::COLLECTING_COUNTERS;
			} else {
				gpu_config.num_bounces = cpu_config.measurement_bounces;
				// Geometry uploads exist only after cuda_init, so conversion is
				// deferred to the first Pathtracer::render call.
				experiment_state = ExperimentState::PREPARING_WIDE_BVH;
			}
		}
		CUDACALL(cuStreamCreate(&memory_stream, CU_STREAM_NON_BLOCKING));
	}

	virtual void cuda_init(unsigned frame_buffer_handle, int screen_width, int screen_height) {
		scene.camera.update(0.0f);
		scene.update(0.0f);

		scene.has_diffuse    = false;
		scene.has_plastic    = false;
		scene.has_dielectric = false;
		scene.has_conductor  = false;
		scene.has_lights     = false;

		invalidated_scene      = true;
		invalidated_sky        = true;
		invalidated_materials  = true;
		invalidated_mediums    = true;
		invalidated_gpu_config = true;
		invalidated_aovs       = true;

		size_t bytes_available = CUDAContext::get_available_memory();
		size_t bytes_allocated = CUDAContext::total_memory - bytes_available;
		IO::print("CUDA Memory allocated: {} KB ({} MB)\n"_sv,   bytes_allocated >> 10, bytes_allocated >> 20);
		IO::print("CUDA Memory free:      {} KB ({} MB)\n\n"_sv, bytes_available >> 10, bytes_available >> 20);
	}

	virtual void cuda_free() {
		resize_free();
		cuda_module.free();
	}

	void init_globals();
	void init_materials();
	void init_geometry();
	void init_sky();
	void init_rng();
	void init_aovs();

	void free_materials();
	void free_geometry();
	void free_sky();
	void free_rng();
	void free_aovs();

	virtual void resize_free() = 0;
	virtual void resize_init(unsigned frame_buffer_handle, int width, int height) = 0;

	      AOV & get_aov(AOVType aov_type)       { return aovs[size_t(aov_type)]; }
	const AOV & get_aov(AOVType aov_type) const { return aovs[size_t(aov_type)]; }

	void aov_enable (AOVType aov_type) { gpu_config.aov_mask |=  (1u << int(aov_type)); invalidated_aovs = true; }
	void aov_disable(AOVType aov_type) { gpu_config.aov_mask &= ~(1u << int(aov_type)); invalidated_aovs = true; }

	bool aov_is_enabled(AOVType aov_type) const { return gpu_config.aov_mask & (1u << int(aov_type)); }

	void aovs_clear_to_zero(CUstream stream);
	void aovs_clear_to_zero() { aovs_clear_to_zero(memory_stream); }

	bool aov_render_gui_checkbox(AOVType aov_type, const char * aov_name);

	void build_tlas();
	void update_bvh2_parent_indices();

	virtual void update(float delta, Allocator * frame_allocator);
	virtual void render() = 0;

	virtual void render_gui() = 0;

	void set_pixel_query(int x, int y) {
		if (x < 0 || y < 0 || x >= screen_width || y >= screen_height) return;

		y = screen_height - y; // Y-coordinate is inverted

		pixel_query.pixel_index = x + y * screen_pitch;
		pixel_query.mesh_id     = INVALID;
		pixel_query.triangle_id = INVALID;
		global_pixel_query.set_value_async(pixel_query, memory_stream);

		pixel_query_status = PixelQueryStatus::PENDING;
	}

	// Helper method to calculate the optimal launch bounds for the BVH traversal kernels
	template<size_t BVH_STACK_ELEMENT_SIZE>
	void kernel_trace_calc_grid_and_block_size(CUDAKernel & kernel) {
		CUoccupancyB2DSize block_size_to_shared_memory = [](int block_size) {
			return size_t(block_size) * SHARED_STACK_SIZE * BVH_STACK_ELEMENT_SIZE;
		};

		int grid, block;
		CUDACALL(cuOccupancyMaxPotentialBlockSize(&grid, &block, kernel.kernel, block_size_to_shared_memory, 0, 0));

		int block_x = WARP_SIZE;
		int block_y = block / WARP_SIZE;

		kernel.set_block_dim(block_x, block_y, 1);
		kernel.set_grid_dim(1, grid, 1);
		kernel.set_shared_memory(block_size_to_shared_memory(block));
	};

	//jichan add
	void collapseBVH();
	void build_gu_hybrid_bvh2();
	void activate_source_bvh2();
};
