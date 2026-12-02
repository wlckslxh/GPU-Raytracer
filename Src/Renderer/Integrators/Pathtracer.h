#pragma once
#include <vector>
#include "Renderer/Integrators/Integrator.h"
#include "Renderer/Material.h"
#include "Math/Vector4.h"

struct TraceBuffer {
	CUDAVector3_SoA ray_origin;
	CUDAVector3_SoA ray_direction;

	CUDAMemory::Ptr<float4> hits;

	CUDAMemory::Ptr<float> cone_angle;
	CUDAMemory::Ptr<float> cone_width;

	CUDAMemory::Ptr<int> medium;

	CUDAMemory::Ptr<int> pixel_index_and_flags;
	CUDAVector3_SoA      throughput;

	CUDAMemory::Ptr<float> last_pdf;

	void init(int buffer_size) {
		ray_origin   .init(buffer_size);
		ray_direction.init(buffer_size);

		hits = CUDAMemory::malloc<float4>(buffer_size);

		cone_angle = CUDAMemory::malloc<float>(buffer_size);
		cone_width = CUDAMemory::malloc<float>(buffer_size);

		medium = CUDAMemory::malloc<int>(buffer_size);

		pixel_index_and_flags = CUDAMemory::malloc<int>(buffer_size);
		throughput.init(buffer_size);

		last_pdf = CUDAMemory::malloc<float>(buffer_size);
	}

	void free() {
		ray_origin.free();
		ray_direction.free();

		CUDAMemory::free(hits);

		CUDAMemory::free(cone_angle);
		CUDAMemory::free(cone_width);

		CUDAMemory::free(medium);

		CUDAMemory::free(pixel_index_and_flags);
		throughput.free();

		CUDAMemory::free(last_pdf);
	}
};

struct MaterialBuffer {
	CUDAVector3_SoA direction;

	CUDAMemory::Ptr<float4> hits;

	CUDAMemory::Ptr<float> cone_angle;
	CUDAMemory::Ptr<float> cone_width;

	CUDAMemory::Ptr<int> medium;

	CUDAMemory::Ptr<int> pixel_index;
	CUDAVector3_SoA      throughput;

	void init(int buffer_size) {
		direction.init(buffer_size);

		hits = CUDAMemory::malloc<float4>(buffer_size);

		cone_angle = CUDAMemory::malloc<float>(buffer_size);
		cone_width = CUDAMemory::malloc<float>(buffer_size);

		medium = CUDAMemory::malloc<int>(buffer_size);

		pixel_index = CUDAMemory::malloc<int>(buffer_size);
		throughput.init(buffer_size);
	}

	void free() {
		direction.free();

		CUDAMemory::free(hits);

		CUDAMemory::free(cone_angle);
		CUDAMemory::free(cone_width);

		CUDAMemory::free(medium);

		CUDAMemory::free(pixel_index);
		throughput.free();
	}
};

struct ShadowRayBuffer {
	CUDAVector3_SoA ray_origin;
	CUDAVector3_SoA ray_direction;

	CUDAMemory::Ptr<float>  max_distance;
	CUDAMemory::Ptr<float4> illumination_and_pixel_index;

	void init(int buffer_size) {
		ray_origin   .init(buffer_size);
		ray_direction.init(buffer_size);

		max_distance                 = CUDAMemory::malloc<float> (buffer_size);
		illumination_and_pixel_index = CUDAMemory::malloc<float4>(buffer_size);
	}

	void free() {
		ray_origin.free();
		ray_direction.free();

		CUDAMemory::free(max_distance);
		CUDAMemory::free(illumination_and_pixel_index);
	}
};
struct BufferSizes {
	int trace     [MAX_BOUNCES];
	int diffuse   [MAX_BOUNCES];
	int plastic   [MAX_BOUNCES];
	int pbr_metallic_roughness[MAX_BOUNCES];
	int dielectric[MAX_BOUNCES];
	int conductor [MAX_BOUNCES];
	int shadow    [MAX_BOUNCES];

	int rays_retired       [MAX_BOUNCES];
	int rays_retired_shadow[MAX_BOUNCES];

	void reset(int batch_size) {
		memset(trace,               0, sizeof(trace));
		memset(diffuse,             0, sizeof(diffuse));
		memset(plastic,             0, sizeof(plastic));
		memset(pbr_metallic_roughness, 0, sizeof(pbr_metallic_roughness));
		memset(dielectric,          0, sizeof(dielectric));
		memset(conductor,           0, sizeof(conductor));
		memset(shadow,              0, sizeof(shadow));
		memset(rays_retired,        0, sizeof(rays_retired));
		memset(rays_retired_shadow, 0, sizeof(rays_retired_shadow));

		trace[0] = batch_size;
	}
};

struct Pathtracer final : Integrator {
	CUDAKernel kernel_integrate_dielectric;
	CUDAKernel kernel_integrate_conductor;
	CUDAKernel kernel_average_dielectric;
	CUDAKernel kernel_average_conductor;

	CUDAKernel kernel_generate;
	CUDAKernel kernel_generate_gu_sparse_pixel;
	CUDAKernel kernel_generate_vertex_counter;
	CUDAKernel kernel_generate_quaternion_counter;
	CUDAKernel kernel_trace_bvh2;
	CUDAKernel kernel_trace_bvh4;
	CUDAKernel kernel_trace_bvh8;
	CUDAKernel kernel_trace_gu_hybrid;
	CUDAKernel kernel_sort;
	CUDAKernel kernel_material_diffuse;
	CUDAKernel kernel_material_plastic;
	CUDAKernel kernel_material_pbr_metallic_roughness;
	CUDAKernel kernel_material_dielectric;
	CUDAKernel kernel_material_conductor;
	CUDAKernel kernel_trace_shadow_bvh2;
	CUDAKernel kernel_trace_shadow_bvh4;
	CUDAKernel kernel_trace_shadow_bvh8;
	CUDAKernel kernel_trace_shadow_gu_hybrid;

	CUDAKernel * kernel_trace        = nullptr;
	CUDAKernel * kernel_trace_shadow = nullptr;

	CUDAKernel kernel_svgf_reproject;
	CUDAKernel kernel_svgf_variance;
	CUDAKernel kernel_svgf_atrous;
	CUDAKernel kernel_svgf_finalize;

	CUDAKernel kernel_taa;
	CUDAKernel kernel_taa_finalize;

	CUDAKernel kernel_accumulate;

	TraceBuffer     ray_buffer_trace_0;
	TraceBuffer     ray_buffer_trace_1;
	ShadowRayBuffer ray_buffer_shadow;

	Array<MaterialBuffer>               material_ray_buffers;
	CUDAMemory::Ptr<MaterialBuffer> ptr_material_ray_buffers;

	CUDAModule::Global global_ray_buffer_shadow;

	struct LUTTexture {
		CUarray     array;
		CUtexObject texture;

		void init(CUarray data) {
			array   = data;
			texture = CUDAMemory::create_texture(data, CU_TR_FILTER_MODE_LINEAR, CU_TR_ADDRESS_MODE_CLAMP);
		}

		void free() {
			CUDACALL(cuTexObjectDestroy(texture));
			CUDAMemory::free_array(array);
		}
	};
	LUTTexture lut_dielectric_directional_albedo_enter;
	LUTTexture lut_dielectric_directional_albedo_leave;
	LUTTexture lut_dielectric_albedo_enter;
	LUTTexture lut_dielectric_albedo_leave;
	LUTTexture lut_conductor_directional_albedo;
	LUTTexture lut_conductor_albedo;

	BufferSizes * pinned_buffer_sizes = nullptr;
	CUDAMemory::Ptr<uint64_t> ptr_bounce_ray_counts;

	struct VertexCounterSeed {
		float3 position;
		float3 normal;
	};
	struct QuaternionCounterDirection {
		float3 direction;
	};
	CUDAMemory::Ptr<VertexCounterSeed> ptr_vertex_counter_seeds;
	size_t vertex_counter_seed_count = 0;
	CUDAMemory::Ptr<QuaternionCounterDirection> ptr_quaternion_counter_directions;
	size_t quaternion_counter_direction_count = 0;
	CUDAModule::Global global_counter_only_mode;
	CUDAModule::Global global_vertex_counter_shadow_nee;
	CUDAModule::Global global_quaternion_counter_batched_mode;

	CUDAModule::Global global_svgf_data;

	CUarray array_gbuffer_normal_and_depth;
	CUarray array_gbuffer_mesh_id_and_triangle_id;
	CUarray array_gbuffer_screen_position_prev;

	CUsurfObject surf_gbuffer_normal_and_depth;
	CUsurfObject surf_gbuffer_mesh_id_and_triangle_id;
	CUsurfObject surf_gbuffer_screen_position_prev;

	// SVGF
	CUDAMemory::Ptr<float4> ptr_frame_buffer_moment;
	CUDAMemory::Ptr<int>    ptr_history_length;
	CUDAMemory::Ptr<float4> ptr_history_direct;
	CUDAMemory::Ptr<float4> ptr_history_indirect;
	CUDAMemory::Ptr<float4> ptr_history_moment;
	CUDAMemory::Ptr<float4> ptr_history_normal_and_depth;

	// TAA
	CUDAMemory::Ptr<float4> ptr_taa_frame_prev;
	CUDAMemory::Ptr<float4> ptr_taa_frame_curr;

	// Light Sampling
	CUDAModule::Global global_lights_total_weight;
	CUDAModule::Global global_punctual_lights;
	CUDAModule::Global global_punctual_light_count;
	CUDAModule::Global global_directional_lights;
	CUDAModule::Global global_directional_light_count;

	CUDAMemory::Ptr<int>   ptr_light_triangle_indices;
	CUDAMemory::Ptr<float> ptr_light_triangle_cumulative_probability;
	CUDAMemory::Ptr<int>   ptr_light_triangle_mesh_indices;

	struct CUDAPunctualLight {
		Vector4 position_and_range;
		Vector4 color_and_intensity;
		Vector4 sg_pika_parameters; // x: compatibility attenuation enabled
	};
	CUDAMemory::Ptr<CUDAPunctualLight> ptr_punctual_lights;

	struct CUDADirectionalLight {
		Vector4 direction;
		Vector4 color_and_intensity;
	};
	CUDAMemory::Ptr<CUDADirectionalLight> ptr_directional_lights;

	struct LightTriangleData {
		int triangle_index;
		int scene_mesh_index;
		double weight;
	};
	std::vector<LightTriangleData> light_triangle_data;

	// Timing Events
	CUDAEvent::Desc event_desc_primary;
	CUDAEvent::Desc event_desc_trace[MAX_BOUNCES];
	CUDAEvent::Desc event_desc_sort [MAX_BOUNCES];
	CUDAEvent::Desc event_desc_material_diffuse   [MAX_BOUNCES];
	CUDAEvent::Desc event_desc_material_plastic   [MAX_BOUNCES];
	CUDAEvent::Desc event_desc_material_dielectric[MAX_BOUNCES];
	CUDAEvent::Desc event_desc_material_conductor [MAX_BOUNCES];
	CUDAEvent::Desc event_desc_shadow_trace[MAX_BOUNCES];
	CUDAEvent::Desc event_desc_svgf_reproject;
	CUDAEvent::Desc event_desc_svgf_variance;
	CUDAEvent::Desc event_desc_svgf_atrous[MAX_ATROUS_ITERATIONS];
	CUDAEvent::Desc event_desc_svgf_finalize;
	CUDAEvent::Desc event_desc_taa;
	CUDAEvent::Desc event_desc_reconstruct;
	CUDAEvent::Desc event_desc_accumulate;
	CUDAEvent::Desc event_desc_end;
	bool fps_cuda_profiler_active = false;
	std::vector<double> fps_rotation_times_ms;
	std::vector<float> fps_rotation_values;
	double gu_sparse_counter_time_ms = 0.0;
	double wide_bvh_contraction_time_ms = 0.0;
	uint64_t gu_sparse_primary_path_count = 0;
	double gu_runtime_current_sample_ms = 0.0;
	double gu_runtime_current_contraction_ms = 0.0;
	std::vector<double> gu_runtime_sample_times_ms;
	std::vector<double> gu_runtime_contraction_times_ms;
	std::vector<double> gu_runtime_render_times_ms;

	Pathtracer(unsigned frame_buffer_handle, int width, int height, Scene & scene) : Integrator(scene) {
		cuda_init(frame_buffer_handle, width, height);
	}

	void cuda_init(unsigned frame_buffer_handle, int screen_width, int screen_height) override;
	void cuda_free() override;

	void init_module();
	void init_events();

	void init_luts();
	void free_luts();
	void init_vertex_counter_seeds();
	void init_quaternion_counter_directions();
	void render_vertex_counter_paths(int sample_index, int batch_size);
	void render_quaternion_counter_paths(int position_index, int batch_size);
	void render_gu_sparse_counter_paths(int counter_frame_index, int batch_size);

	void resize_init(unsigned frame_buffer_handle, int width, int height) override; // Part of resize that initializes new size
	void resize_free()                                                    override; // Part of resize that cleans up old size

	void svgf_init();
	void svgf_free();

	void update(float delta, Allocator * frame_allocator) override;
	void render()                                         override;

	void render_gui() override;

	void calc_light_power(Allocator * frame_allocator);
	void calc_light_mesh_weights();
	void upload_punctual_lights();
	void upload_directional_lights();
	void begin_wide_bvh_measurement();
	void write_experiment_fps_csv() const;
	void write_experiment_fps_rotations_csv() const;
	void write_gu_pipeline_csv() const;
	void write_gu_per_frame_pipeline_csv() const;
	void write_bounce_ray_counts_csv() const;
};
