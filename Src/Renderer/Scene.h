#pragma once
#include "Core/Allocators/LinearAllocator.h"

#include "Config.h"

#include "Assets/AssetManager.h"

#include "Camera.h"
#include "Mesh.h"
#include "Sky.h"

// Analytic lights imported from KHR_lights_punctual. `range == 0` denotes the
// glTF default: no finite cutoff range.
struct PunctualLight {
	Vector3 position;
	Vector3 color;
	float   intensity = 1.0f;
	float   range = 0.0f;
	// `models_0930` originates from SG_PIKA and uses its own `extras.radius`
	// light-windowing/attenuation convention.  Keep this per-light so ordinary
	// KHR_lights_punctual assets retain the physically-based inverse-square path.
	bool    use_sg_pika_attenuation = false;
};

struct DirectionalLight {
	// Direction in which light travels (the glTF node's local -Z axis).
	Vector3 direction;
	Vector3 color;
	float   intensity = 1.0f;
};

// Scene-manifest camera data. Static presets use the renderer's native
// quaternion representation; animated keys are evaluated from position and
// look-at vectors, avoiding Euler-angle interpolation.
struct CameraPreset {
	Vector3    position;
	Quaternion rotation;
};

struct CameraKeyframe {
	float   time = 0.0f;
	Vector3 position;
	Vector3 lookat;
	bool    phantom = false;
};

struct Scene {
	Allocator * allocator = nullptr;

	AssetManager asset_manager;

	Camera      camera;
	Array<Mesh> meshes;
	Array<PunctualLight> punctual_lights;
	Array<DirectionalLight> directional_lights;
	Array<CameraPreset> camera_presets;
	Array<CameraPreset> counter_camera_views;
	Array<CameraPreset> enclosed_camera_views;
	Array<Quaternion>   uniform_counter_quaternions;
	Array<Quaternion>   uniform_fps_quaternions;
	CounterQuaternionDistribution cached_counter_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
	float               cached_counter_quaternion_horizon_power = -1.0f;
	float               cached_counter_quaternion_horizon_mix = -1.0f;
	CounterQuaternionRollMode cached_counter_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
	uint64_t            cached_counter_quaternion_position_count = 0;
	bool                cached_counter_quaternion_enclosed_views = false;
	int                 cached_counter_quaternion_enclosed_station = -2;
	float               cached_counter_quaternion_yaw_degrees = -1.0f;
	float               cached_counter_quaternion_pitch_degrees = -1.0f;
	CounterQuaternionDistribution cached_fps_quaternion_distribution = CounterQuaternionDistribution::UNIFORM;
	CounterQuaternionRollMode cached_fps_quaternion_roll_mode = CounterQuaternionRollMode::UNIFORM;
	uint64_t            cached_fps_quaternion_position_count = 0;
	bool                cached_fps_quaternion_enclosed_views = false;
	bool                cached_fps_quaternion_dedicated_views = false;
	float               cached_fps_quaternion_yaw_degrees = -1.0f;
	float               cached_fps_quaternion_pitch_degrees = -1.0f;
	Vector3             counter_camera_target;
	bool                has_counter_camera_target = false;
	Array<CameraKeyframe> camera_keyframes;
	Sky         sky;

	bool has_diffuse    = false;
	bool has_plastic    = false;
	bool has_pbr_metallic_roughness = false;
	bool has_dielectric = false;
	bool has_conductor  = false;
	bool has_lights     = false;

	Scene(Allocator * allocator);

	Mesh & add_mesh(String name, Handle<MeshData> mesh_data_handle, Handle<Material> material_handle = Handle<Material>::get_default());

	bool set_camera_preset(size_t preset_index);
	bool set_counter_camera_sample(uint64_t sample_index, uint64_t sample_count);
	bool set_enclosed_camera_sample(uint64_t sample_index);
	bool set_enclosed_counter_camera_sample(uint64_t sample_index, int station_index);
	bool set_uniform_quaternion_counter_sample(
		uint64_t render_index, uint64_t position_count, uint64_t quaternion_count,
		CounterQuaternionDistribution distribution, float horizon_power, float horizon_mix,
		CounterQuaternionRollMode roll_mode, float path_yaw_degrees, float path_pitch_degrees,
		bool use_enclosed_views = false, int enclosed_station_index = -1);
	bool set_uniform_quaternion_fps_sample(
		uint64_t quaternion_index, uint64_t position_index, uint64_t position_count,
		uint64_t quaternion_count, CounterQuaternionDistribution distribution,
		CounterQuaternionRollMode roll_mode, float path_yaw_degrees, float path_pitch_degrees,
		bool use_enclosed_views = false, bool use_dedicated_views = false);
	bool set_camera_keyframe_time(float time);
	bool set_camera_keyframe_sample(uint64_t sample_index, uint64_t sample_count);

	void check_materials();

	void update(float delta);
};
