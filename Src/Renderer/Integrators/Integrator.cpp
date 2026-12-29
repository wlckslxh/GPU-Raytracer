#include "Integrator.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include <GL/glew.h>

#include <Imgui/imgui.h>

#include "BVH/Converters/BVH4Converter.h"
#include "BVH/Converters/BVH8Converter.h"

#include "Core/Allocators/PinnedAllocator.h"

#include "Util/BlueNoise.h"

namespace {

constexpr uint32_t COUNTER_CACHE_VERSION = 1;
constexpr uint32_t COUNTER_CACHE_FLAG_SEPARATE_SHADOW = 1u << 0;

#pragma pack(push, 1)
struct CounterCacheHeader {
	char magic[8];
	uint32_t version;
	uint32_t flags;
	uint64_t topology_hash;
	uint64_t counter_hash;
	uint64_t node_count;
	uint64_t mesh_offset_count;
	uint64_t counter_frames;
	int32_t counter_bounces;
	int32_t quaternions_per_position;
	uint32_t quaternion_distribution;
	uint32_t quaternion_roll_mode;
	float camera_yaw_degrees;
	float camera_pitch_degrees;
	float single_ray_yaw_degrees;
	float single_ray_pitch_degrees;
	uint32_t single_ray;
	uint32_t vertex_rays;
	int32_t rays_per_vertex;
	uint32_t closest_hit;
	uint32_t russian_roulette_disabled;
	int32_t framebuffer_width;
	int32_t framebuffer_height;
	int32_t rays_per_pixel;
	uint32_t russian_roulette_enabled;
	uint32_t next_event_estimation_enabled;
};
#pragma pack(pop)

uint64_t hash_bytes(uint64_t hash, const void * data, size_t size) {
	const uint8_t * bytes = static_cast<const uint8_t *>(data);
	for (size_t i = 0; i < size; ++i) {
		hash ^= uint64_t(bytes[i]);
		hash *= 1099511628211ull;
	}
	return hash;
}

template<typename T>
uint64_t hash_value(uint64_t hash, const T & value) {
	return hash_bytes(hash, &value, sizeof(value));
}

uint64_t hash_bvh2(uint64_t hash, const BVH2 & bvh, size_t node_count) {
	hash = hash_value(hash, node_count);
	for (size_t i = 0; i < node_count; ++i) {
		const BVHNode2 & node = bvh.nodes[i];
		hash = hash_value(hash, node.aabb.min.x);
		hash = hash_value(hash, node.aabb.min.y);
		hash = hash_value(hash, node.aabb.min.z);
		hash = hash_value(hash, node.aabb.max.x);
		hash = hash_value(hash, node.aabb.max.y);
		hash = hash_value(hash, node.aabb.max.z);
		hash = hash_value(hash, node.left);
		const uint32_t count = node.count;
		const uint32_t axis = node.axis;
		hash = hash_value(hash, count);
		hash = hash_value(hash, axis);
	}
	hash = hash_value(hash, bvh.indices.size());
	if (bvh.indices.size() > 0) {
		hash = hash_bytes(hash, bvh.indices.data(), sizeof(int) * bvh.indices.size());
	}
	return hash;
}

}

#if 0 // Replaced by scene-manifest camera presets and keyframes in Scene.
namespace {

constexpr uint32_t CAMERA_VIEWS_PER_SET = 200;
constexpr uint32_t CAMERA_PATH_SET_CAPACITY = 5;

struct CameraKeyframe {
	Vector3 position;
	Vector3 rotation_deg; // Vulkan에서 기록한 Euler 순서: (x, y, z)
};

struct CameraPath {
	const CameraKeyframe * keys = nullptr;
	uint32_t key_count = 0;
};

// 새 경로는 아래 set_1 ~ set_4 함수에 키를 추가하면 된다.
// 각 세트는 독립적인 경로이며, 한 세트의 마지막 프레임 다음에는
// 다음 세트의 첫 키에서 즉시 측정을 시작한다.

//works on suntemple
//CameraPath camera_path_set_0() {
//	static const CameraKeyframe keys[] = {
//		{ Vector3( 1.509223f, 9.325905f,  8.422721f), Vector3(-12.999950f,   15.799769f, 2.337500f) },
//		{ Vector3(-5.370959f, 8.144957f,  4.906831f), Vector3( -5.899952f,  -33.925194f, 2.337500f) },
//		{ Vector3(-4.820619f, 9.953234f, -0.164853f), Vector3(-15.124947f,  -85.800217f, 2.337500f) },
//		{ Vector3( 0.131678f, 9.030156f, -5.118729f), Vector3( -8.549964f, -172.324646f, 2.337500f) },
//		{ Vector3( 6.261304f, 9.030156f, -4.171083f), Vector3(-10.524961f, -230.424255f, 2.337500f) },
//		{ Vector3( 1.509223f, 9.325905f,  8.422721f), Vector3(-12.999950f,   15.799769f, 2.337500f) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
//}
//
//CameraPath camera_path_set_1() { 
//	static const CameraKeyframe keys[] = {
//		{ Vector3(2.650054, 7.276057, 17.824575), Vector3(-15.299947, 152.299515, 2.337500) },
//		{ Vector3(7.978261, 5.688210, 30.791241), Vector3(-13.124947, 72.599487, 2.337500) },
//		{ Vector3(-5.946168, 3.147491, 36.286228), Vector3(1.800034, -391.873962, 2.337500) },
//		{ Vector3(-6.655435, 6.790444, 18.770409), Vector3(-10.724976, -486.823975, 2.337500) },
//		{ Vector3(2.650054, 7.276057, 17.824575), Vector3(-15.299947, 152.299515, 2.337500) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) }; }
//
//CameraPath camera_path_set_2() {
//	static const CameraKeyframe keys[] = {
//		{ Vector3(0.566773, 4.625849, 39.849316), Vector3(-3.574955, -184.574585, 2.337500) },
//		{ Vector3(0.312627, 5.891113, 70.639893), Vector3(-4.549967, -357.524628, 2.337500) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
//}
//works on sponza
CameraPath camera_path_set_0() {
	static const CameraKeyframe keys[] = {
	{ Vector3(1.146842, 2.282518, 1.067378), Vector3(-22.524939, 58.374725, 0.000000) },
	{ Vector3(-6.497121, 1.637290, -1.421643), Vector3(10.925017, -102.249245, 0.000000) },
	{ Vector3(-0.917174, 2.109086, -1.786313), Vector3(1.799964, -176.325180, 0.000000)},
	{ Vector3(4.291043, 4.683933, -1.352913), Vector3(-20.874960, 106.026215, 0.000000) },
	};
	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
}
CameraPath camera_path_set_1() { return {}; }
CameraPath camera_path_set_2() { return {}; }
//works on Bistro
//CameraPath camera_path_set_0() {
//	static const CameraKeyframe keys[] = {
//	{ Vector3(-21.893288, 6.842527, -2.459376), Vector3(-4.600013, -98.299873, 0.000000) },
//	{ Vector3(8.839227, 6.072428, -37.519112), Vector3(0.449993, -38.674301, 0.000000) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
//}
//CameraPath camera_path_set_1() {
//	static const CameraKeyframe keys[] = {
//	{ Vector3(-18.383568, 5.615447, 2.809033), Vector3(0.799987, -12.249468, 0.000000) },
//	{ Vector3(-35.837536, 6.236717, -21.725618), Vector3(1.274987, 31.375515, 0.000000) },
//	{ Vector3(-34.883411, 6.171125, -20.961159), Vector3(-4.575020, -189.474716, 0.000000)},
//	{ Vector3(-19.832129, 5.600855, -4.562343), Vector3(-0.625018, -137.775665, 0.000000) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
//}
//CameraPath camera_path_set_2() {
//	static const CameraKeyframe keys[] = {
//	{ Vector3(-5.386296, 5.540370, 10.017820), Vector3(0.424982, -115.525543, 0.000000) },
//	{ Vector3(47.297512, 9.931281, 23.472252), Vector3(-6.725034, -133.800293, 0.000000) },
//	{ Vector3(51.998558, 9.831911, 51.906136), Vector3(-2.850019, -60.673332, 0.000000)},
//	{ Vector3(78.159660, 13.776148, 63.380791), Vector3(-10.750002, 13.327049, 0.000000) },
//	};
//	return { keys, uint32_t(sizeof(keys) / sizeof(keys[0])) };
//}
CameraPath camera_path_set_3() { return {}; }
CameraPath camera_path_set_4() { return {}; }

CameraPath get_camera_path_set(uint64_t set_index) {
	switch (set_index) {
		case 0: return camera_path_set_0();
		case 1: return camera_path_set_1();
		case 2: return camera_path_set_2();
		case 3: return camera_path_set_3();
		case 4: return camera_path_set_4();
		default: return {};
	}
}

uint32_t active_camera_path_set_count() {
	uint32_t count = 0;
	while (count < CAMERA_PATH_SET_CAPACITY) {
		const CameraPath path = get_camera_path_set(count);
		if (path.keys == nullptr || path.key_count < 2) break;
		count++;
	}
	return count;
}

void apply_camera_path_lerp(Camera & camera, const CameraPath & path, uint32_t view_in_set) {
	const uint32_t clamped_view = Math::min(view_in_set, CAMERA_VIEWS_PER_SET - 1);
	const float path_t = float(clamped_view) / float(CAMERA_VIEWS_PER_SET - 1);
	const float segment_f = path_t * float(path.key_count - 1);
	const uint32_t segment = Math::min(uint32_t(segment_f), path.key_count - 2);
	const float local_t = segment_f - float(segment);

	const CameraKeyframe & a = path.keys[segment];
	const CameraKeyframe & b = path.keys[segment + 1];
	camera.position = a.position * (1.0f - local_t) + b.position * local_t;

	// Vulkan Euler (x, y, z) -> from_euler(yaw=z, pitch=y, roll=x).
	const Quaternion rotation_a = Quaternion::from_euler(
		Math::deg_to_rad(a.rotation_deg.z), Math::deg_to_rad(a.rotation_deg.y), Math::deg_to_rad(a.rotation_deg.x));
	const Quaternion rotation_b = Quaternion::from_euler(
		Math::deg_to_rad(b.rotation_deg.z), Math::deg_to_rad(b.rotation_deg.y), Math::deg_to_rad(b.rotation_deg.x));
	camera.rotation = Quaternion::nlerp(rotation_a, rotation_b, local_t);
}

void apply_camera_path_set(Camera & camera, uint64_t global_view_index) {
	const uint64_t set_index = global_view_index / CAMERA_VIEWS_PER_SET;
	const CameraPath path = get_camera_path_set(set_index);
	if (path.keys != nullptr && path.key_count >= 2) {
		apply_camera_path_lerp(camera, path, uint32_t(global_view_index % CAMERA_VIEWS_PER_SET));
	}
}

} // namespace
#endif

void Integrator::init_globals() {
	global_camera      = cuda_module.get_global("camera");
	global_config      = cuda_module.get_global("config");
	global_pixel_query = cuda_module.get_global("pixel_query");
	global_aovs        = cuda_module.get_global("aovs");
}

void Integrator::init_materials() {
	ptr_material_types = CUDAMemory::malloc<Material::Type>(scene.asset_manager.materials.size());
	ptr_materials      = CUDAMemory::malloc<CUDAMaterial>  (scene.asset_manager.materials.size());
	ptr_material_emissive_texture_ids = CUDAMemory::malloc<int>(scene.asset_manager.materials.size());
	ptr_material_emissive_texture_is_srgb = CUDAMemory::malloc<int>(scene.asset_manager.materials.size());
	ptr_material_normal_texture_ids = CUDAMemory::malloc<int>(scene.asset_manager.materials.size());
	ptr_material_occlusion_texture_ids = CUDAMemory::malloc<int>(scene.asset_manager.materials.size());
	ptr_material_emissions = CUDAMemory::malloc<Vector4>(scene.asset_manager.materials.size());
	cuda_module.get_global("material_types").set_value(ptr_material_types);
	cuda_module.get_global("materials")     .set_value(ptr_materials);
	cuda_module.get_global("material_emissive_texture_ids").set_value(ptr_material_emissive_texture_ids);
	cuda_module.get_global("material_emissive_texture_is_srgb").set_value(ptr_material_emissive_texture_is_srgb);
	cuda_module.get_global("material_normal_texture_ids").set_value(ptr_material_normal_texture_ids);
	cuda_module.get_global("material_occlusion_texture_ids").set_value(ptr_material_occlusion_texture_ids);
	cuda_module.get_global("material_emissions").set_value(ptr_material_emissions);

	scene.asset_manager.wait_until_loaded();

	ptr_media = CUDAMemory::malloc<CUDAMedium>(scene.asset_manager.media.size());
	cuda_module.get_global("media").set_value(ptr_media);

	// Set global Texture table
	size_t texture_count = scene.asset_manager.textures.size();
	if (texture_count > 0) {
		textures      .resize(texture_count);
		texture_arrays.resize(texture_count);

		// Get maximum anisotropy from OpenGL
		int max_aniso;
		glGetIntegerv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &max_aniso);

		for (int i = 0; i < texture_count; i++) {
			const Texture & texture = scene.asset_manager.textures[i];

			// Create mipmapped CUDA array
			texture_arrays[i] = CUDAMemory::create_array_mipmap(
				texture.width,
				texture.height,
				texture.channels,
				texture.get_cuda_array_format(),
				texture.mip_levels()
			);

			// Upload each level of the mipmap
			for (int level = 0; level < texture.mip_levels(); level++) {
				CUarray level_array;
				CUDACALL(cuMipmappedArrayGetLevel(&level_array, texture_arrays[i], level));

				int level_width_in_bytes = texture.get_width_in_bytes(level);
				int level_height         = Math::max(texture.height >> level, 1);

				CUDAMemory::copy_array(level_array, level_width_in_bytes, level_height, texture.data.data() + texture.mip_offsets[level]);
			}

			// Describe the Array to read from
			CUDA_RESOURCE_DESC res_desc = { };
			res_desc.resType = CUresourcetype::CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
			res_desc.res.mipmap.hMipmappedArray = texture_arrays[i];

			// Describe how to sample the Texture
			CUDA_TEXTURE_DESC tex_desc = { };
			tex_desc.addressMode[0] = CUaddress_mode::CU_TR_ADDRESS_MODE_WRAP;
			tex_desc.addressMode[1] = CUaddress_mode::CU_TR_ADDRESS_MODE_WRAP;
			tex_desc.addressMode[2] = CUaddress_mode::CU_TR_ADDRESS_MODE_CLAMP;
			tex_desc.filterMode       = CUfilter_mode::CU_TR_FILTER_MODE_LINEAR;
			tex_desc.mipmapFilterMode = CUfilter_mode::CU_TR_FILTER_MODE_LINEAR;
			tex_desc.mipmapLevelBias = 0.0f;
			tex_desc.maxAnisotropy = max_aniso;
			tex_desc.minMipmapLevelClamp = 0.0f;
			tex_desc.maxMipmapLevelClamp = float(texture.mip_levels() - 1);
			tex_desc.flags = CU_TRSF_NORMALIZED_COORDINATES;

			// Describe the Texture View
			CUDA_RESOURCE_VIEW_DESC view_desc = { };
			view_desc.format = texture.get_cuda_resource_view_format();
			view_desc.width  = texture.get_cuda_resource_view_width();
			view_desc.height = texture.get_cuda_resource_view_height();
			view_desc.firstMipmapLevel = 0;
			view_desc.lastMipmapLevel  = texture.mip_levels() - 1;

			CUDACALL(cuTexObjectCreate(&textures[i].texture, &res_desc, &tex_desc, &view_desc));

			textures[i].lod_bias = 0.5f * log2f(float(texture.width * texture.height));
		}

		ptr_textures = CUDAMemory::malloc(textures);
		cuda_module.get_global("textures").set_value(ptr_textures);
	}
}

void Integrator::init_geometry() {
	for (size_t i = 0; i < scene.meshes.size(); i++) {
		scene.meshes[i].calc_aabb(scene);
	}

	size_t mesh_data_count = scene.asset_manager.mesh_datas.size();

	mesh_data_bvh_offsets     .resize(mesh_data_count);
	mesh_data_triangle_offsets.resize(mesh_data_count);

	Array<int> mesh_data_index_offsets(mesh_data_count);

	size_t aggregated_bvh_node_count = 2 * scene.meshes.size(); // Reserve 2 times Mesh count for TLAS
	size_t aggregated_triangle_count = 0;
	size_t aggregated_index_count    = 0;

	for (size_t i = 0; i < mesh_data_count; i++) {
		mesh_data_bvh_offsets     [i] = aggregated_bvh_node_count;
		mesh_data_triangle_offsets[i] = aggregated_triangle_count;
		mesh_data_index_offsets   [i] = aggregated_index_count; //bvh starting positions

		aggregated_bvh_node_count += scene.asset_manager.mesh_datas[i].bvh->node_count();
		aggregated_triangle_count += scene.asset_manager.mesh_datas[i].triangles.size();
		aggregated_index_count    += scene.asset_manager.mesh_datas[i].bvh->indices.size();;
	}

	Array<CUDATriangle> aggregated_triangles(aggregated_index_count);
	Array<int> aggregated_triangle_material_ids(aggregated_index_count);
	reverse_indices.resize(aggregated_triangle_count);

	for (int m = 0; m < mesh_data_count; m++) {
		const MeshData & mesh_data = scene.asset_manager.mesh_datas[m];

		for (size_t i = 0; i < mesh_data.bvh->indices.size(); i++) {
			int index = mesh_data.bvh->indices[i];
			const Triangle & triangle = mesh_data.triangles[index];
			aggregated_triangle_material_ids[mesh_data_index_offsets[m] + i] =
				mesh_data.material_ids.size() == mesh_data.triangles.size()
					? mesh_data.material_ids[index]
					: INVALID;

			aggregated_triangles[mesh_data_index_offsets[m] + i].position_0      = triangle.position_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].position_edge_1 = triangle.position_1 - triangle.position_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].position_edge_2 = triangle.position_2 - triangle.position_0;

			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_0      = triangle.normal_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_edge_1 = triangle.normal_1 - triangle.normal_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_edge_2 = triangle.normal_2 - triangle.normal_0;

			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_0      = triangle.tex_coord_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_edge_1 = triangle.tex_coord_1 - triangle.tex_coord_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_edge_2 = triangle.tex_coord_2 - triangle.tex_coord_0;

			reverse_indices[mesh_data_triangle_offsets[m] + index] = mesh_data_index_offsets[m] + i;
		}
	}

	ptr_triangles = CUDAMemory::malloc(aggregated_triangles);
	cuda_module.get_global("triangles").set_value(ptr_triangles);
	ptr_triangle_material_ids = CUDAMemory::malloc(aggregated_triangle_material_ids);
	cuda_module.get_global("triangle_material_ids").set_value(ptr_triangle_material_ids);

	pinned_mesh_bvh_root_indices             = CUDAMemory::malloc_pinned<int>      (scene.meshes.size());
	pinned_mesh_material_ids                 = CUDAMemory::malloc_pinned<int>      (scene.meshes.size());
	pinned_mesh_transforms                   = CUDAMemory::malloc_pinned<Matrix3x4>(scene.meshes.size());
	pinned_mesh_transforms_inv               = CUDAMemory::malloc_pinned<Matrix3x4>(scene.meshes.size());
	pinned_mesh_transforms_prev              = CUDAMemory::malloc_pinned<Matrix3x4>(scene.meshes.size());
	pinned_light_mesh_cumulative_probability = CUDAMemory::malloc_pinned<float>    (scene.meshes.size());
	pinned_light_mesh_triangle_span          = CUDAMemory::malloc_pinned<int2>     (scene.meshes.size());
	pinned_light_mesh_transform_indices      = CUDAMemory::malloc_pinned<int>      (scene.meshes.size());

	ptr_mesh_bvh_root_indices = CUDAMemory::malloc<int>      (scene.meshes.size());
	ptr_mesh_material_ids     = CUDAMemory::malloc<int>      (scene.meshes.size());
	ptr_mesh_transforms       = CUDAMemory::malloc<Matrix3x4>(scene.meshes.size());
	ptr_mesh_transforms_inv   = CUDAMemory::malloc<Matrix3x4>(scene.meshes.size());
	ptr_mesh_transforms_prev  = CUDAMemory::malloc<Matrix3x4>(scene.meshes.size());

	cuda_module.get_global("mesh_bvh_root_indices").set_value(ptr_mesh_bvh_root_indices);
	cuda_module.get_global("mesh_material_ids")    .set_value(ptr_mesh_material_ids);
	cuda_module.get_global("mesh_transforms")      .set_value(ptr_mesh_transforms);
	cuda_module.get_global("mesh_transforms_inv")  .set_value(ptr_mesh_transforms_inv);
	cuda_module.get_global("mesh_transforms_prev") .set_value(ptr_mesh_transforms_prev);

	tlas_raw.indices.resize(scene.meshes.size());
	tlas_raw.nodes  .resize(scene.meshes.size() * 2);
	tlas_builder = make_owned<SAHBuilder>(tlas_raw, scene.meshes.size());

	switch (cpu_config.bvh_type) {
		case BVHType::BVH:
		case BVHType::SBVH: {
			Array<BVHNode2> aggregated_bvh_nodes(aggregated_bvh_node_count);

			// Each individual BVH needs to put its Nodes in a shared aggregated array of BVH Nodes before being upload to the GPU
			// The procedure to do this is different for each BVH type
			for (int m = 0; m < mesh_data_count; m++) {
				const MeshData & mesh_data = scene.asset_manager.mesh_datas[m];
				const BVH2 * bvh = static_cast<const BVH2 *>(mesh_data.bvh.get());

				int index_offset = mesh_data_index_offsets[m];
				int bvh_offset   = mesh_data_bvh_offsets[m];

				BVHNode2 * dst = aggregated_bvh_nodes.data() + bvh_offset;

				for (size_t n = 0; n < bvh->nodes.size(); n++) {
					BVHNode2 & node = dst[n];
					node = bvh->nodes[n];

					if (node.is_leaf()) {
						node.first += index_offset;
					} else {
						node.left += bvh_offset;
					}
				}
			}

			ptr_bvh_nodes_2 = CUDAMemory::malloc<BVHNode2>(aggregated_bvh_nodes);
			cuda_module.get_global("bvh2_nodes").set_value(ptr_bvh_nodes_2);

			// This is only needed by the optional closest-hit counter.  The map
			// remains in aggregated-node coordinates, while each BVH itself keeps
			// its normal local child indices on the CPU.
			if (counter_mode && cpu_config.enable_closest_hit_path_counter) {
				ptr_bvh2_parent_indices = CUDAMemory::malloc<int>(aggregated_bvh_node_count);
				cuda_module.get_global("bvh2_parent_indices").set_value(ptr_bvh2_parent_indices);
			}

			tlas           = make_owned<BVH2>(PinnedAllocator::instance());
			tlas_converter = make_owned<BVH2Converter>(static_cast<BVH2 &>(*tlas.get()), tlas_raw);
			break;
		}
		case BVHType::BVH4: {
			Array<BVHNode4> aggregated_bvh_nodes(aggregated_bvh_node_count);

			// Each individual BVH needs to put its Nodes in a shared aggregated array of BVH Nodes before being upload to the GPU
			// The procedure to do this is different for each BVH type
			for (int m = 0; m < mesh_data_count; m++) {
				const MeshData & mesh_data = scene.asset_manager.mesh_datas[m];
				const BVH4 * bvh = static_cast<const BVH4 *>(mesh_data.bvh.get());

				int index_offset = mesh_data_index_offsets[m];
				int bvh_offset   = mesh_data_bvh_offsets[m];

				BVHNode4 * dst = aggregated_bvh_nodes.data() + bvh_offset;

				for (size_t n = 0; n < bvh->nodes.size(); n++) {
					BVHNode4 & node = dst[n];
					node = bvh->nodes[n];

					int child_count = node.get_child_count();
					for (int c = 0; c < child_count; c++) {
						if (node.is_leaf(c)) {
							node.get_index(c) += index_offset;
						} else {
							node.get_index(c) += bvh_offset;
						}
					}
				}
			}

			ptr_bvh_nodes_4 = CUDAMemory::malloc<BVHNode4>(aggregated_bvh_nodes);
			cuda_module.get_global("bvh4_nodes").set_value(ptr_bvh_nodes_4);

			tlas           = make_owned<BVH4>(PinnedAllocator::instance());
			tlas_converter = make_owned<BVH4Converter>(static_cast<BVH4 &>(*tlas.get()), tlas_raw);
			break;
		}
		case BVHType::BVH8: {
			Array<BVHNode8> aggregated_bvh_nodes(aggregated_bvh_node_count);

			// Each individual BVH needs to put its Nodes in a shared aggregated array of BVH Nodes before being upload to the GPU
			// The procedure to do this is different for each BVH type
			for (int m = 0; m < mesh_data_count; m++) {
				const MeshData & mesh_data = scene.asset_manager.mesh_datas[m];
				const BVH8 * bvh = static_cast<const BVH8 *>(mesh_data.bvh.get());

				int index_offset = mesh_data_index_offsets[m];
				int bvh_offset   = mesh_data_bvh_offsets[m];

				BVHNode8 * dst = aggregated_bvh_nodes.data() + bvh_offset;

				for (size_t n = 0; n < bvh->nodes.size(); n++) {
					BVHNode8 & node = dst[n];
					node = bvh->nodes[n];

					node.base_index_triangle += index_offset;
					node.base_index_child    += bvh_offset;
				}
			}

			ptr_bvh_nodes_8 = CUDAMemory::malloc<BVHNode8>(aggregated_bvh_nodes);
			cuda_module.get_global("bvh8_nodes").set_value(ptr_bvh_nodes_8);

			tlas           = make_owned<BVH8>(PinnedAllocator::instance());
			tlas_converter = make_owned<BVH8Converter>(static_cast<BVH8 &>(*tlas.get()), tlas_raw);
			break;
		}
	}

	bvh_counter_count = aggregated_bvh_node_count;
	triangle_counter_count = aggregated_index_count;
	mesh_counter_count = scene.meshes.size();

	//jichan add
	//set bvh node counters
	if (counter_mode) {
		ptr_bvh_counter = CUDAMemory::malloc<uint64_t>(aggregated_bvh_node_count);
		if (cpu_config.separate_primary_shadow_counters) {
			ptr_bvh_counter_shadow = CUDAMemory::malloc<uint64_t>(aggregated_bvh_node_count);
		}
		ptr_triangle_counter = CUDAMemory::malloc<uint64_t>(aggregated_index_count);
		ptr_mesh_counter = CUDAMemory::malloc<uint64_t>(scene.meshes.size());

		cuda_module.get_global("bvh_counter").set_value(ptr_bvh_counter);
		cuda_module.get_global("bvh_counter_shadow").set_value(
			cpu_config.separate_primary_shadow_counters ? ptr_bvh_counter_shadow : ptr_bvh_counter);
		cuda_module.get_global("triangle_counter").set_value(ptr_triangle_counter);
		cuda_module.get_global("mesh_counter").set_value(ptr_mesh_counter);

		CUDAMemory::memset_async(ptr_bvh_counter, 0, aggregated_bvh_node_count, memory_stream);
		if (cpu_config.separate_primary_shadow_counters) {
			CUDAMemory::memset_async(ptr_bvh_counter_shadow, 0, aggregated_bvh_node_count, memory_stream);
		}
		CUDAMemory::memset_async(ptr_triangle_counter, 0, aggregated_index_count, memory_stream);
		CUDAMemory::memset_async(ptr_mesh_counter, 0, scene.meshes.size(), memory_stream);
	}

	ptr_counter_mode = CUDAMemory::malloc<bool>(1);
	cuda_module.get_global("counter_mode").set_value(ptr_counter_mode);
	CUDAMemory::memset_async(ptr_counter_mode, counter_mode, 1, memory_stream);
	ptr_closest_hit_path_counter_mode = CUDAMemory::malloc<bool>(1);
	cuda_module.get_global("closest_hit_path_counter_mode").set_value(ptr_closest_hit_path_counter_mode);
	CUDAMemory::memset_async(ptr_closest_hit_path_counter_mode,
		counter_mode && cpu_config.enable_closest_hit_path_counter, 1, memory_stream);
}

void Integrator::init_sky() {
	sky_array = CUDAMemory::create_array(scene.sky.width, scene.sky.height, 4, CU_AD_FORMAT_FLOAT);
	CUDAMemory::Ptr<Vector4> ptr_sky_data = CUDAMemory::malloc(scene.sky.data);
	CUDAMemory::copy_array(sky_array, scene.sky.width * sizeof(float4), scene.sky.height, ptr_sky_data.ptr);
	CUDAMemory::free(ptr_sky_data);

	sky_texture = CUDAMemory::create_texture(sky_array, CU_TR_FILTER_MODE_LINEAR, CU_TR_ADDRESS_MODE_CLAMP);
	cuda_module.get_global("sky_texture").set_value(sky_texture);

	global_sky_scale = cuda_module.get_global("sky_scale");
	global_sky_scale.set_value(scene.sky.scale);
}

void Integrator::init_rng() {
	ptr_pmj_samples = CUDAMemory::malloc<PMJ::Point>(PMJ::samples, PMJ_NUM_SEQUENCES * PMJ_NUM_SAMPLES_PER_SEQUENCE);
	cuda_module.get_global("pmj_samples").set_value(ptr_pmj_samples);

	ptr_blue_noise_textures = CUDAMemory::malloc<unsigned short>(&BlueNoise::textures[0][0][0], BLUE_NOISE_NUM_TEXTURES * BLUE_NOISE_TEXTURE_DIM * BLUE_NOISE_TEXTURE_DIM);
	cuda_module.get_global("blue_noise_textures").set_value(ptr_blue_noise_textures);
}

void Integrator::init_aovs() {
	for (size_t i = 0; i < size_t(AOVType::COUNT); i++) {
		aovs[i].framebuffer = CUDAMemory::Ptr<float4>(NULL);
		aovs[i].accumulator = CUDAMemory::Ptr<float4>(NULL);
	}
}

void Integrator::free_materials() {
	CUDAMemory::free(ptr_material_types);
	CUDAMemory::free(ptr_materials);
	CUDAMemory::free(ptr_material_emissive_texture_ids);
	CUDAMemory::free(ptr_material_emissive_texture_is_srgb);
	CUDAMemory::free(ptr_material_normal_texture_ids);
	CUDAMemory::free(ptr_material_occlusion_texture_ids);
	CUDAMemory::free(ptr_material_emissions);

	CUDAMemory::free(ptr_media);

	if (scene.asset_manager.textures.size() > 0) {
		CUDAMemory::free(ptr_textures);

		for (int i = 0; i < scene.asset_manager.textures.size(); i++) {
			CUDAMemory::free_array(texture_arrays[i]);
			CUDAMemory::free_texture(textures[i].texture);
		}

		textures      .clear();
		texture_arrays.clear();
	}
}

void Integrator::free_geometry() {
	CUDAMemory::free_pinned(pinned_mesh_bvh_root_indices);
	CUDAMemory::free_pinned(pinned_mesh_material_ids);
	CUDAMemory::free_pinned(pinned_mesh_transforms);
	CUDAMemory::free_pinned(pinned_mesh_transforms_inv);
	CUDAMemory::free_pinned(pinned_mesh_transforms_prev);
	CUDAMemory::free_pinned(pinned_light_mesh_cumulative_probability);
	CUDAMemory::free_pinned(pinned_light_mesh_triangle_span);
	CUDAMemory::free_pinned(pinned_light_mesh_transform_indices);

	CUDAMemory::free(ptr_mesh_bvh_root_indices);
	CUDAMemory::free(ptr_mesh_material_ids);
	CUDAMemory::free(ptr_mesh_transforms);
	CUDAMemory::free(ptr_mesh_transforms_inv);
	CUDAMemory::free(ptr_mesh_transforms_prev);

	switch (cpu_config.bvh_type) {
		case BVHType::BVH:
		case BVHType::SBVH: CUDAMemory::free(ptr_bvh_nodes_2); break;
		case BVHType::BVH4: CUDAMemory::free(ptr_bvh_nodes_4); break;
		case BVHType::BVH8: CUDAMemory::free(ptr_bvh_nodes_8); break;
	}
	CUDAMemory::free(ptr_bvh_counter); //jichan add
	if (ptr_bvh_counter_shadow.ptr) CUDAMemory::free(ptr_bvh_counter_shadow);
	CUDAMemory::free(ptr_triangle_counter);
	CUDAMemory::free(ptr_mesh_counter);
	if (ptr_bvh2_parent_indices.ptr) CUDAMemory::free(ptr_bvh2_parent_indices);
	CUDAMemory::free(ptr_closest_hit_path_counter_mode);
	CUDAMemory::free(ptr_triangles);
	CUDAMemory::free(ptr_triangle_material_ids);
}

void Integrator::free_sky() {
	CUDAMemory::free_array(sky_array);
	CUDAMemory::free_texture(sky_texture);
}

void Integrator::free_rng() {
	CUDAMemory::free(ptr_pmj_samples);
	CUDAMemory::free(ptr_blue_noise_textures);
}

void Integrator::free_aovs() {
	for (size_t i = 0; i < size_t(AOVType::COUNT); i++) {
		if (aov_is_enabled(AOVType(i))) {
			CUDAMemory::free(aovs[i].framebuffer);
			CUDAMemory::free(aovs[i].accumulator);
		}
	}
}

void Integrator::aovs_clear_to_zero(CUstream stream) {
	for (size_t i = 0; i < size_t(AOVType::COUNT); i++) {
		if (aov_is_enabled(AOVType(i))) {
			CUDAMemory::memset_async(aovs[i].framebuffer, 0, screen_pitch * screen_height, stream);
		}
	}
}

bool Integrator::aov_render_gui_checkbox(AOVType aov_type, const char * aov_name) {
	bool enabled = aov_is_enabled(aov_type);
	if (ImGui::Checkbox(aov_name, &enabled)) {
		if (enabled) {
			aov_enable(aov_type);
		} else {
			aov_disable(aov_type);
		}
		return true;
	}
	return false;
};

// Construct Top Level Acceleration Structure (TLAS) over the Meshes in the Scene
void Integrator::build_tlas() {
	tlas_builder->build(scene.meshes);
	tlas_converter->convert();
	update_bvh2_parent_indices();

	switch (cpu_config.bvh_type) {
		case BVHType::BVH:
		case BVHType::SBVH: CUDAMemory::memcpy_async(ptr_bvh_nodes_2, static_cast<BVH2 *>(tlas.get())->nodes.data(), tlas->node_count(), memory_stream); break;
		case BVHType::BVH4: CUDAMemory::memcpy_async(ptr_bvh_nodes_4, static_cast<BVH4 *>(tlas.get())->nodes.data(), tlas->node_count(), memory_stream); break;
		case BVHType::BVH8: CUDAMemory::memcpy_async(ptr_bvh_nodes_8, static_cast<BVH8 *>(tlas.get())->nodes.data(), tlas->node_count(), memory_stream); break;
		default: ASSERT_UNREACHABLE();
	}
	ASSERT(tlas->indices.data());

	for (int i = 0; i < scene.meshes.size(); i++) {
		const Mesh & mesh = scene.meshes[tlas->indices[i]];

		pinned_mesh_bvh_root_indices[i] = mesh_data_bvh_offsets[mesh.mesh_data_handle.handle] | (mesh.has_identity_transform() << 31);

		ASSERT(mesh.material_handle.handle != INVALID);
		pinned_mesh_material_ids[i] = mesh.material_handle.handle;

		memcpy(pinned_mesh_transforms     [i].cells, mesh.transform     .cells, sizeof(Matrix3x4));
		memcpy(pinned_mesh_transforms_inv [i].cells, mesh.transform_inv .cells, sizeof(Matrix3x4));
		memcpy(pinned_mesh_transforms_prev[i].cells, mesh.transform_prev.cells, sizeof(Matrix3x4));
	}

	CUDAMemory::memcpy_async(ptr_mesh_bvh_root_indices,  pinned_mesh_bvh_root_indices, scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_material_ids,      pinned_mesh_material_ids,     scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms,        pinned_mesh_transforms,       scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms_inv,    pinned_mesh_transforms_inv,   scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms_prev,   pinned_mesh_transforms_prev,  scene.meshes.size(), memory_stream);
}

void Integrator::update_bvh2_parent_indices() {
	if (!ptr_bvh2_parent_indices.ptr) return;

	Array<int> parent_indices(bvh_counter_count);
	for (size_t i = 0; i < parent_indices.size(); i++) {
		parent_indices[i] = INVALID;
	}

	auto add_bvh_parents = [&parent_indices](const Array<BVHNode2> & nodes, size_t base_index) {
		for (size_t node_index = 0; node_index < nodes.size(); node_index++) {
			// Every BVH2 reserves index 1 as a dummy node.  It is not part of
			// the tree: interpreting its zero-initialized left field as a child
			// link creates parent[base] = base + 1 and parent[base + 1] = base + 1.
			if (node_index == 1) continue;

			const BVHNode2 & node = nodes[node_index];
			if (node.is_leaf()) continue;

			ASSERT(node.left >= 2);
			const size_t left_child = base_index + static_cast<size_t>(node.left);
			ASSERT(left_child + 1 < parent_indices.size());
			parent_indices[left_child]     = static_cast<int>(base_index + node_index);
			parent_indices[left_child + 1] = static_cast<int>(base_index + node_index);
		}
	};

	auto validate_parent_chains = [&parent_indices](const Array<BVHNode2> & nodes, size_t base_index) {
		for (size_t node_index = 0; node_index < nodes.size(); node_index++) {
			if (node_index == 1) continue;

			int current = static_cast<int>(base_index + node_index);
			size_t steps = 0;
			while (current != INVALID) {
				ASSERT(current >= static_cast<int>(base_index));
				ASSERT(current < static_cast<int>(base_index + nodes.size()));
				ASSERT(steps++ < nodes.size());
				current = parent_indices[current];
			}
		}
	};

	const BVH2 & current_tlas = *static_cast<BVH2 *>(tlas.get());
	add_bvh_parents(current_tlas.nodes, 0);
	validate_parent_chains(current_tlas.nodes, 0);

	for (size_t mesh_data_index = 0; mesh_data_index < scene.asset_manager.mesh_datas.size(); mesh_data_index++) {
		const BVH2 & blas = *static_cast<BVH2 *>(scene.asset_manager.mesh_datas[mesh_data_index].bvh.get());
		add_bvh_parents(blas.nodes, mesh_data_bvh_offsets[mesh_data_index]);
		validate_parent_chains(blas.nodes, mesh_data_bvh_offsets[mesh_data_index]);
	}

	// parent_indices is local to this function. It must be copied before it is
	// destroyed; an asynchronous transfer could leave corrupted parent links on
	// the GPU and make the device-side parent walk fail to terminate.
	CUDAMemory::memcpy(ptr_bvh2_parent_indices, parent_indices.data(), parent_indices.size());
	cuda_module.get_global("bvh2_parent_index_count").set_value(static_cast<int>(parent_indices.size()));
}

void Integrator::update(float delta, Allocator * frame_allocator) {
	if (invalidated_gpu_config && gpu_config.enable_svgf && scene.camera.aperture_radius > 0.0f) {
		IO::print("WARNING: SVGF and DoF cannot simultaneously be enabled!\n"_sv);
		scene.camera.aperture_radius = 0.0f;
		invalidated_camera = true;
	}

	if (cpu_config.enable_scene_update) {
		scene.update(delta);
		invalidated_scene = true;
	} else if (gpu_config.enable_svgf || invalidated_scene) {
		scene.camera.update(0.0f);
		scene.update(0.0f);
	}

	if (invalidated_scene) {
		invalidated_scene = false;
		build_tlas();
	}
	
	// Keep counter collection and FPS measurement on independently indexed
	// camera paths. In particular, the counter frame index is never reused for
	// the timed run.
	switch (experiment_state) {
		case ExperimentState::PREPARING_WIDE_BVH:
			break;
		case ExperimentState::COLLECTING_COUNTERS:
			// Camera counter rays use a dedicated interpolated view path when the manifest
			// provides them, and otherwise fall back to the validation path. Vertex
			// counter rays do not consume the camera, and updating it here would
			// reset the renderer sample index every counter frame.
			if (!cpu_config.enable_vertex_counter_rays) {
				if (cpu_config.counter_quaternions_per_position > 0) {
					if (bvh_counter_dumped == 0) {
						IO::print("Quaternion counter sampling ({}): {} path positions x {} accepted directions = {} counter paths in {} GPU dispatch rounds.\n"_sv,
							cpu_config.counter_quaternion_single_ray ? "single forward ray" : "full pixel frame",
							cpu_config.counter_collection_frames,
							cpu_config.counter_quaternions_per_position,
							cpu_config.counter_collection_frames * uint64_t(cpu_config.counter_quaternions_per_position),
							cpu_config.counter_collection_render_frames());
						if (cpu_config.use_enclosed_camera_views && cpu_config.enclosed_counter_station_index >= 0) {
							IO::print("Counter training is restricted to enclosed station S{}; FPS evaluation remains on every enclosed station.\n"_sv,
								cpu_config.enclosed_counter_station_index);
						}
					}
					const uint64_t counter_sample_index = cpu_config.counter_quaternion_single_ray
						? bvh_counter_dumped * uint64_t(cpu_config.counter_quaternions_per_position)
						: bvh_counter_dumped;
					invalidated_camera |= scene.set_uniform_quaternion_counter_sample(
						counter_sample_index,
						cpu_config.counter_collection_frames,
						uint64_t(cpu_config.counter_quaternions_per_position),
						cpu_config.counter_quaternion_distribution,
						cpu_config.counter_quaternion_horizon_power,
						cpu_config.counter_quaternion_horizon_mix,
						cpu_config.counter_quaternion_roll_mode,
						cpu_config.counter_quaternion_single_ray
							? cpu_config.counter_single_ray_valid_yaw_degrees
							: cpu_config.counter_camera_valid_yaw_degrees,
						cpu_config.counter_quaternion_single_ray
							? cpu_config.counter_single_ray_valid_pitch_degrees
							: cpu_config.counter_camera_valid_pitch_degrees,
					cpu_config.use_enclosed_camera_views,
					cpu_config.enclosed_counter_station_index);
				} else if (cpu_config.use_enclosed_camera_views && scene.enclosed_camera_views.size() > 0) {
					if (bvh_counter_dumped == 0) {
						if (cpu_config.enclosed_counter_station_index >= 0) {
							IO::print("Using only enclosed counter station S{} without interpolation; FPS still evaluates every station.\n"_sv,
								cpu_config.enclosed_counter_station_index);
						} else {
							IO::print("Using {} fixed enclosed counter stations without interpolation.\n"_sv,
								scene.enclosed_camera_views.size());
						}
					}
					invalidated_camera |= scene.set_enclosed_counter_camera_sample(
						bvh_counter_dumped, cpu_config.enclosed_counter_station_index);
				} else if (cpu_config.use_dedicated_counter_camera_views && scene.counter_camera_views.size() > 0) {
					invalidated_camera |= scene.set_counter_camera_sample(
						bvh_counter_dumped, cpu_config.counter_collection_frames);
				} else {
					if (bvh_counter_dumped == 0) {
						if (cpu_config.use_dedicated_counter_camera_views) {
							IO::print("No dedicated counter camera views; using the existing camera keyframe path.\n"_sv);
						} else {
							IO::print("Dedicated counter camera views disabled; using the existing camera keyframe path.\n"_sv);
						}
					}
					invalidated_camera |= scene.set_camera_keyframe_sample(
						bvh_counter_dumped, cpu_config.counter_collection_frames);
				}
			}
			break;
		case ExperimentState::WARMING_UP_FPS:
			// Warm up with a fixed camera, then restart the measured path at 0.
			if (cpu_config.fps_uniform_quaternion_count > 0) {
				invalidated_camera |= scene.set_uniform_quaternion_fps_sample(
					fps_rotation_index,
					cpu_config.use_enclosed_camera_views ? fps_station_index : 0,
					cpu_config.fps_measurement_frames,
					uint64_t(cpu_config.fps_uniform_quaternion_count),
					cpu_config.fps_quaternion_distribution,
					cpu_config.fps_quaternion_roll_mode,
					cpu_config.fps_camera_valid_yaw_degrees,
					cpu_config.fps_camera_valid_pitch_degrees,
					cpu_config.use_enclosed_camera_views,
					cpu_config.use_dedicated_fps_camera_views);
			} else if (cpu_config.use_enclosed_camera_views && scene.enclosed_camera_views.size() > 0) {
				invalidated_camera |= scene.set_enclosed_camera_sample(0);
			} else if (cpu_config.use_dedicated_fps_camera_views && scene.counter_camera_views.size() > 0) {
				invalidated_camera |= scene.set_counter_camera_sample(0, cpu_config.fps_measurement_frames);
			} else {
				invalidated_camera |= scene.set_camera_keyframe_sample(0, cpu_config.fps_measurement_frames);
			}
			break;
		case ExperimentState::MEASURING_FPS:
			if (cpu_config.fps_uniform_quaternion_count > 0) {
				invalidated_camera |= scene.set_uniform_quaternion_fps_sample(
					fps_rotation_index,
					cpu_config.use_enclosed_camera_views ? fps_station_index : measuringFrame,
					cpu_config.fps_measurement_frames,
					uint64_t(cpu_config.fps_uniform_quaternion_count),
					cpu_config.fps_quaternion_distribution,
					cpu_config.fps_quaternion_roll_mode,
					cpu_config.fps_camera_valid_yaw_degrees,
					cpu_config.fps_camera_valid_pitch_degrees,
					cpu_config.use_enclosed_camera_views,
					cpu_config.use_dedicated_fps_camera_views);
			} else if (cpu_config.use_enclosed_camera_views && scene.enclosed_camera_views.size() > 0) {
				invalidated_camera |= scene.set_enclosed_camera_sample(measuringFrame);
			} else if (cpu_config.use_dedicated_fps_camera_views && scene.counter_camera_views.size() > 0) {
				invalidated_camera |= scene.set_counter_camera_sample(
					measuringFrame, cpu_config.fps_measurement_frames);
			} else {
				invalidated_camera |= scene.set_camera_keyframe_sample(
					measuringFrame, cpu_config.fps_measurement_frames);
			}
			break;
		case ExperimentState::IDLE:
		case ExperimentState::FINISHED:
			break;
	}
		
	scene.camera.update(delta);

	if (scene.camera.moved || invalidated_camera) {
		// Upload Camera
		struct CUDACamera {
			Vector3 position;
			Vector3 bottom_left_corner;
			Vector3 x_axis;
			Vector3 y_axis;
			float pixel_spread_angle;
			float aperture_radius;
			float focal_distance;
		} cuda_camera;

		cuda_camera.position           = scene.camera.position;
		cuda_camera.bottom_left_corner = scene.camera.bottom_left_corner_rotated;
		cuda_camera.x_axis             = scene.camera.x_axis_rotated;
		cuda_camera.y_axis             = scene.camera.y_axis_rotated;
		cuda_camera.pixel_spread_angle = scene.camera.pixel_spread_angle;
		cuda_camera.aperture_radius    = scene.camera.aperture_radius;
		cuda_camera.focal_distance     = scene.camera.focal_distance;

		global_camera.set_value_async(cuda_camera, memory_stream);

		if (!gpu_config.enable_svgf) {
			sample_index = 0;
		}

		invalidated_camera = false;
	}

	if (pixel_query_status == PixelQueryStatus::OUTPUT_READY) {
		CUDAMemory::memcpy_async(&pixel_query, CUDAMemory::Ptr<PixelQuery>(global_pixel_query.ptr), 1, memory_stream);

		if (pixel_query.mesh_id != INVALID) {
			pixel_query.mesh_id = tlas->indices[pixel_query.mesh_id];
		}

		// Reset pixel query
		pixel_query.pixel_index = INVALID;
		CUDAMemory::memcpy_async(CUDAMemory::Ptr<PixelQuery>(global_pixel_query.ptr), &pixel_query, 1, memory_stream);

		pixel_query_status = PixelQueryStatus::INACTIVE;
	}

	if (invalidated_aovs) {
		invalidated_aovs = false;

		for (size_t i = 0; i < size_t(AOVType::COUNT); i++) {
			bool is_enabled   = aov_is_enabled(AOVType(i));
			bool is_allocated = aovs[i].framebuffer.ptr != NULL;

			if (is_enabled && !is_allocated) {
				aovs[i].framebuffer = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
				aovs[i].accumulator = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
			} else if (!is_enabled && is_allocated) {
				CUDAMemory::free(aovs[i].framebuffer);
				CUDAMemory::free(aovs[i].accumulator);
			}
		}

		global_aovs.set_value_async(aovs, memory_stream);

		invalidated_gpu_config = true;
	}

	if (invalidated_gpu_config) {
		invalidated_gpu_config = false;
		sample_index = 0;
		global_config.set_value_async(gpu_config, memory_stream);
	} else if (scene.camera.moved && !gpu_config.enable_svgf) {
		sample_index = 0;
	} else {
		sample_index++;
	}

}

uint64_t Integrator::counter_cache_topology_hash() const {
	uint64_t hash = 1469598103934665603ull;
	const size_t tlas_node_count = scene.meshes.size() > 0 ? scene.meshes.size() * 2 - 1 : 0;
	hash = hash_bvh2(hash, tlas_raw, Math::min(tlas_node_count, tlas_raw.nodes.size()));
	hash = hash_value(hash, scene.asset_manager.mesh_datas.size());
	for (size_t i = 0; i < scene.asset_manager.mesh_datas.size(); ++i) {
		const BVH * source = scene.asset_manager.mesh_datas[i].bvh.get();
		if (source_bvh_type != BVHType::BVH && source_bvh_type != BVHType::SBVH) {
			IO::print("Counter caches require a BVH2 source (SAH or SBVH).\n"_sv);
			IO::exit(1);
		}
		const BVH2 & bvh = *static_cast<const BVH2 *>(source);
		hash = hash_value(hash, mesh_data_bvh_offsets[i]);
		hash = hash_bvh2(hash, bvh, bvh.nodes.size());
	}
	return hash;
}

void Integrator::save_counter_cache() const {
	if (cpu_config.counter_cache_save_filename.is_empty()) return;
	if (bvh_counter_results.size() != bvh_counter_count) {
		IO::print("Cannot save counter cache: expected {} BVH counters, got {}.\n"_sv,
			bvh_counter_count, bvh_counter_results.size());
		IO::exit(1);
	}
	if (cpu_config.separate_primary_shadow_counters &&
		bvh_counter_shadow_results.size() != bvh_counter_count) {
		IO::print("Cannot save counter cache: shadow-counter array is incomplete.\n"_sv);
		IO::exit(1);
	}

	CounterCacheHeader header = { };
	memcpy(header.magic, "BVHCNT01", 8);
	header.version = COUNTER_CACHE_VERSION;
	header.flags = cpu_config.separate_primary_shadow_counters
		? COUNTER_CACHE_FLAG_SEPARATE_SHADOW : 0u;
	header.topology_hash = counter_cache_topology_hash();
	header.node_count = bvh_counter_count;
	header.mesh_offset_count = mesh_data_bvh_offsets.size();
	header.counter_frames = cpu_config.counter_collection_frames;
	header.counter_bounces = cpu_config.counter_collection_bounces;
	header.quaternions_per_position = cpu_config.counter_quaternions_per_position;
	header.quaternion_distribution = uint32_t(cpu_config.counter_quaternion_distribution);
	header.quaternion_roll_mode = uint32_t(cpu_config.counter_quaternion_roll_mode);
	header.camera_yaw_degrees = cpu_config.counter_camera_valid_yaw_degrees;
	header.camera_pitch_degrees = cpu_config.counter_camera_valid_pitch_degrees;
	header.single_ray_yaw_degrees = cpu_config.counter_single_ray_valid_yaw_degrees;
	header.single_ray_pitch_degrees = cpu_config.counter_single_ray_valid_pitch_degrees;
	header.single_ray = cpu_config.counter_quaternion_single_ray;
	header.vertex_rays = cpu_config.enable_vertex_counter_rays;
	header.rays_per_vertex = cpu_config.counter_rays_per_vertex;
	header.closest_hit = cpu_config.enable_closest_hit_path_counter;
	header.russian_roulette_disabled = cpu_config.disable_russian_roulette_during_counter_collection;
	header.framebuffer_width = cpu_config.initial_width;
	header.framebuffer_height = cpu_config.initial_height;
	header.rays_per_pixel = cpu_config.rays_per_pixel_per_frame;
	header.russian_roulette_enabled = gpu_config.enable_russian_roulette;
	header.next_event_estimation_enabled = gpu_config.enable_next_event_estimation;

	uint64_t counter_hash = 1469598103934665603ull;
	counter_hash = hash_bytes(counter_hash, mesh_data_bvh_offsets.data(),
		sizeof(int) * mesh_data_bvh_offsets.size());
	counter_hash = hash_bytes(counter_hash, bvh_counter_results.data(),
		sizeof(uint64_t) * bvh_counter_results.size());
	if (cpu_config.separate_primary_shadow_counters) {
		counter_hash = hash_bytes(counter_hash, bvh_counter_shadow_results.data(),
			sizeof(uint64_t) * bvh_counter_shadow_results.size());
	}
	header.counter_hash = counter_hash;

	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, cpu_config.counter_cache_save_filename.c_str(), "wb");
#else
	file = fopen(cpu_config.counter_cache_save_filename.c_str(), "wb");
#endif
	const bool success = file &&
		fwrite(&header, sizeof(header), 1, file) == 1 &&
		fwrite(mesh_data_bvh_offsets.data(), sizeof(int), mesh_data_bvh_offsets.size(), file) == mesh_data_bvh_offsets.size() &&
		fwrite(bvh_counter_results.data(), sizeof(uint64_t), bvh_counter_results.size(), file) == bvh_counter_results.size() &&
		(!cpu_config.separate_primary_shadow_counters ||
			fwrite(bvh_counter_shadow_results.data(), sizeof(uint64_t), bvh_counter_shadow_results.size(), file) == bvh_counter_shadow_results.size());
	if (file) fclose(file);
	if (!success) {
		IO::print("Failed to write counter cache '{}'.\n"_sv, cpu_config.counter_cache_save_filename);
		IO::exit(1);
	}
	IO::print("Saved {} BVH traversal counters to '{}'.\n"_sv,
		bvh_counter_count, cpu_config.counter_cache_save_filename);
}

void Integrator::load_counter_cache() {
	if (counter_cache_loaded || cpu_config.counter_cache_load_filename.is_empty()) return;

	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, cpu_config.counter_cache_load_filename.c_str(), "rb");
#else
	file = fopen(cpu_config.counter_cache_load_filename.c_str(), "rb");
#endif
	CounterCacheHeader header = { };
	if (!file || fread(&header, sizeof(header), 1, file) != 1) {
		if (file) fclose(file);
		IO::print("Failed to open counter cache '{}'.\n"_sv, cpu_config.counter_cache_load_filename);
		IO::exit(1);
	}

	const uint32_t expected_flags = cpu_config.separate_primary_shadow_counters
		? COUNTER_CACHE_FLAG_SEPARATE_SHADOW : 0u;
	const bool metadata_matches =
		memcmp(header.magic, "BVHCNT01", 8) == 0 &&
		header.version == COUNTER_CACHE_VERSION &&
		header.flags == expected_flags &&
		header.node_count == bvh_counter_count &&
		header.mesh_offset_count == mesh_data_bvh_offsets.size() &&
		header.counter_frames == cpu_config.counter_collection_frames &&
		header.counter_bounces == cpu_config.counter_collection_bounces &&
		header.quaternions_per_position == cpu_config.counter_quaternions_per_position &&
		header.quaternion_distribution == uint32_t(cpu_config.counter_quaternion_distribution) &&
		header.quaternion_roll_mode == uint32_t(cpu_config.counter_quaternion_roll_mode) &&
		header.camera_yaw_degrees == cpu_config.counter_camera_valid_yaw_degrees &&
		header.camera_pitch_degrees == cpu_config.counter_camera_valid_pitch_degrees &&
		header.single_ray_yaw_degrees == cpu_config.counter_single_ray_valid_yaw_degrees &&
		header.single_ray_pitch_degrees == cpu_config.counter_single_ray_valid_pitch_degrees &&
		header.single_ray == uint32_t(cpu_config.counter_quaternion_single_ray) &&
		header.vertex_rays == uint32_t(cpu_config.enable_vertex_counter_rays) &&
		header.rays_per_vertex == cpu_config.counter_rays_per_vertex &&
		header.closest_hit == uint32_t(cpu_config.enable_closest_hit_path_counter) &&
		header.russian_roulette_disabled == uint32_t(cpu_config.disable_russian_roulette_during_counter_collection) &&
		header.framebuffer_width == cpu_config.initial_width &&
		header.framebuffer_height == cpu_config.initial_height &&
		header.rays_per_pixel == cpu_config.rays_per_pixel_per_frame &&
		header.russian_roulette_enabled == uint32_t(
			cpu_config.disable_russian_roulette_during_counter_collection ? false : gpu_config.enable_russian_roulette) &&
		header.next_event_estimation_enabled == uint32_t(gpu_config.enable_next_event_estimation);
	if (!metadata_matches) {
		fclose(file);
		IO::print("Counter cache '{}' does not match the current collection settings or BVH size.\n"_sv,
			cpu_config.counter_cache_load_filename);
		IO::exit(1);
	}

	Array<int> cached_offsets(mesh_data_bvh_offsets.size());
	bvh_counter_results.resize(bvh_counter_count);
	if (cpu_config.separate_primary_shadow_counters) {
		bvh_counter_shadow_results.resize(bvh_counter_count);
	}
	const bool read_success =
		fread(cached_offsets.data(), sizeof(int), cached_offsets.size(), file) == cached_offsets.size() &&
		fread(bvh_counter_results.data(), sizeof(uint64_t), bvh_counter_results.size(), file) == bvh_counter_results.size() &&
		(!cpu_config.separate_primary_shadow_counters ||
			fread(bvh_counter_shadow_results.data(), sizeof(uint64_t), bvh_counter_shadow_results.size(), file) == bvh_counter_shadow_results.size());
	fclose(file);
	if (!read_success || memcmp(cached_offsets.data(), mesh_data_bvh_offsets.data(),
		sizeof(int) * mesh_data_bvh_offsets.size()) != 0) {
		IO::print("Counter cache '{}' is truncated or has incompatible BVH offsets.\n"_sv,
			cpu_config.counter_cache_load_filename);
		IO::exit(1);
	}

	uint64_t counter_hash = 1469598103934665603ull;
	counter_hash = hash_bytes(counter_hash, cached_offsets.data(), sizeof(int) * cached_offsets.size());
	counter_hash = hash_bytes(counter_hash, bvh_counter_results.data(), sizeof(uint64_t) * bvh_counter_results.size());
	if (cpu_config.separate_primary_shadow_counters) {
		counter_hash = hash_bytes(counter_hash, bvh_counter_shadow_results.data(),
			sizeof(uint64_t) * bvh_counter_shadow_results.size());
	}
	if (header.counter_hash != counter_hash || header.topology_hash != counter_cache_topology_hash()) {
		IO::print("Counter cache '{}' failed its checksum or BVH topology validation.\n"_sv,
			cpu_config.counter_cache_load_filename);
		IO::exit(1);
	}

	counter_cache_loaded = true;
	IO::print("Loaded {} BVH traversal counters from '{}'; collection pass skipped.\n"_sv,
		bvh_counter_count, cpu_config.counter_cache_load_filename);
}

void Integrator::collapseBVH() {
	//bv2 -> bvh8
	ASSERT(!cpu_config.separate_primary_shadow_counters ||
		bvh_counter_results.size() == bvh_counter_shadow_results.size());
	ASSERT(std::isfinite(cpu_config.shadow_counter_weight) && cpu_config.shadow_counter_weight >= 0.0f);
	if (cpu_config.separate_primary_shadow_counters && bvh_counter_results.size() > 0) {
		IO::print("Separate counter TLAS roots: primary {}, shadow {}, weight {}, mode {}.\n"_sv,
			bvh_counter_results[0], bvh_counter_shadow_results[0], cpu_config.shadow_counter_weight,
			cpu_config.normalize_primary_shadow_counters ? "root-normalized" : "raw-count");
	}
	if (!cpu_config.separate_primary_shadow_counters && bvh_counter_results.size() > 0) {
		if (cpu_config.enable_vertex_counter_rays && cpu_config.enable_vertex_counter_shadow_nee) {
			IO::print("Unified vertex P+S TLAS root: {}.\n"_sv, bvh_counter_results[0]);
		} else if (cpu_config.counter_quaternion_single_ray &&
			cpu_config.counter_quaternions_per_position > 0) {
			IO::print("Unified quaternion single-ray TLAS root: {}.\n"_sv, bvh_counter_results[0]);
		} else {
			IO::print("Unified pixel TLAS root: {}.\n"_sv, bvh_counter_results[0]);
		}
	}

	// Encode a normalized primary/shadow mixture back into a high-precision
	// integer counter distribution. Each TLAS/BLAS must use its own roots:
	//   q_i = (P_i/P_root + w*S_i/S_root) / (1+w)
	// Missing components are omitted from the denominator so the local root
	// remains exactly one. The converter can then keep using node/root (DP) or
	// child/parent (Wald) ratios without knowing about the two source buffers.
	constexpr uint64_t normalized_counter_scale = 1ull << 52;
	auto make_local_counter = [&](size_t base, size_t count) {
		Array<uint64_t> local_counter(count);
		if (!(counterCollapse || guRDTC)) return local_counter;

		ASSERT(base + count <= bvh_counter_results.size());
		if (!cpu_config.separate_primary_shadow_counters) {
			for (size_t n = 0; n < count; n++) local_counter[n] = bvh_counter_results[base + n];
			return local_counter;
		}

		ASSERT(base + count <= bvh_counter_shadow_results.size());
		if (!cpu_config.normalize_primary_shadow_counters) {
			const long double shadow_weight = cpu_config.shadow_counter_weight;
			const long double maximum_counter = std::numeric_limits<uint64_t>::max();
			for (size_t n = 0; n < count; n++) {
				const long double combined_counter =
					static_cast<long double>(bvh_counter_results[base + n]) +
					shadow_weight * static_cast<long double>(bvh_counter_shadow_results[base + n]);
				local_counter[n] = combined_counter >= maximum_counter
					? std::numeric_limits<uint64_t>::max()
					: static_cast<uint64_t>(std::floor(combined_counter + 0.5L));
			}
			return local_counter;
		}

		const uint64_t primary_root = bvh_counter_results[base];
		const uint64_t shadow_root = bvh_counter_shadow_results[base];
		const double primary_mix_weight = primary_root > 0 ? 1.0 : 0.0;
		const double shadow_mix_weight = shadow_root > 0 ? double(cpu_config.shadow_counter_weight) : 0.0;
		const double mix_weight_sum = primary_mix_weight + shadow_mix_weight;
		if (mix_weight_sum == 0.0) return local_counter;

		for (size_t n = 0; n < count; n++) {
			const double primary_probability = primary_root > 0
				? Math::min(double(bvh_counter_results[base + n]) / double(primary_root), 1.0)
				: 0.0;
			const double shadow_probability = shadow_root > 0
				? Math::min(double(bvh_counter_shadow_results[base + n]) / double(shadow_root), 1.0)
				: 0.0;
			const double mixture_probability =
				(primary_mix_weight * primary_probability + shadow_mix_weight * shadow_probability) / mix_weight_sum;
			ASSERT(std::isfinite(mixture_probability));
			local_counter[n] = static_cast<uint64_t>(std::floor(
				mixture_probability * double(normalized_counter_scale) + 0.5));
		}
		return local_counter;
	};

	if (target_wide_bvh_type == BVHType::BVH4) {
		const size_t mesh_data_count = scene.asset_manager.mesh_datas.size();
		auto convert_to_bvh4 = [&](BVH2 & source, Array<uint64_t> local_counter, bool allow_leaf_merging) {
			OwnPtr<BVH4> destination = make_owned<BVH4>();
			BVH4Converter converter(*destination.get(), source);
			converter.counterCollapse = counterCollapse;
			converter.counterCostLambda = cpu_config.counter_cost_lambda;
			converter.counterCostMode = cpu_config.counter_cost_mode;
			converter.counterCollapseMaxDepth = cpu_config.counter_collapse_max_depth;
			converter.legacyCounterPrimitiveCost = cpu_config.legacy_counter_primitive_cost;
			converter.allowLeafMerging = allow_leaf_merging;
			converter.counter = std::move(local_counter);
			if (waldCollapse) converter.convert_greedy();
			else converter.convert_dp();
			return destination;
		};

		for (size_t mesh_index = 0; mesh_index < mesh_data_count; ++mesh_index) {
			BVH2 & source = *static_cast<BVH2 *>(scene.asset_manager.mesh_datas[mesh_index].bvh.get());
			Array<uint64_t> local_counter = make_local_counter(
				mesh_data_bvh_offsets[mesh_index], source.nodes.size());
			scene.asset_manager.mesh_datas[mesh_index].bvh =
				convert_to_bvh4(source, std::move(local_counter), true);
		}

		BVH2 & source_tlas = *static_cast<BVH2 *>(tlas.get());
		Array<uint64_t> tlas_counter = make_local_counter(0, source_tlas.nodes.size());
		tlas = convert_to_bvh4(source_tlas, std::move(tlas_counter), false);

		mesh_data_bvh_offsets.resize(mesh_data_count);
		mesh_data_triangle_offsets.resize(mesh_data_count);
		Array<int> mesh_data_index_offsets(mesh_data_count);
		size_t aggregated_bvh_node_count = 2 * scene.meshes.size();
		size_t aggregated_triangle_count = 0;
		size_t aggregated_index_count = 0;
		for (size_t mesh_index = 0; mesh_index < mesh_data_count; ++mesh_index) {
			mesh_data_bvh_offsets[mesh_index] = aggregated_bvh_node_count;
			mesh_data_triangle_offsets[mesh_index] = aggregated_triangle_count;
			mesh_data_index_offsets[mesh_index] = aggregated_index_count;
			aggregated_bvh_node_count += scene.asset_manager.mesh_datas[mesh_index].bvh->node_count();
			aggregated_triangle_count += scene.asset_manager.mesh_datas[mesh_index].triangles.size();
			aggregated_index_count += scene.asset_manager.mesh_datas[mesh_index].bvh->indices.size();
		}

		Array<CUDATriangle> aggregated_triangles(aggregated_index_count);
		Array<int> aggregated_triangle_material_ids(aggregated_index_count);
		reverse_indices.resize(aggregated_triangle_count);
		for (int mesh_index = 0; mesh_index < mesh_data_count; ++mesh_index) {
			const MeshData & mesh_data = scene.asset_manager.mesh_datas[mesh_index];
			for (size_t i = 0; i < mesh_data.bvh->indices.size(); ++i) {
				const int source_triangle_index = mesh_data.bvh->indices[i];
				const Triangle & triangle = mesh_data.triangles[source_triangle_index];
				const int destination_index = mesh_data_index_offsets[mesh_index] + int(i);
				aggregated_triangle_material_ids[destination_index] =
					mesh_data.material_ids.size() == mesh_data.triangles.size()
					? mesh_data.material_ids[source_triangle_index] : INVALID;
				aggregated_triangles[destination_index].position_0 = triangle.position_0;
				aggregated_triangles[destination_index].position_edge_1 = triangle.position_1 - triangle.position_0;
				aggregated_triangles[destination_index].position_edge_2 = triangle.position_2 - triangle.position_0;
				aggregated_triangles[destination_index].normal_0 = triangle.normal_0;
				aggregated_triangles[destination_index].normal_edge_1 = triangle.normal_1 - triangle.normal_0;
				aggregated_triangles[destination_index].normal_edge_2 = triangle.normal_2 - triangle.normal_0;
				aggregated_triangles[destination_index].tex_coord_0 = triangle.tex_coord_0;
				aggregated_triangles[destination_index].tex_coord_edge_1 = triangle.tex_coord_1 - triangle.tex_coord_0;
				aggregated_triangles[destination_index].tex_coord_edge_2 = triangle.tex_coord_2 - triangle.tex_coord_0;
				reverse_indices[mesh_data_triangle_offsets[mesh_index] + source_triangle_index] = destination_index;
			}
		}
		CUDAMemory::memcpy_async(ptr_triangles, aggregated_triangles.data(), aggregated_triangles.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_triangle_material_ids, aggregated_triangle_material_ids.data(), aggregated_triangle_material_ids.size(), memory_stream);

		Array<BVHNode4> aggregated_bvh_nodes(aggregated_bvh_node_count);
		const BVH4 & rebuilt_tlas = static_cast<const BVH4 &>(*tlas.get());
		ASSERT(rebuilt_tlas.nodes.size() <= 2 * scene.meshes.size());
		for (size_t node_index = 0; node_index < rebuilt_tlas.nodes.size(); ++node_index) {
			aggregated_bvh_nodes[node_index] = rebuilt_tlas.nodes[node_index];
		}
		for (int mesh_index = 0; mesh_index < mesh_data_count; ++mesh_index) {
			const MeshData & mesh_data = scene.asset_manager.mesh_datas[mesh_index];
			const BVH4 & bvh = static_cast<const BVH4 &>(*mesh_data.bvh.get());
			BVHNode4 * destination = aggregated_bvh_nodes.data() + mesh_data_bvh_offsets[mesh_index];
			for (size_t node_index = 0; node_index < bvh.nodes.size(); ++node_index) {
				destination[node_index] = bvh.nodes[node_index];
				const int child_count = destination[node_index].get_child_count();
				for (int child_slot = 0; child_slot < child_count; ++child_slot) {
					if (destination[node_index].is_leaf(child_slot))
						destination[node_index].get_index(child_slot) += mesh_data_index_offsets[mesh_index];
					else
						destination[node_index].get_index(child_slot) += mesh_data_bvh_offsets[mesh_index];
				}
			}
		}

		for (int mesh_index = 0; mesh_index < scene.meshes.size(); ++mesh_index) {
			const Mesh & mesh = scene.meshes[tlas->indices[mesh_index]];
			pinned_mesh_bvh_root_indices[mesh_index] =
				mesh_data_bvh_offsets[mesh.mesh_data_handle.handle] | (mesh.has_identity_transform() << 31);
			ASSERT(mesh.material_handle.handle != INVALID);
			pinned_mesh_material_ids[mesh_index] = mesh.material_handle.handle;
			memcpy(pinned_mesh_transforms[mesh_index].cells, mesh.transform.cells, sizeof(Matrix3x4));
			memcpy(pinned_mesh_transforms_inv[mesh_index].cells, mesh.transform_inv.cells, sizeof(Matrix3x4));
			memcpy(pinned_mesh_transforms_prev[mesh_index].cells, mesh.transform_prev.cells, sizeof(Matrix3x4));
		}
		CUDAMemory::memcpy_async(ptr_mesh_bvh_root_indices, pinned_mesh_bvh_root_indices, scene.meshes.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_mesh_material_ids, pinned_mesh_material_ids, scene.meshes.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_mesh_transforms, pinned_mesh_transforms, scene.meshes.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_mesh_transforms_inv, pinned_mesh_transforms_inv, scene.meshes.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_mesh_transforms_prev, pinned_mesh_transforms_prev, scene.meshes.size(), memory_stream);

		CUDAMemory::free(ptr_bvh_nodes_2);
		ptr_bvh_nodes_4 = CUDAMemory::malloc<BVHNode4>(aggregated_bvh_nodes);
		cuda_module.get_global("bvh4_nodes").set_value(ptr_bvh_nodes_4);
		tlas_converter = make_owned<BVH4Converter>(static_cast<BVH4 &>(*tlas.get()), tlas_raw);
		cpu_config.bvh_type = BVHType::BVH4;
		return;
	}

	size_t mesh_data_count = scene.asset_manager.mesh_datas.size();
	for (size_t i = 0; i < mesh_data_count; i++) {
		BVH2& oldBvh = *static_cast<BVH2*>(scene.asset_manager.mesh_datas[i].bvh.get());
		const size_t base = mesh_data_bvh_offsets[i];
		Array<uint64_t> local_counter = make_local_counter(base, oldBvh.nodes.size());
		OwnPtr<BVH8> newBvh = make_owned<BVH8>();
		BVH8Converter converter(*newBvh.get(), oldBvh);
		//조건에 따라 converter 조건 결정
		converter.counterCollapse = counterCollapse;
		converter.counterCostLambda = cpu_config.counter_cost_lambda;
		converter.counterCostMode = cpu_config.counter_cost_mode;
		converter.waldCollapseMetric = cpu_config.wald_collapse_metric;
		converter.waldSahMaxDepth = cpu_config.wald_sah_max_depth;
		converter.waldPrimitiveWeight = cpu_config.wald_primitive_weight;
		converter.waldPrimitiveMaxPenalty = cpu_config.wald_primitive_max_penalty;
		converter.waldOverlapBetaMax = cpu_config.wald_overlap_beta_max;
		converter.waldOverlapBetaPower = cpu_config.wald_overlap_beta_power;
		converter.counterCollapseMaxDepth = cpu_config.counter_collapse_max_depth;
		converter.legacyCounterPrimitiveCost = cpu_config.legacy_counter_primitive_cost;
		converter.guRDTC = guRDTC;
		converter.guRDTCThreshold = guRDTCThreshold;
		converter.counter = std::move(local_counter);
		if (guRDTC)
			converter.convert_gu_rdtc();
		else if (waldCollapse)
			converter.convert_greedy();
		else
			converter.convert();

		scene.asset_manager.mesh_datas[i].bvh = std::move(newBvh);
	}

	const BVH2& oldTlas = *static_cast<BVH2*>(tlas.get());
	Array<uint64_t> local_counter = make_local_counter(0, oldTlas.nodes.size());
	OwnPtr<BVH8> newTlas = make_owned<BVH8>();
	
	BVH8Converter converter(*newTlas.get(), oldTlas);
	converter.counterCollapse = counterCollapse;
	converter.counterCostLambda = cpu_config.counter_cost_lambda;
	converter.counterCostMode = cpu_config.counter_cost_mode;
	converter.waldCollapseMetric = cpu_config.wald_collapse_metric;
	converter.waldSahMaxDepth = cpu_config.wald_sah_max_depth;
	converter.waldPrimitiveWeight = cpu_config.wald_primitive_weight;
	converter.waldPrimitiveMaxPenalty = cpu_config.wald_primitive_max_penalty;
	converter.waldOverlapBetaMax = cpu_config.wald_overlap_beta_max;
	converter.waldOverlapBetaPower = cpu_config.wald_overlap_beta_power;
	converter.counterCollapseMaxDepth = cpu_config.counter_collapse_max_depth;
	converter.legacyCounterPrimitiveCost = cpu_config.legacy_counter_primitive_cost;
	converter.guRDTC = guRDTC;
	converter.guRDTCThreshold = guRDTCThreshold;
	converter.counter = std::move(local_counter);
	if (guRDTC)
		converter.convert_gu_rdtc();
	else if (waldCollapse)
		converter.convert_greedy();
	else
		converter.convert();
	tlas = std::move(newTlas);
	
	//aggregated bvh8 upload
	mesh_data_bvh_offsets.resize(mesh_data_count);
	mesh_data_triangle_offsets.resize(mesh_data_count);

	Array<int> mesh_data_index_offsets(mesh_data_count);

	size_t aggregated_bvh_node_count = 2 * scene.meshes.size(); // Reserve 2 times Mesh count for TLAS
	size_t aggregated_triangle_count = 0;
	size_t aggregated_index_count = 0;

	for (size_t i = 0; i < mesh_data_count; i++) {
		mesh_data_bvh_offsets[i] = aggregated_bvh_node_count;
		mesh_data_triangle_offsets[i] = aggregated_triangle_count;
		mesh_data_index_offsets[i] = aggregated_index_count; //bvh starting positions

		aggregated_bvh_node_count += scene.asset_manager.mesh_datas[i].bvh->node_count();
		aggregated_triangle_count += scene.asset_manager.mesh_datas[i].triangles.size();
		aggregated_index_count += scene.asset_manager.mesh_datas[i].bvh->indices.size();;
	}

	Array<CUDATriangle> aggregated_triangles(aggregated_index_count);
	Array<int> aggregated_triangle_material_ids(aggregated_index_count);
	reverse_indices.resize(aggregated_triangle_count);

	for (int m = 0; m < mesh_data_count; m++) {
		const MeshData& mesh_data = scene.asset_manager.mesh_datas[m];

		for (size_t i = 0; i < mesh_data.bvh->indices.size(); i++) {
			int index = mesh_data.bvh->indices[i];
			const Triangle& triangle = mesh_data.triangles[index];
			aggregated_triangle_material_ids[mesh_data_index_offsets[m] + i] =
				mesh_data.material_ids.size() == mesh_data.triangles.size()
				? mesh_data.material_ids[index]
				: INVALID;

			aggregated_triangles[mesh_data_index_offsets[m] + i].position_0 = triangle.position_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].position_edge_1 = triangle.position_1 - triangle.position_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].position_edge_2 = triangle.position_2 - triangle.position_0;

			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_0 = triangle.normal_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_edge_1 = triangle.normal_1 - triangle.normal_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].normal_edge_2 = triangle.normal_2 - triangle.normal_0;

			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_0 = triangle.tex_coord_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_edge_1 = triangle.tex_coord_1 - triangle.tex_coord_0;
			aggregated_triangles[mesh_data_index_offsets[m] + i].tex_coord_edge_2 = triangle.tex_coord_2 - triangle.tex_coord_0;

			reverse_indices[mesh_data_triangle_offsets[m] + index] = mesh_data_index_offsets[m] + i;
		}
	}

	// 기존 triangle GPU allocation 재사용
	CUDAMemory::memcpy_async(ptr_triangles, aggregated_triangles.data(), aggregated_triangles.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_triangle_material_ids, aggregated_triangle_material_ids.data(), aggregated_triangle_material_ids.size(), memory_stream);

	Array<BVHNode8> aggregated_bvh_nodes(aggregated_bvh_node_count);

	// BVH8 traversal always starts at global node 0.  The first
	// 2 * mesh_count slots are reserved for the TLAS, so populate that region
	// before appending the offset-adjusted BLAS nodes below.  TLAS node-local
	// child/primitive bases intentionally remain unchanged: its leaf primitive
	// indices address tlas->indices, not the aggregated BLAS-node array.
	const BVH8 & rebuilt_tlas = static_cast<const BVH8 &>(*tlas.get());
	ASSERT(rebuilt_tlas.nodes.size() <= 2 * scene.meshes.size());
	for (size_t n = 0; n < rebuilt_tlas.nodes.size(); n++) {
		aggregated_bvh_nodes[n] = rebuilt_tlas.nodes[n];
	}

	// Each individual BVH needs to put its Nodes in a shared aggregated array of BVH Nodes before being upload to the GPU
	// The procedure to do this is different for each BVH type
	for (int m = 0; m < mesh_data_count; m++) {
		const MeshData& mesh_data = scene.asset_manager.mesh_datas[m];
		const BVH8* bvh = static_cast<const BVH8*>(mesh_data.bvh.get());

		int index_offset = mesh_data_index_offsets[m];
		int bvh_offset = mesh_data_bvh_offsets[m];

		BVHNode8* dst = aggregated_bvh_nodes.data() + bvh_offset;

		for (size_t n = 0; n < bvh->nodes.size(); n++) {
			BVHNode8& node = dst[n];
			node = bvh->nodes[n];

			node.base_index_triangle += index_offset;
			node.base_index_child += bvh_offset;
		}
	}

	for (int i = 0; i < scene.meshes.size(); i++) {
		const Mesh& mesh = scene.meshes[tlas->indices[i]];

		pinned_mesh_bvh_root_indices[i] = mesh_data_bvh_offsets[mesh.mesh_data_handle.handle] | (mesh.has_identity_transform() << 31);

		ASSERT(mesh.material_handle.handle != INVALID);
		pinned_mesh_material_ids[i] = mesh.material_handle.handle;

		memcpy(pinned_mesh_transforms[i].cells, mesh.transform.cells, sizeof(Matrix3x4));
		memcpy(pinned_mesh_transforms_inv[i].cells, mesh.transform_inv.cells, sizeof(Matrix3x4));
		memcpy(pinned_mesh_transforms_prev[i].cells, mesh.transform_prev.cells, sizeof(Matrix3x4));
	}

	CUDAMemory::memcpy_async(ptr_mesh_bvh_root_indices, pinned_mesh_bvh_root_indices, scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_material_ids, pinned_mesh_material_ids, scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms, pinned_mesh_transforms, scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms_inv, pinned_mesh_transforms_inv, scene.meshes.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_mesh_transforms_prev, pinned_mesh_transforms_prev, scene.meshes.size(), memory_stream);
	// material / transform / inverse / previous도 동일

	CUDAMemory::free(ptr_bvh_nodes_2);
	ptr_bvh_nodes_8 = CUDAMemory::malloc<BVHNode8>(aggregated_bvh_nodes);
	cuda_module.get_global("bvh8_nodes").set_value(ptr_bvh_nodes_8);

	tlas_converter = make_owned<BVH8Converter>(static_cast<BVH8&>(*tlas.get()), tlas_raw);


	cpu_config.bvh_type = BVHType::BVH8;
	//이후 trace 커널을 bvh8로 수정(이건 pathtracerer에서 필요)
}
