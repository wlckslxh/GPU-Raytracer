#include "Pathtracer.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include <Imgui/imgui.h>
#include <cudaProfiler.h>

#include "Core/Allocators/LinearAllocator.h"
#include "Core/IO.h"

#include "CUDA/Common.h"

void Pathtracer::write_experiment_fps_csv() const {
	const uint64_t measured_frame_count = cpu_config.fps_measurement_frames *
		uint64_t(Math::max(cpu_config.fps_uniform_quaternion_count, 1)) *
		(cpu_config.use_enclosed_camera_views
			? uint64_t(Math::max(scene.enclosed_camera_views.size(), size_t(1))) : 1ull);
	const char * source_bvh = "unknown";
	switch (source_bvh_type) {
		case BVHType::BVH:  source_bvh = "sah";  break;
		case BVHType::SBVH: source_bvh = "sbvh"; break;
		case BVHType::BVH4: source_bvh = "bvh4"; break;
		case BVHType::BVH8: source_bvh = "bvh8"; break;
	}

	const char * scene_name = "scene";
	std::string scene_stem;
	if (cpu_config.scene_filenames.size() > 0) {
		scene_stem = std::filesystem::path(cpu_config.scene_filenames[0].data()).stem().string();
		if (!scene_stem.empty()) scene_name = scene_stem.c_str();
	}

	const std::filesystem::path directory = "statistics/fps";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		std::fprintf(stderr, "WARNING: Could not create FPS statistics directory: %s\n", error.message().c_str());
		return;
	}

	// Preserve the existing 1-SPP experiment files. Multi-sample frames use a
	// separate schema and filename so their timing rows cannot be mixed with
	// the historical 1-SPP measurements.
	const bool multi_sample_frame = cpu_config.rays_per_pixel_per_frame != 1;
	std::string filename_stem = scene_name;
	if (!cpu_config.experiment_tag.is_empty()) {
		std::string sanitized_tag = cpu_config.experiment_tag.c_str();
		for (char & character : sanitized_tag) {
			const bool valid =
				(character >= 'a' && character <= 'z') ||
				(character >= 'A' && character <= 'Z') ||
				(character >= '0' && character <= '9') ||
				character == '-' || character == '_';
			if (!valid) character = '_';
		}
		filename_stem += "_exp-" + sanitized_tag;
		// 1-SPP and multi-sample rows have different schemas. Keep only this
		// schema marker in the filename; the exact SPP remains in the CSV row.
		if (multi_sample_frame) filename_stem += "_ms";
	} else {
		// Untagged legacy runs still use a condition-specific filename. Tagged
		// experiment files keep those values only in their CSV rows and use the
		// tag solely for information that is not represented by the schema.
		filename_stem += target_wide_bvh_type == BVHType::BVH4
			? "_bvh2_to_bvh4_" : "_bvh2_to_bvh8_";
		if (guRDTC) {
			filename_stem += cpu_config.enable_gu_hybrid_bvh8 ? "gu_hybrid_rdtc_t" : "gu_rdtc_t";
			filename_stem += std::to_string(guRDTCThreshold) + "_";
		} else {
			filename_stem += "sweep_";
		}
		filename_stem += "b" + std::to_string(cpu_config.counter_collection_bounces) +
			"_r" + std::to_string(cpu_config.measurement_bounces);
		filename_stem += cpu_config.disable_russian_roulette_during_counter_collection
			? "_counter_rr_off" : "_counter_rr_on";
		filename_stem += cpu_config.enable_closest_hit_path_counter
			? "_counter_path_closest" : "_counter_path_visit";
		if (cpu_config.enable_vertex_counter_rays) {
			filename_stem += "_counter_vertex_rpv" + std::to_string(cpu_config.counter_rays_per_vertex);
			if (cpu_config.vertex_counter_area_weight > 0.0f) {
				filename_stem += "_area" + std::to_string(cpu_config.vertex_counter_area_weight);
			}
		} else {
			filename_stem += "_counter_pixel";
		}
		if (multi_sample_frame) {
			filename_stem += "_spp" + std::to_string(cpu_config.rays_per_pixel_per_frame);
		}
	}
	filename_stem += ".csv";
	const std::filesystem::path filename = directory / filename_stem;
	const bool write_header = !std::filesystem::exists(filename) || std::filesystem::file_size(filename, error) == 0;

	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, filename.string().c_str(), "ab");
#else
	file = fopen(filename.string().c_str(), "ab");
#endif
	if (!file) {
		std::fprintf(stderr, "WARNING: Could not write FPS statistics file: %s\n", filename.string().c_str());
		return;
	}

	if (guRDTC) {
		if (write_header) {
			std::fprintf(file, multi_sample_frame
				? "scene,source_bvh,gu_rdtc,gu_threshold,counter_bounces,counter_rr_disabled,measurement_bounces,counter_frames,warmup_frames,fps_frames,rays_per_pixel,total_time_ms,fps\n"
				: "scene,source_bvh,gu_rdtc,gu_threshold,counter_bounces,counter_rr_disabled,measurement_bounces,counter_frames,warmup_frames,fps_frames,total_time_ms,fps\n");
		}
		if (multi_sample_frame) {
			std::fprintf(file, "%s,%s,1,%llu,%d,%d,%d,%llu,%llu,%llu,%d,%.6f,%.6f\n",
				scene_name, source_bvh, static_cast<unsigned long long>(guRDTCThreshold),
				cpu_config.counter_collection_bounces, cpu_config.disable_russian_roulette_during_counter_collection ? 1 : 0, cpu_config.measurement_bounces,
				static_cast<unsigned long long>(cpu_config.counter_collection_frames),
				static_cast<unsigned long long>(cpu_config.fps_warmup_frames),
				static_cast<unsigned long long>(measured_frame_count),
				cpu_config.rays_per_pixel_per_frame, total_frame_time_ms, static_cast<double>(experiment_fps));
		} else {
			std::fprintf(file, "%s,%s,1,%llu,%d,%d,%d,%llu,%llu,%llu,%.6f,%.6f\n",
				scene_name, source_bvh, static_cast<unsigned long long>(guRDTCThreshold),
				cpu_config.counter_collection_bounces, cpu_config.disable_russian_roulette_during_counter_collection ? 1 : 0, cpu_config.measurement_bounces,
				static_cast<unsigned long long>(cpu_config.counter_collection_frames),
				static_cast<unsigned long long>(cpu_config.fps_warmup_frames),
				static_cast<unsigned long long>(measured_frame_count),
				total_frame_time_ms, static_cast<double>(experiment_fps));
		}
	} else {
		if (write_header) {
			std::fprintf(file, multi_sample_frame
				? "scene,source_bvh,counter_collapse,wald_collapse,counter_bounces,counter_rr_disabled,measurement_bounces,counter_frames,warmup_frames,fps_frames,rays_per_pixel,total_time_ms,fps\n"
				: "scene,source_bvh,counter_collapse,wald_collapse,counter_bounces,counter_rr_disabled,measurement_bounces,counter_frames,warmup_frames,fps_frames,total_time_ms,fps\n");
		}
		if (multi_sample_frame) {
			std::fprintf(file, "%s,%s,%d,%d,%d,%d,%d,%llu,%llu,%llu,%d,%.6f,%.6f\n",
				scene_name, source_bvh, counterCollapse ? 1 : 0, waldCollapse ? 1 : 0,
				cpu_config.counter_collection_bounces, cpu_config.disable_russian_roulette_during_counter_collection ? 1 : 0, cpu_config.measurement_bounces,
				static_cast<unsigned long long>(cpu_config.counter_collection_frames),
				static_cast<unsigned long long>(cpu_config.fps_warmup_frames),
				static_cast<unsigned long long>(measured_frame_count),
				cpu_config.rays_per_pixel_per_frame, total_frame_time_ms, static_cast<double>(experiment_fps));
		} else {
			std::fprintf(file, "%s,%s,%d,%d,%d,%d,%d,%llu,%llu,%llu,%.6f,%.6f\n",
				scene_name, source_bvh, counterCollapse ? 1 : 0, waldCollapse ? 1 : 0,
				cpu_config.counter_collection_bounces, cpu_config.disable_russian_roulette_during_counter_collection ? 1 : 0, cpu_config.measurement_bounces,
				static_cast<unsigned long long>(cpu_config.counter_collection_frames),
				static_cast<unsigned long long>(cpu_config.fps_warmup_frames),
				static_cast<unsigned long long>(measured_frame_count),
				total_frame_time_ms, static_cast<double>(experiment_fps));
		}
	}
	std::fclose(file);

	IO::print("Wrote experiment FPS CSV: {}\n"_sv, filename.string().c_str());
}

void Pathtracer::write_gu_pipeline_csv() const {
	if (!cpu_config.enable_gu_pipeline_timing) return;

	std::string scene_name = "scene";
	if (cpu_config.scene_filenames.size() > 0) {
		const std::string candidate = std::filesystem::path(cpu_config.scene_filenames[0].data()).stem().string();
		if (!candidate.empty()) scene_name = candidate;
	}
	std::string tag = cpu_config.experiment_tag.is_empty() ? "untagged" : cpu_config.experiment_tag.c_str();
	for (char & character : tag) {
		const bool valid =
			(character >= 'a' && character <= 'z') ||
			(character >= 'A' && character <= 'Z') ||
			(character >= '0' && character <= '9') || character == '-' || character == '_';
		if (!valid) character = '_';
	}

	const uint64_t measured_frame_count = cpu_config.fps_measurement_frames *
		uint64_t(Math::max(cpu_config.fps_uniform_quaternion_count, 1));
	const double render_and_contraction_ms = total_frame_time_ms + wide_bvh_contraction_time_ms;
	const double end_to_end_ms = render_and_contraction_ms + gu_sparse_counter_time_ms;
	const double fps_including_contraction = render_and_contraction_ms > 0.0
		? 1000.0 * double(measured_frame_count) / render_and_contraction_ms : 0.0;
	const double end_to_end_fps = end_to_end_ms > 0.0
		? 1000.0 * double(measured_frame_count) / end_to_end_ms : 0.0;
	const uint64_t tile_count = cpu_config.enable_gu_sparse_pixel_sampling
		? uint64_t(Math::divide_round_up(screen_width, cpu_config.gu_sparse_tile_size)) *
			uint64_t(Math::divide_round_up(screen_height, cpu_config.gu_sparse_tile_size))
		: 0ull;

	const std::filesystem::path directory = "statistics/gu_pipeline";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		std::fprintf(stderr, "WARNING: Could not create Gu pipeline statistics directory: %s\n", error.message().c_str());
		return;
	}
	const std::filesystem::path filename = directory / (scene_name + "_exp-" + tag + ".csv");
	const bool write_header = !std::filesystem::exists(filename) || std::filesystem::file_size(filename, error) == 0;
	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, filename.string().c_str(), "ab");
#else
	file = fopen(filename.string().c_str(), "ab");
#endif
	if (!file) {
		std::fprintf(stderr, "WARNING: Could not write Gu pipeline statistics file: %s\n", filename.string().c_str());
		return;
	}
	if (write_header) {
		std::fprintf(file,
			"scene,experiment_tag,method,source_bvh,target_bvh,screen_width,screen_height,counter_frames,tile_size,tiles_per_frame,sparse_spp,sparse_seed,sparse_primary_paths,gu_threshold,counter_time_ms,contraction_upload_time_ms,render_frames,render_time_ms,render_only_fps,fps_including_contraction,end_to_end_fps\n");
	}
	std::fprintf(file,
		"%s,%s,%s,%s,bvh8,%d,%d,%llu,%d,%llu,%d,%u,%llu,%llu,%.6f,%.6f,%llu,%.6f,%.6f,%.6f,%.6f\n",
		scene_name.c_str(), tag.c_str(),
		cpu_config.enable_gu_hybrid_bvh8
			? "hybrid-rdtc-bvh8-sparse"
			: (cpu_config.enable_gu_sparse_pixel_sampling ? "cbtc-rd-sparse" : "cbtc-sa"),
		source_bvh_type == BVHType::SBVH ? "sbvh" : "sah",
		screen_width, screen_height,
		static_cast<unsigned long long>(cpu_config.enable_gu_sparse_pixel_sampling ? cpu_config.counter_collection_frames : 0ull),
		cpu_config.enable_gu_sparse_pixel_sampling ? cpu_config.gu_sparse_tile_size : 0,
		static_cast<unsigned long long>(tile_count),
		cpu_config.enable_gu_sparse_pixel_sampling ? cpu_config.gu_sparse_samples_per_pixel : 0,
		cpu_config.gu_sparse_seed,
		static_cast<unsigned long long>(gu_sparse_primary_path_count),
		static_cast<unsigned long long>(guRDTCThreshold),
		gu_sparse_counter_time_ms, wide_bvh_contraction_time_ms,
		static_cast<unsigned long long>(measured_frame_count), total_frame_time_ms,
		static_cast<double>(experiment_fps), fps_including_contraction, end_to_end_fps);
	std::fclose(file);

	IO::print("Gu pipeline: counter {} ms, contraction/upload {} ms, render {} ms.\n"_sv,
		gu_sparse_counter_time_ms, wide_bvh_contraction_time_ms, total_frame_time_ms);
	IO::print("Gu pipeline FPS: render-only {}, including contraction {}, end-to-end {}.\n"_sv,
		experiment_fps, fps_including_contraction, end_to_end_fps);
	IO::print("Wrote Gu pipeline CSV: {}\n"_sv, filename.string().c_str());
}

void Pathtracer::write_gu_per_frame_pipeline_csv() const {
	if (!cpu_config.enable_gu_per_frame_pipeline || gu_runtime_render_times_ms.empty()) return;
	ASSERT(gu_runtime_sample_times_ms.size() == gu_runtime_render_times_ms.size());
	ASSERT(gu_runtime_contraction_times_ms.size() == gu_runtime_render_times_ms.size());

	std::string scene_name = "scene";
	if (cpu_config.scene_filenames.size() > 0) {
		const std::string candidate = std::filesystem::path(cpu_config.scene_filenames[0].data()).stem().string();
		if (!candidate.empty()) scene_name = candidate;
	}
	std::string tag = cpu_config.experiment_tag.is_empty() ? "untagged" : cpu_config.experiment_tag.c_str();
	for (char & character : tag) {
		const bool valid =
			(character >= 'a' && character <= 'z') ||
			(character >= 'A' && character <= 'Z') ||
			(character >= '0' && character <= '9') || character == '-' || character == '_';
		if (!valid) character = '_';
	}

	const std::filesystem::path directory = "statistics/gu_per_frame";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		std::fprintf(stderr, "WARNING: Could not create Gu per-frame statistics directory: %s\n", error.message().c_str());
		return;
	}
	const std::filesystem::path frame_filename = directory / (scene_name + "_exp-" + tag + "_frames.csv");
	const char * gu_method = cpu_config.enable_gu_hybrid_bvh2
		? "packed-hybrid-rdtc-bvh8-bvh2"
		: (cpu_config.enable_gu_hybrid_bvh8 ? "hybrid-rdtc-bvh8" : "cbtc-rd-full-bvh8");
	FILE * frame_file = nullptr;
#ifdef _WIN32
	fopen_s(&frame_file, frame_filename.string().c_str(), "wb");
#else
	frame_file = fopen(frame_filename.string().c_str(), "wb");
#endif
	if (!frame_file) return;
	std::fprintf(frame_file,
		"scene,experiment_tag,method,frame_index,sample_time_ms,contraction_upload_time_ms,full_render_time_ms,total_time_ms,render_only_fps,end_to_end_fps\n");
	double sample_sum = 0.0;
	double contraction_sum = 0.0;
	double render_sum = 0.0;
	for (size_t frame = 0; frame < gu_runtime_render_times_ms.size(); ++frame) {
		const double sample_ms = gu_runtime_sample_times_ms[frame];
		const double contraction_ms = gu_runtime_contraction_times_ms[frame];
		const double render_ms = gu_runtime_render_times_ms[frame];
		const double total_ms = sample_ms + contraction_ms + render_ms;
		sample_sum += sample_ms;
		contraction_sum += contraction_ms;
		render_sum += render_ms;
		std::fprintf(frame_file, "%s,%s,%s,%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
			scene_name.c_str(), tag.c_str(),
			gu_method,
			static_cast<unsigned long long>(frame),
			sample_ms, contraction_ms, render_ms, total_ms,
			render_ms > 0.0 ? 1000.0 / render_ms : 0.0,
			total_ms > 0.0 ? 1000.0 / total_ms : 0.0);
	}
	std::fclose(frame_file);

	const double frame_count = double(gu_runtime_render_times_ms.size());
	const double total_sum = sample_sum + contraction_sum + render_sum;
	const double render_only_fps = render_sum > 0.0 ? 1000.0 * frame_count / render_sum : 0.0;
	const double end_to_end_fps = total_sum > 0.0 ? 1000.0 * frame_count / total_sum : 0.0;
	const std::filesystem::path summary_filename = directory / (scene_name + "_exp-" + tag + "_summary.csv");
	FILE * summary_file = nullptr;
#ifdef _WIN32
	fopen_s(&summary_file, summary_filename.string().c_str(), "wb");
#else
	summary_file = fopen(summary_filename.string().c_str(), "wb");
#endif
	if (summary_file) {
		std::fprintf(summary_file,
			"scene,experiment_tag,method,frames,avg_sample_time_ms,avg_contraction_upload_time_ms,avg_full_render_time_ms,avg_total_time_ms,render_only_fps,end_to_end_fps\n");
		std::fprintf(summary_file, "%s,%s,%s,%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
			scene_name.c_str(), tag.c_str(),
			gu_method,
			static_cast<unsigned long long>(gu_runtime_render_times_ms.size()),
			sample_sum / frame_count, contraction_sum / frame_count,
			render_sum / frame_count, total_sum / frame_count,
			render_only_fps, end_to_end_fps);
		std::fclose(summary_file);
	}
	IO::print("Gu per-frame pipeline: sample avg {} ms, contraction/upload avg {} ms, full render avg {} ms.\n"_sv,
		sample_sum / frame_count, contraction_sum / frame_count, render_sum / frame_count);
	IO::print("Gu per-frame FPS: render-only {}, end-to-end {} ({} measured frames).\n"_sv,
		render_only_fps, end_to_end_fps, gu_runtime_render_times_ms.size());
	IO::print("Wrote Gu per-frame CSV: {}\n"_sv, summary_filename.string().c_str());
}

void Pathtracer::write_experiment_fps_rotations_csv() const {
	if (cpu_config.fps_uniform_quaternion_count <= 0 || fps_rotation_values.empty()) return;

	std::string scene_name = "scene";
	if (cpu_config.scene_filenames.size() > 0) {
		const std::string candidate = std::filesystem::path(cpu_config.scene_filenames[0].data()).stem().string();
		if (!candidate.empty()) scene_name = candidate;
	}
	std::string tag = cpu_config.experiment_tag.is_empty() ? "untagged" : cpu_config.experiment_tag.c_str();
	for (char & character : tag) {
		const bool valid =
			(character >= 'a' && character <= 'z') ||
			(character >= 'A' && character <= 'Z') ||
			(character >= '0' && character <= '9') || character == '-' || character == '_';
		if (!valid) character = '_';
	}

	const std::filesystem::path directory = "statistics/fps_rotations";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		std::fprintf(stderr, "WARNING: Could not create FPS rotation statistics directory: %s\n", error.message().c_str());
		return;
	}
	const std::filesystem::path filename = directory / (scene_name + "_exp-" + tag + "_rotations.csv");
	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, filename.string().c_str(), "wb");
#else
	file = fopen(filename.string().c_str(), "wb");
#endif
	if (!file) {
		std::fprintf(stderr, "WARNING: Could not write FPS rotation statistics file: %s\n", filename.string().c_str());
		return;
	}

	const bool enclosed_grid = cpu_config.use_enclosed_camera_views && scene.enclosed_camera_views.size() > 0;
	const size_t rotation_count = size_t(cpu_config.fps_uniform_quaternion_count);
	const bool position_window =
		cpu_config.fps_quaternion_distribution == CounterQuaternionDistribution::PATH_CONE_REJECTION ||
		cpu_config.fps_quaternion_distribution == CounterQuaternionDistribution::WORLD_PITCH_REJECTION;
	std::fprintf(file, enclosed_grid
		? "scene,experiment_tag,station_index,rotation_index,qx,qy,qz,qw,frames,total_time_ms,fps\n"
		: "scene,experiment_tag,rotation_index,qx,qy,qz,qw,frames,total_time_ms,fps\n");
	for (size_t i = 0; i < fps_rotation_values.size(); ++i) {
		const size_t station_index = enclosed_grid ? i / rotation_count : 0;
		const size_t rotation_index = enclosed_grid ? i % rotation_count : i;
		const size_t quaternion_index = enclosed_grid && position_window
			? station_index * rotation_count + rotation_index : rotation_index;
		const Quaternion & q = scene.uniform_fps_quaternions[quaternion_index];
		if (enclosed_grid) {
			std::fprintf(file, "%s,%s,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%llu,%.6f,%.6f\n",
				scene_name.c_str(), tag.c_str(), station_index, rotation_index,
				double(q.x), double(q.y), double(q.z), double(q.w),
				static_cast<unsigned long long>(cpu_config.fps_measurement_frames),
				fps_rotation_times_ms[i], double(fps_rotation_values[i]));
		} else {
			std::fprintf(file, "%s,%s,%zu,%.9g,%.9g,%.9g,%.9g,%llu,%.6f,%.6f\n",
				scene_name.c_str(), tag.c_str(), rotation_index,
				double(q.x), double(q.y), double(q.z), double(q.w),
				static_cast<unsigned long long>(cpu_config.fps_measurement_frames),
				fps_rotation_times_ms[i], double(fps_rotation_values[i]));
		}
	}
	std::fclose(file);
	IO::print("Wrote per-rotation FPS CSV: {}\n"_sv, filename.string().c_str());
}

void Pathtracer::write_bounce_ray_counts_csv() const {
	uint64_t ray_counts[MAX_BOUNCES] = { };
	CUDAMemory::memcpy(ray_counts, ptr_bounce_ray_counts, MAX_BOUNCES);

	const char * source_bvh = "unknown";
	switch (source_bvh_type) {
		case BVHType::BVH:  source_bvh = "sah";  break;
		case BVHType::SBVH: source_bvh = "sbvh"; break;
		case BVHType::BVH4: source_bvh = "bvh4"; break;
		case BVHType::BVH8: source_bvh = "bvh8"; break;
	}

	std::string scene_stem = "scene";
	if (cpu_config.scene_filenames.size() > 0) {
		const std::string candidate = std::filesystem::path(cpu_config.scene_filenames[0].data()).stem().string();
		if (!candidate.empty()) scene_stem = candidate;
	}

	const std::filesystem::path directory = "statistics/bounce_rays";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	if (error) {
		std::fprintf(stderr, "WARNING: Could not create bounce-ray statistics directory: %s\n", error.message().c_str());
		return;
	}

	const std::string counter_source = cpu_config.enable_vertex_counter_rays ? "vertex" : "pixel";
	const int rays_per_source = cpu_config.enable_vertex_counter_rays
		? cpu_config.counter_rays_per_vertex
		: cpu_config.rays_per_pixel_per_frame;
	const std::filesystem::path filename = directory /
		(scene_stem + "_bvh2_" + source_bvh + "_b" + std::to_string(cpu_config.counter_collection_bounces) +
			"_" + counter_source + "_rps" + std::to_string(rays_per_source) +
			(cpu_config.enable_vertex_counter_rays && cpu_config.vertex_counter_area_weight > 0.0f
				? "_area" + std::to_string(cpu_config.vertex_counter_area_weight) : "") + ".csv");
	FILE * file = nullptr;
#ifdef _WIN32
	fopen_s(&file, filename.string().c_str(), "wb");
#else
	file = fopen(filename.string().c_str(), "wb");
#endif
	if (!file) {
		std::fprintf(stderr, "WARNING: Could not write bounce-ray statistics file: %s\n", filename.string().c_str());
		return;
	}

	uint64_t total = 0;
	for (int bounce = 0; bounce < gpu_config.num_bounces; bounce++) total += ray_counts[bounce];
	const uint64_t primary = ray_counts[0];
	std::fprintf(file, "scene,source_bvh,collection_bounces,counter_frames,counter_source,rays_per_source,bounce,path_rays,relative_to_primary,relative_to_total\n");
	for (int bounce = 0; bounce < gpu_config.num_bounces; bounce++) {
		const double relative_to_primary = primary != 0 ? double(ray_counts[bounce]) / double(primary) : 0.0;
		const double relative_to_total = total != 0 ? double(ray_counts[bounce]) / double(total) : 0.0;
		std::fprintf(file, "%s,%s,%d,%llu,%s,%d,%d,%llu,%.9f,%.9f\n",
			scene_stem.c_str(), source_bvh, cpu_config.counter_collection_bounces,
			static_cast<unsigned long long>(cpu_config.counter_collection_frames),
			counter_source.c_str(), rays_per_source, bounce,
			static_cast<unsigned long long>(ray_counts[bounce]), relative_to_primary, relative_to_total);
	}
	std::fclose(file);
	IO::print("Wrote bounce-ray-count CSV: {}\n"_sv, filename.string().c_str());
}

void Pathtracer::init_vertex_counter_seeds() {
	auto global_vertex_counter_seeds = cuda_module.get_global("vertex_counter_seeds");
	global_vertex_counter_seeds.set_value(CUDAMemory::Ptr<VertexCounterSeed> { });
	vertex_counter_seed_count = 0;

	if (!cpu_config.enable_vertex_counter_rays) return;

	struct VertexKey {
		uint32_t bits[6];
		bool operator==(const VertexKey & other) const {
			return memcmp(bits, other.bits, sizeof(bits)) == 0;
		}
	};
	struct VertexKeyHash {
		size_t operator()(const VertexKey & key) const {
			size_t hash = size_t(1469598103934665603ull);
			for (uint32_t bits : key.bits) {
				hash ^= size_t(bits);
				hash *= size_t(1099511628211ull);
			}
			return hash;
		}
	};
	struct LocalVertex {
		Vector3 position;
		Vector3 normal;
	};
	struct MeshVertexData {
		std::vector<LocalVertex> vertices;
		std::vector<std::array<uint32_t, 3>> triangle_vertex_indices;
	};

	std::vector<MeshVertexData> mesh_vertex_data(scene.asset_manager.mesh_datas.size());
	for (size_t mesh_data_index = 0; mesh_data_index < scene.asset_manager.mesh_datas.size(); ++mesh_data_index) {
		const MeshData & mesh_data = scene.asset_manager.mesh_datas[mesh_data_index];
		auto & data = mesh_vertex_data[mesh_data_index];
		auto & vertices = data.vertices;
		std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vertex_indices;
		vertex_indices.reserve(mesh_data.triangles.size() * 3);
		vertices.reserve(mesh_data.triangles.size() * 3);
		data.triangle_vertex_indices.reserve(mesh_data.triangles.size());

		for (const Triangle & triangle : mesh_data.triangles) {
			const Vector3 positions[3] = { triangle.position_0, triangle.position_1, triangle.position_2 };
			const Vector3 normals[3] = { triangle.normal_0, triangle.normal_1, triangle.normal_2 };
			std::array<uint32_t, 3> triangle_indices = { };
			for (int corner = 0; corner < 3; ++corner) {
				VertexKey key = { };
				memcpy(&key.bits[0], &positions[corner].x, sizeof(float));
				memcpy(&key.bits[1], &positions[corner].y, sizeof(float));
				memcpy(&key.bits[2], &positions[corner].z, sizeof(float));
				memcpy(&key.bits[3], &normals[corner].x, sizeof(float));
				memcpy(&key.bits[4], &normals[corner].y, sizeof(float));
				memcpy(&key.bits[5], &normals[corner].z, sizeof(float));
				auto found = vertex_indices.find(key);
				if (found == vertex_indices.end()) {
					const uint32_t index = static_cast<uint32_t>(vertices.size());
					vertex_indices.emplace(key, index);
					vertices.push_back({ positions[corner], normals[corner] });
					triangle_indices[size_t(corner)] = index;
				} else {
					triangle_indices[size_t(corner)] = found->second;
				}
			}
			data.triangle_vertex_indices.push_back(triangle_indices);
		}
	}

	std::vector<VertexCounterSeed> seeds;
	std::vector<double> representative_areas;
	for (const Mesh & mesh : scene.meshes) {
		const size_t mesh_data_index = size_t(mesh.mesh_data_handle.handle);
		const MeshData & source_mesh = scene.asset_manager.mesh_datas[mesh_data_index];
		const MeshVertexData & data = mesh_vertex_data[mesh_data_index];
		const auto & vertices = data.vertices;
		std::vector<double> vertex_areas(vertices.size(), 0.0);
		for (size_t triangle_index = 0; triangle_index < source_mesh.triangles.size(); ++triangle_index) {
			const Triangle & triangle = source_mesh.triangles[triangle_index];
			const Vector3 p0 = Matrix4::transform_position(mesh.transform, triangle.position_0);
			const Vector3 p1 = Matrix4::transform_position(mesh.transform, triangle.position_1);
			const Vector3 p2 = Matrix4::transform_position(mesh.transform, triangle.position_2);
			const double area = 0.5 * double(Vector3::length(Vector3::cross(p1 - p0, p2 - p0)));
			if (!std::isfinite(area) || area <= 0.0) continue;
			const double corner_area = area / 3.0;
			const std::array<uint32_t, 3> & indices = data.triangle_vertex_indices[triangle_index];
			for (uint32_t index : indices) vertex_areas[index] += corner_area;
		}

		seeds.reserve(seeds.size() + vertices.size());
		representative_areas.reserve(representative_areas.size() + vertices.size());
		for (size_t vertex_index = 0; vertex_index < vertices.size(); ++vertex_index) {
			const LocalVertex & vertex = vertices[vertex_index];
			Vector3 position = Matrix4::transform_position(mesh.transform, vertex.position);
			Vector3 normal = Matrix4::transform_direction(mesh.transform, vertex.normal);
			const float normal_length_squared = Vector3::length_squared(normal);
			if (normal_length_squared <= 0.0f) continue;
			normal /= sqrtf(normal_length_squared);
			seeds.push_back({
				{ position.x, position.y, position.z },
				{ normal.x, normal.y, normal.z }
			});
			representative_areas.push_back(vertex_areas[vertex_index]);
		}
	}

	if (seeds.empty()) {
		IO::print("WARNING: Vertex counter-ray mode found no usable scene vertices.\n"_sv);
		return;
	}
	ASSERT(seeds.size() == representative_areas.size());

	const size_t uniform_seed_count = seeds.size();
	const float area_weight = cpu_config.vertex_counter_area_weight;
	double total_representative_area = 0.0;
	for (double area : representative_areas) total_representative_area += area;
	if (area_weight > 0.0f && total_representative_area > 0.0 && std::isfinite(total_representative_area)) {
		// Deterministic systematic resampling preserves the historical seed count,
		// hence exactly the same total initial-ray budget. Repeated selected seeds
		// still receive independent directions because their path indices differ.
		std::vector<VertexCounterSeed> resampled_seeds;
		resampled_seeds.reserve(uniform_seed_count);
		std::vector<uint8_t> selected(uniform_seed_count, uint8_t(0));
		const double alpha = double(area_weight);
		const double uniform_probability = (1.0 - alpha) / double(uniform_seed_count);
		auto probability = [&](size_t index) {
			return uniform_probability + alpha * representative_areas[index] / total_representative_area;
		};

		size_t source_index = 0;
		double cumulative_probability = probability(0);
		for (size_t output_index = 0; output_index < uniform_seed_count; ++output_index) {
			const double target = (double(output_index) + 0.5) / double(uniform_seed_count);
			while (target > cumulative_probability && source_index + 1 < uniform_seed_count) {
				++source_index;
				cumulative_probability += probability(source_index);
			}
			resampled_seeds.push_back(seeds[source_index]);
			selected[source_index] = uint8_t(1);
		}

		size_t selected_unique_count = 0;
		for (uint8_t was_selected : selected) selected_unique_count += was_selected != 0;
		seeds.swap(resampled_seeds);
		IO::print("Area-weighted vertex seeds: alpha {}, {} selected unique seeds from {} candidates; total representative area {}.\n"_sv,
			area_weight, selected_unique_count, uniform_seed_count, float(total_representative_area));
	} else if (area_weight > 0.0f) {
		IO::print("WARNING: Vertex representative area is zero or invalid; preserving uniform vertex sampling.\n"_sv);
	}

	ptr_vertex_counter_seeds = CUDAMemory::malloc(seeds.data(), seeds.size());
	vertex_counter_seed_count = seeds.size();
	global_vertex_counter_seeds.set_value(ptr_vertex_counter_seeds);
	IO::print("Vertex counter-ray seeds: {} entries from {} unique position/normal pairs across scene instances ({} rays per entry, area alpha {}).\n"_sv,
		vertex_counter_seed_count, uniform_seed_count, cpu_config.counter_rays_per_vertex, area_weight);
	IO::print("Vertex counter shadow NEE: {} ({} counter storage).\n"_sv,
		(cpu_config.enable_vertex_counter_shadow_nee || cpu_config.separate_primary_shadow_counters) ? "enabled" : "disabled",
		cpu_config.separate_primary_shadow_counters ? "separate primary/shadow" : "unified");
}

void Pathtracer::init_quaternion_counter_directions() {
	auto global_quaternion_counter_directions = cuda_module.get_global("quaternion_counter_directions");
	global_quaternion_counter_directions.set_value(CUDAMemory::Ptr<QuaternionCounterDirection> { });
	quaternion_counter_direction_count = 0;

	if (!cpu_config.counter_quaternion_single_ray ||
		cpu_config.counter_quaternions_per_position <= 0) return;

	const uint64_t quaternion_count = uint64_t(cpu_config.counter_quaternions_per_position);
	// Reuse Scene's fixed-seed quaternion sequence so the batched single-ray
	// mode samples exactly the same global rotations as the camera mode.
	if (!scene.set_uniform_quaternion_counter_sample(
		0, cpu_config.counter_collection_frames, quaternion_count,
		cpu_config.counter_quaternion_distribution,
		cpu_config.counter_quaternion_horizon_power,
		cpu_config.counter_quaternion_horizon_mix,
		cpu_config.counter_quaternion_roll_mode,
		cpu_config.counter_single_ray_valid_yaw_degrees,
		cpu_config.counter_single_ray_valid_pitch_degrees,
		cpu_config.use_enclosed_camera_views)) {
		IO::print("WARNING: Could not prepare quaternion counter directions.\n"_sv);
		return;
	}

	const bool position_window =
		cpu_config.counter_quaternion_distribution == CounterQuaternionDistribution::PATH_CONE_REJECTION ||
		cpu_config.counter_quaternion_distribution == CounterQuaternionDistribution::WORLD_PITCH_REJECTION;
	const uint64_t source_position_count = cpu_config.use_enclosed_camera_views
		? uint64_t(scene.enclosed_camera_views.size()) : cpu_config.counter_collection_frames;
	const uint64_t stored_direction_count = quaternion_count *
		(position_window ? cpu_config.counter_collection_frames : 1ull);
	std::vector<QuaternionCounterDirection> directions;
	directions.reserve(size_t(stored_direction_count));
	for (uint64_t position_index = 0; position_index < (position_window ? cpu_config.counter_collection_frames : 1ull); ++position_index) {
		const uint64_t source_position_index = cpu_config.use_enclosed_camera_views
			? position_index % source_position_count : position_index;
		for (uint64_t quaternion_index = 0; quaternion_index < quaternion_count; ++quaternion_index) {
			const uint64_t stored_index = position_window
				? source_position_index * quaternion_count + quaternion_index : quaternion_index;
			const Vector3 direction = Vector3::normalize(
				scene.uniform_counter_quaternions[stored_index] * Vector3(0.0f, 0.0f, -1.0f));
			directions.push_back({ float3 { direction.x, direction.y, direction.z } });
		}
	}

	ptr_quaternion_counter_directions = CUDAMemory::malloc(directions.data(), directions.size());
	quaternion_counter_direction_count = size_t(quaternion_count);
	global_quaternion_counter_directions.set_value(ptr_quaternion_counter_directions);
	IO::print("Quaternion single-ray counter directions: {} directions per position, {} stored entries, batched per path position.\n"_sv,
		quaternion_counter_direction_count, directions.size());
}

void Pathtracer::cuda_init(unsigned frame_buffer_handle, int screen_width, int screen_height) {
	init_module();
	init_globals();
	global_counter_only_mode = cuda_module.get_global("counter_only_mode");
	global_counter_only_mode.set_value(false);
	global_vertex_counter_shadow_nee = cuda_module.get_global("vertex_counter_shadow_nee");
	global_vertex_counter_shadow_nee.set_value(
		cpu_config.enable_vertex_counter_shadow_nee || cpu_config.separate_primary_shadow_counters);
	global_quaternion_counter_batched_mode = cuda_module.get_global("quaternion_counter_batched_mode");
	global_quaternion_counter_batched_mode.set_value(false);

	pinned_buffer_sizes = CUDAMemory::malloc_pinned<BufferSizes>();
	pinned_buffer_sizes->reset(BATCH_SIZE);

	global_buffer_sizes = cuda_module.get_global("buffer_sizes");
	global_buffer_sizes.set_value(*pinned_buffer_sizes);
	if (cpu_config.enable_bounce_ray_count_dump) {
		ptr_bounce_ray_counts = CUDAMemory::malloc<uint64_t>(MAX_BOUNCES);
		CUDAMemory::memset_async(ptr_bounce_ray_counts, 0, MAX_BOUNCES, memory_stream);
		cuda_module.get_global("bounce_ray_counts").set_value(ptr_bounce_ray_counts);
	} else {
		cuda_module.get_global("bounce_ray_counts").set_value(CUDAMemory::Ptr<uint64_t> { });
	}

	resize_init(frame_buffer_handle, screen_width, screen_height);

	init_materials();
	init_geometry();
	init_vertex_counter_seeds();
	init_quaternion_counter_directions();
	init_sky();
	init_rng();
	init_events();
	init_luts();

	ray_buffer_trace_0.init(BATCH_SIZE);
	ray_buffer_trace_1.init(BATCH_SIZE);
	cuda_module.get_global("ray_buffer_trace_0").set_value(ray_buffer_trace_0);
	cuda_module.get_global("ray_buffer_trace_1").set_value(ray_buffer_trace_1);

	global_ray_buffer_shadow = cuda_module.get_global("ray_buffer_shadow");

	global_svgf_data = cuda_module.get_global("svgf_data");

	global_lights_total_weight = cuda_module.get_global("lights_total_weight");
	global_lights_total_weight.set_value(0.0f);
	global_punctual_lights = cuda_module.get_global("punctual_lights");
	global_punctual_light_count = cuda_module.get_global("punctual_light_count");
	global_directional_lights = cuda_module.get_global("directional_lights");
	global_directional_light_count = cuda_module.get_global("directional_light_count");
	upload_punctual_lights();
	upload_directional_lights();

	Integrator::cuda_init(frame_buffer_handle, screen_width, screen_height);
}

void Pathtracer::cuda_free() {
	Integrator::cuda_free();

	free_luts();
	free_materials();
	free_geometry();
	free_sky();
	free_rng();

	CUDAMemory::free_pinned(pinned_buffer_sizes);
	if (ptr_bounce_ray_counts.ptr) CUDAMemory::free(ptr_bounce_ray_counts);
	if (ptr_vertex_counter_seeds.ptr) CUDAMemory::free(ptr_vertex_counter_seeds);
	if (ptr_quaternion_counter_directions.ptr) CUDAMemory::free(ptr_quaternion_counter_directions);

	if (ptr_light_triangle_indices.ptr) CUDAMemory::free(ptr_light_triangle_indices);
	if (ptr_light_triangle_cumulative_probability.ptr) CUDAMemory::free(ptr_light_triangle_cumulative_probability);
	if (ptr_light_triangle_mesh_indices.ptr) CUDAMemory::free(ptr_light_triangle_mesh_indices);
	if (ptr_punctual_lights.ptr) CUDAMemory::free(ptr_punctual_lights);
	if (ptr_directional_lights.ptr) CUDAMemory::free(ptr_directional_lights);
	if (ray_buffer_shadow.max_distance.ptr) ray_buffer_shadow.free();

	ray_buffer_trace_0.free();
	ray_buffer_trace_1.free();

	for (size_t i = 0; i < material_ray_buffers.size(); i++) {
		material_ray_buffers[i].free();
	}
	material_ray_buffers.clear();

	CUDAMemory::free(ptr_material_ray_buffers);
}

void Pathtracer::upload_punctual_lights() {
	if (ptr_punctual_lights.ptr) CUDAMemory::free(ptr_punctual_lights);

	if (scene.punctual_lights.size() == 0) {
		global_punctual_lights.set_value(CUDAMemory::Ptr<CUDAPunctualLight> { });
		global_punctual_light_count.set_value(0);
		return;
	}

	Array<CUDAPunctualLight> cuda_lights(scene.punctual_lights.size());
	for (size_t i = 0; i < scene.punctual_lights.size(); ++i) {
		const PunctualLight & light = scene.punctual_lights[i];
		cuda_lights[i].position_and_range = Vector4(light.position.x, light.position.y, light.position.z, light.range);
		cuda_lights[i].color_and_intensity = Vector4(light.color.x, light.color.y, light.color.z, light.intensity);
		cuda_lights[i].sg_pika_parameters = Vector4(light.use_sg_pika_attenuation ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
	}

	ptr_punctual_lights = CUDAMemory::malloc(cuda_lights);
	global_punctual_lights.set_value(ptr_punctual_lights);
	global_punctual_light_count.set_value(int(scene.punctual_lights.size()));
}

void Pathtracer::upload_directional_lights() {
	if (ptr_directional_lights.ptr) CUDAMemory::free(ptr_directional_lights);

	if (scene.directional_lights.size() == 0) {
		global_directional_lights.set_value(CUDAMemory::Ptr<CUDADirectionalLight> { });
		global_directional_light_count.set_value(0);
		return;
	}

	Array<CUDADirectionalLight> cuda_lights(scene.directional_lights.size());
	for (size_t i = 0; i < scene.directional_lights.size(); ++i) {
		const DirectionalLight & light = scene.directional_lights[i];
		cuda_lights[i].direction = Vector4(light.direction.x, light.direction.y, light.direction.z, 0.0f);
		cuda_lights[i].color_and_intensity = Vector4(light.color.x, light.color.y, light.color.z, light.intensity);
	}

	ptr_directional_lights = CUDAMemory::malloc(cuda_lights);
	global_directional_lights.set_value(ptr_directional_lights);
	global_directional_light_count.set_value(int(scene.directional_lights.size()));
}

void Pathtracer::init_module() {
	cuda_module.init("Pathtracer"_sv, "Src/CUDA/Pathtracer.cu"_sv, CUDAContext::compute_capability, MAX_REGISTERS);

	kernel_integrate_dielectric.init(&cuda_module, "kernel_integrate_dielectric");
	kernel_integrate_conductor .init(&cuda_module, "kernel_integrate_conductor");
	kernel_average_dielectric  .init(&cuda_module, "kernel_average_dielectric");
	kernel_average_conductor   .init(&cuda_module, "kernel_average_conductor");
	kernel_generate            .init(&cuda_module, "kernel_generate");
	kernel_generate_gu_sparse_pixel.init(&cuda_module, "kernel_generate_gu_sparse_pixel");
	kernel_generate_vertex_counter.init(&cuda_module, "kernel_generate_vertex_counter");
	kernel_generate_quaternion_counter.init(&cuda_module, "kernel_generate_quaternion_counter");
	kernel_trace_bvh2          .init(&cuda_module, "kernel_trace_bvh2");
	kernel_trace_bvh4          .init(&cuda_module, "kernel_trace_bvh4");
	kernel_trace_bvh8          .init(&cuda_module, "kernel_trace_bvh8");
	kernel_trace_gu_hybrid     .init(&cuda_module, "kernel_trace_gu_hybrid");
	kernel_sort                .init(&cuda_module, "kernel_sort");
	kernel_material_diffuse    .init(&cuda_module, "kernel_material_diffuse");
	kernel_material_plastic    .init(&cuda_module, "kernel_material_plastic");
	kernel_material_pbr_metallic_roughness.init(&cuda_module, "kernel_material_pbr_metallic_roughness");
	kernel_material_dielectric .init(&cuda_module, "kernel_material_dielectric");
	kernel_material_conductor  .init(&cuda_module, "kernel_material_conductor");
	kernel_trace_shadow_bvh2   .init(&cuda_module, "kernel_trace_shadow_bvh2");
	kernel_trace_shadow_bvh4   .init(&cuda_module, "kernel_trace_shadow_bvh4");
	kernel_trace_shadow_bvh8   .init(&cuda_module, "kernel_trace_shadow_bvh8");
	kernel_trace_shadow_gu_hybrid.init(&cuda_module, "kernel_trace_shadow_gu_hybrid");
	kernel_svgf_reproject      .init(&cuda_module, "kernel_svgf_reproject");
	kernel_svgf_variance       .init(&cuda_module, "kernel_svgf_variance");
	kernel_svgf_atrous         .init(&cuda_module, "kernel_svgf_atrous");
	kernel_svgf_finalize       .init(&cuda_module, "kernel_svgf_finalize");
	kernel_taa                 .init(&cuda_module, "kernel_taa");
	kernel_taa_finalize        .init(&cuda_module, "kernel_taa_finalize");
	kernel_accumulate          .init(&cuda_module, "kernel_accumulate");

	switch (cpu_config.bvh_type) {
		case BVHType::BVH:
		case BVHType::SBVH: kernel_trace = &kernel_trace_bvh2; kernel_trace_shadow = &kernel_trace_shadow_bvh2; break;
		case BVHType::BVH4: kernel_trace = &kernel_trace_bvh4; kernel_trace_shadow = &kernel_trace_shadow_bvh4; break;
		case BVHType::BVH8: kernel_trace = &kernel_trace_bvh8; kernel_trace_shadow = &kernel_trace_shadow_bvh8; break;
		default: ASSERT_UNREACHABLE();
	}

	// Set Block dimensions for all Kernels
	kernel_integrate_dielectric.set_block_dim(256, 1, 1);
	kernel_integrate_conductor .set_block_dim(256, 1, 1);
	kernel_average_dielectric  .set_block_dim(256, 1, 1);
	kernel_average_conductor   .set_block_dim(256, 1, 1);
	kernel_generate            .set_block_dim(256, 1, 1);
	kernel_generate_gu_sparse_pixel.set_block_dim(256, 1, 1);
	kernel_generate_vertex_counter.set_block_dim(256, 1, 1);
	kernel_generate_quaternion_counter.set_block_dim(256, 1, 1);
	kernel_sort                .set_block_dim(256, 1, 1);
	kernel_material_diffuse    .set_block_dim(256, 1, 1);
	kernel_material_plastic    .set_block_dim(256, 1, 1);
	kernel_material_pbr_metallic_roughness.set_block_dim(256, 1, 1);
	kernel_material_dielectric .set_block_dim(256, 1, 1);
	kernel_material_conductor  .set_block_dim(256, 1, 1);

	kernel_svgf_reproject.occupancy_max_block_size_2d();
	kernel_svgf_variance .occupancy_max_block_size_2d();
	kernel_svgf_atrous   .occupancy_max_block_size_2d();
	kernel_svgf_finalize .occupancy_max_block_size_2d();
	kernel_taa           .occupancy_max_block_size_2d();
	kernel_taa_finalize  .occupancy_max_block_size_2d();
	kernel_accumulate    .occupancy_max_block_size_2d();

	// BVH8 uses a stack of int2's (8 bytes)
	// Other BVH's use a stack of ints (4 bytes)
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_bvh2);
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_bvh4);
	kernel_trace_calc_grid_and_block_size<8>(kernel_trace_bvh8);
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_gu_hybrid);
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_shadow_bvh2);
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_shadow_bvh4);
	kernel_trace_calc_grid_and_block_size<8>(kernel_trace_shadow_bvh8);
	kernel_trace_calc_grid_and_block_size<4>(kernel_trace_shadow_gu_hybrid);

	kernel_integrate_dielectric.set_grid_dim(Math::divide_round_up(LUT_DIELECTRIC_DIM_IOR * LUT_DIELECTRIC_DIM_ROUGHNESS * LUT_DIELECTRIC_DIM_COS_THETA, kernel_integrate_dielectric.block_dim_x), 1, 1);
	kernel_average_dielectric  .set_grid_dim(Math::divide_round_up(LUT_DIELECTRIC_DIM_IOR * LUT_DIELECTRIC_DIM_ROUGHNESS,                                kernel_average_dielectric  .block_dim_x), 1, 1);

	kernel_integrate_conductor.set_grid_dim(Math::divide_round_up(LUT_CONDUCTOR_DIM_ROUGHNESS * LUT_CONDUCTOR_DIM_COS_THETA, kernel_integrate_conductor.block_dim_x), 1, 1);
	kernel_average_conductor  .set_grid_dim(Math::divide_round_up(LUT_CONDUCTOR_DIM_ROUGHNESS,                               kernel_average_conductor  .block_dim_x), 1, 1);
}

void Pathtracer::init_events() {
	int display_order = 0;
	event_desc_primary = { display_order++, "Primary"_sv, "Primary"_sv };

	for (int i = 0; i < MAX_BOUNCES; i++) {
		String category = Format().format("Bounce {}"_sv, i);

		event_desc_trace              [i] = CUDAEvent::Desc { display_order, category, "Trace"_sv };
		event_desc_sort               [i] = CUDAEvent::Desc { display_order, category, "Sort"_sv };
		event_desc_material_diffuse   [i] = CUDAEvent::Desc { display_order, category, "Diffuse"_sv };
		event_desc_material_plastic   [i] = CUDAEvent::Desc { display_order, category, "Plastic"_sv };
		event_desc_material_dielectric[i] = CUDAEvent::Desc { display_order, category, "Dielectric"_sv };
		event_desc_material_conductor [i] = CUDAEvent::Desc { display_order, category, "Conductor"_sv };
		event_desc_shadow_trace       [i] = CUDAEvent::Desc { display_order, category, "Shadow"_sv };

		display_order++;
	}

	event_desc_svgf_reproject = CUDAEvent::Desc { display_order, "SVGF"_sv, "Reproject"_sv };
	event_desc_svgf_variance  = CUDAEvent::Desc { display_order, "SVGF"_sv, "Variance"_sv };

	for (int i = 0; i < MAX_ATROUS_ITERATIONS; i++) {
		event_desc_svgf_atrous[i] = CUDAEvent::Desc { display_order, "SVGF"_sv, Format().format("A Trous {}"_sv, i) };
	}
	event_desc_svgf_finalize = CUDAEvent::Desc { display_order++, "SVGF"_sv, "Finalize"_sv };

	event_desc_taa         = CUDAEvent::Desc { display_order, "Post"_sv, "TAA"_sv };
	event_desc_reconstruct = CUDAEvent::Desc { display_order, "Post"_sv, "Reconstruct"_sv };
	event_desc_accumulate  = CUDAEvent::Desc { display_order, "Post"_sv, "Accumulate"_sv };

	event_desc_end = CUDAEvent::Desc { ++display_order, "END"_sv, "END"_sv };
}

#include "Core/Timer.h"

void Pathtracer::init_luts() {
	struct KullaContyLUT {
		CUarray lut_directional_albedo;
		CUarray lut_albedo;
	};

	auto create_lut_dielectric = [this](bool entering_material) -> KullaContyLUT {
		CUarray array_lut_directional_albedo = CUDAMemory::create_array(LUT_DIELECTRIC_DIM_IOR, LUT_DIELECTRIC_DIM_ROUGHNESS, LUT_DIELECTRIC_DIM_COS_THETA, 1, CUarray_format::CU_AD_FORMAT_FLOAT);
		CUarray array_lut_albedo             = CUDAMemory::create_array(LUT_DIELECTRIC_DIM_IOR, LUT_DIELECTRIC_DIM_ROUGHNESS,                               1, CUarray_format::CU_AD_FORMAT_FLOAT);

		CUsurfObject surf_lut_directional_albedo = CUDAMemory::create_surface(array_lut_directional_albedo);
		CUsurfObject surf_lut_albedo             = CUDAMemory::create_surface(array_lut_albedo);

		kernel_integrate_dielectric.execute(entering_material, surf_lut_directional_albedo);
		kernel_average_dielectric  .execute(surf_lut_directional_albedo, surf_lut_albedo);

		CUDAMemory::free_surface(surf_lut_directional_albedo);
		CUDAMemory::free_surface(surf_lut_albedo);

		return KullaContyLUT { array_lut_directional_albedo, array_lut_albedo };
	};
	KullaContyLUT lut_dielectric_enter = create_lut_dielectric(true);
	KullaContyLUT lut_dielectric_leave = create_lut_dielectric(false);

	lut_dielectric_directional_albedo_enter.init(lut_dielectric_enter.lut_directional_albedo);
	lut_dielectric_directional_albedo_leave.init(lut_dielectric_leave.lut_directional_albedo);
	lut_dielectric_albedo_enter            .init(lut_dielectric_enter.lut_albedo);
	lut_dielectric_albedo_leave            .init(lut_dielectric_leave.lut_albedo);

	cuda_module.get_global("lut_dielectric_directional_albedo_enter").set_value(lut_dielectric_directional_albedo_enter.texture);
	cuda_module.get_global("lut_dielectric_directional_albedo_leave").set_value(lut_dielectric_directional_albedo_leave.texture);
	cuda_module.get_global("lut_dielectric_albedo_enter")            .set_value(lut_dielectric_albedo_enter.texture);
	cuda_module.get_global("lut_dielectric_albedo_leave")            .set_value(lut_dielectric_albedo_leave.texture);

	auto create_lut_conductor = [this]() -> KullaContyLUT {
		CUarray array_lut_directional_albedo = CUDAMemory::create_array(LUT_CONDUCTOR_DIM_ROUGHNESS, LUT_CONDUCTOR_DIM_COS_THETA, 1, CUarray_format::CU_AD_FORMAT_FLOAT);
		CUarray array_lut_albedo             = CUDAMemory::create_array(LUT_CONDUCTOR_DIM_ROUGHNESS, 1,                           1, CUarray_format::CU_AD_FORMAT_FLOAT);

		CUDAMemory::Ptr<float> ptr_lut_directional_albedo = CUDAMemory::malloc<float>(LUT_CONDUCTOR_DIM_ROUGHNESS * LUT_CONDUCTOR_DIM_COS_THETA);
		CUDAMemory::Ptr<float> ptr_lut_albedo             = CUDAMemory::malloc<float>(LUT_CONDUCTOR_DIM_ROUGHNESS);

		kernel_integrate_conductor.execute(ptr_lut_directional_albedo);

		CUDACALL(cuStreamSynchronize(nullptr));

		kernel_average_conductor  .execute(ptr_lut_directional_albedo, ptr_lut_albedo);
		CUDACALL(cuStreamSynchronize(nullptr));

		CUDAMemory::copy_array(array_lut_directional_albedo, LUT_CONDUCTOR_DIM_ROUGHNESS * sizeof(float), LUT_CONDUCTOR_DIM_COS_THETA, ptr_lut_directional_albedo.ptr);
		CUDAMemory::copy_array(array_lut_albedo,             LUT_CONDUCTOR_DIM_ROUGHNESS * sizeof(float), 1,                           ptr_lut_albedo.ptr);

		CUDAMemory::free(ptr_lut_directional_albedo);
		CUDAMemory::free(ptr_lut_albedo);

		return KullaContyLUT { array_lut_directional_albedo, array_lut_albedo };
	};
	KullaContyLUT lut_conductor = create_lut_conductor();

	lut_conductor_directional_albedo.init(lut_conductor.lut_directional_albedo);
	lut_conductor_albedo            .init(lut_conductor.lut_albedo);

	cuda_module.get_global("lut_conductor_directional_albedo").set_value(lut_conductor_directional_albedo.texture);
	cuda_module.get_global("lut_conductor_albedo")            .set_value(lut_conductor_albedo.texture);
}

void Pathtracer::free_luts() {
	lut_dielectric_directional_albedo_enter.free();
	lut_dielectric_directional_albedo_leave.free();
	lut_dielectric_albedo_enter            .free();
	lut_dielectric_albedo_leave            .free();
	lut_conductor_directional_albedo.free();
}

void Pathtracer::resize_init(unsigned frame_buffer_handle, int width, int height) {
	screen_width  = width;
	screen_height = height;
	screen_pitch  = Math::round_up(width, WARP_SIZE);

	pixel_count = width * height;

	cuda_module.get_global("screen_width") .set_value(screen_width);
	cuda_module.get_global("screen_pitch") .set_value(screen_pitch);
	cuda_module.get_global("screen_height").set_value(screen_height);

	// Create Frame Buffers
	init_aovs();
	aov_enable(AOVType::RADIANCE);

	// Set Accumulator to a CUDA resource mapping of the GL frame buffer texture
	resource_accumulator = CUDAMemory::resource_register(frame_buffer_handle, CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST);
	surf_accumulator     = CUDAMemory::create_surface(CUDAMemory::resource_get_array(resource_accumulator));
	cuda_module.get_global("accumulator").set_value(surf_accumulator);

	// Set Grid dimensions for screen size dependent Kernels
	kernel_svgf_reproject.set_grid_dim(screen_pitch / kernel_svgf_reproject.block_dim_x, Math::divide_round_up(height, kernel_svgf_reproject.block_dim_y), 1);
	kernel_svgf_variance .set_grid_dim(screen_pitch / kernel_svgf_variance .block_dim_x, Math::divide_round_up(height, kernel_svgf_variance .block_dim_y), 1);
	kernel_svgf_atrous   .set_grid_dim(screen_pitch / kernel_svgf_atrous   .block_dim_x, Math::divide_round_up(height, kernel_svgf_atrous   .block_dim_y), 1);
	kernel_svgf_finalize .set_grid_dim(screen_pitch / kernel_svgf_finalize .block_dim_x, Math::divide_round_up(height, kernel_svgf_finalize .block_dim_y), 1);
	kernel_taa           .set_grid_dim(screen_pitch / kernel_taa           .block_dim_x, Math::divide_round_up(height, kernel_taa           .block_dim_y), 1);
	kernel_taa_finalize  .set_grid_dim(screen_pitch / kernel_taa_finalize  .block_dim_x, Math::divide_round_up(height, kernel_taa_finalize  .block_dim_y), 1);
	kernel_accumulate    .set_grid_dim(screen_pitch / kernel_accumulate    .block_dim_x, Math::divide_round_up(height, kernel_accumulate    .block_dim_y), 1);

	kernel_generate           .set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_generate           .block_dim_x), 1, 1);
	kernel_generate_gu_sparse_pixel.set_grid_dim(1, 1, 1);
	kernel_generate_vertex_counter.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_generate_vertex_counter.block_dim_x), 1, 1);
	kernel_generate_quaternion_counter.set_grid_dim(1, 1, 1);
	kernel_sort               .set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_sort               .block_dim_x), 1, 1);
	kernel_material_diffuse   .set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_diffuse   .block_dim_x), 1, 1);
	kernel_material_plastic   .set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_plastic   .block_dim_x), 1, 1);
	kernel_material_pbr_metallic_roughness.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_pbr_metallic_roughness.block_dim_x), 1, 1);
	kernel_material_dielectric.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_dielectric.block_dim_x), 1, 1);
	kernel_material_conductor .set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_conductor .block_dim_x), 1, 1);

	scene.camera.resize(width, height);
	invalidated_camera = true;

	// Reset buffer sizes to default for next frame
	pinned_buffer_sizes->reset(Math::min(BATCH_SIZE, pixel_count));
	global_buffer_sizes.set_value(*pinned_buffer_sizes);

	sample_index = 0;

	if (gpu_config.enable_svgf) svgf_init();
}

void Pathtracer::resize_free() {
	CUDACALL(cuStreamSynchronize(memory_stream));

	free_aovs();

	CUDAMemory::resource_unregister(resource_accumulator);
	CUDAMemory::free_surface(surf_accumulator);

	if (gpu_config.enable_svgf) {
		svgf_free();
	}
}

void Pathtracer::svgf_init() {
	// GBuffers
	array_gbuffer_normal_and_depth        = CUDAMemory::create_array(screen_pitch, screen_height, 4, CU_AD_FORMAT_FLOAT);
	array_gbuffer_mesh_id_and_triangle_id = CUDAMemory::create_array(screen_pitch, screen_height, 2, CU_AD_FORMAT_SIGNED_INT32);
	array_gbuffer_screen_position_prev    = CUDAMemory::create_array(screen_pitch, screen_height, 2, CU_AD_FORMAT_FLOAT);

	surf_gbuffer_normal_and_depth        = CUDAMemory::create_surface(array_gbuffer_normal_and_depth);
	surf_gbuffer_mesh_id_and_triangle_id = CUDAMemory::create_surface(array_gbuffer_mesh_id_and_triangle_id);
	surf_gbuffer_screen_position_prev    = CUDAMemory::create_surface(array_gbuffer_screen_position_prev);

	cuda_module.get_global("gbuffer_normal_and_depth")       .set_value(surf_gbuffer_normal_and_depth);
	cuda_module.get_global("gbuffer_mesh_id_and_triangle_id").set_value(surf_gbuffer_mesh_id_and_triangle_id);
	cuda_module.get_global("gbuffer_screen_position_prev")   .set_value(surf_gbuffer_screen_position_prev);

	// Frame Buffers
	aov_enable(AOVType::RADIANCE_DIRECT);
	aov_enable(AOVType::RADIANCE_INDIRECT);
	aov_enable(AOVType::ALBEDO);

	ptr_frame_buffer_moment = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
	cuda_module.get_global("frame_buffer_moment").set_value(ptr_frame_buffer_moment);

	// History Buffers
	ptr_history_length           = CUDAMemory::malloc<int>   (screen_pitch * screen_height);
	ptr_history_direct           = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
	ptr_history_indirect         = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
	ptr_history_moment           = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
	ptr_history_normal_and_depth = CUDAMemory::malloc<float4>(screen_pitch * screen_height);

	cuda_module.get_global("history_length")          .set_value(ptr_history_length);
	cuda_module.get_global("history_direct")          .set_value(ptr_history_direct);
	cuda_module.get_global("history_indirect")        .set_value(ptr_history_indirect);
	cuda_module.get_global("history_moment")          .set_value(ptr_history_moment);
	cuda_module.get_global("history_normal_and_depth").set_value(ptr_history_normal_and_depth);

	// Frame Buffers for Temporal Anti-Aliasing
	ptr_taa_frame_prev = CUDAMemory::malloc<float4>(screen_pitch * screen_height);
	ptr_taa_frame_curr = CUDAMemory::malloc<float4>(screen_pitch * screen_height);

	cuda_module.get_global("taa_frame_prev").set_value(ptr_taa_frame_prev);
	cuda_module.get_global("taa_frame_curr").set_value(ptr_taa_frame_curr);
}

void Pathtracer::svgf_free() {
	CUDAMemory::free_array(array_gbuffer_normal_and_depth);
	CUDAMemory::free_array(array_gbuffer_mesh_id_and_triangle_id);
	CUDAMemory::free_array(array_gbuffer_screen_position_prev);

	CUDAMemory::free_surface(surf_gbuffer_normal_and_depth);
	CUDAMemory::free_surface(surf_gbuffer_mesh_id_and_triangle_id);
	CUDAMemory::free_surface(surf_gbuffer_screen_position_prev);

	aov_disable(AOVType::RADIANCE_DIRECT);
	aov_disable(AOVType::RADIANCE_INDIRECT);
	aov_disable(AOVType::ALBEDO);

	CUDAMemory::free(ptr_frame_buffer_moment);

	CUDAMemory::free(ptr_history_length);
	CUDAMemory::free(ptr_history_direct);
	CUDAMemory::free(ptr_history_indirect);
	CUDAMemory::free(ptr_history_moment);
	CUDAMemory::free(ptr_history_normal_and_depth);

	CUDAMemory::free(ptr_taa_frame_prev);
	CUDAMemory::free(ptr_taa_frame_curr);
}

void Pathtracer::calc_light_power(Allocator * frame_allocator) {
	(void)frame_allocator;
	// Build one record for every emissive triangle. This supports both the
	// legacy mesh-wide material and a glTF per-triangle material assignment.
	light_triangle_data.clear();
	for (int mesh_index = 0; mesh_index < scene.meshes.size(); ++mesh_index) {
		Mesh & mesh = scene.meshes[mesh_index];
		const MeshData & mesh_data = scene.asset_manager.get_mesh_data(mesh.mesh_data_handle);
		mesh.light.weight = 0.0f;

		for (int triangle_index = 0; triangle_index < mesh_data.triangles.size(); ++triangle_index) {
			int material_id = mesh.material_handle.handle;
			if (mesh_data.material_ids.size() == mesh_data.triangles.size()) {
				material_id = mesh_data.material_ids[triangle_index];
			}
			const Material & material = scene.asset_manager.get_material({ material_id });
			const bool is_textured_emitter = material.emissive_texture_handle.handle != INVALID &&
				(material.emission.x > 0.0f || material.emission.y > 0.0f || material.emission.z > 0.0f);
			if (!material.is_light() && !is_textured_emitter) continue;

			const Triangle & triangle = mesh_data.triangles[triangle_index];
			const float area = 0.5f * Vector3::length(Vector3::cross(
				triangle.position_1 - triangle.position_0,
				triangle.position_2 - triangle.position_0));
			const double weight = Math::luminance(material.emission) * area * mesh.scale * mesh.scale;
			if (weight <= 0.0) continue;

			light_triangle_data.push_back({
				reverse_indices[mesh_data_triangle_offsets[mesh.mesh_data_handle.handle] + triangle_index],
				mesh_index,
				weight });
		}
	}
}

// Construct Top Level Acceleration Structure (TLAS) over the Meshes in the Scene
void Pathtracer::calc_light_mesh_weights() {
	if (ptr_light_triangle_indices.ptr) CUDAMemory::free(ptr_light_triangle_indices);
	if (ptr_light_triangle_cumulative_probability.ptr) CUDAMemory::free(ptr_light_triangle_cumulative_probability);
	if (ptr_light_triangle_mesh_indices.ptr) CUDAMemory::free(ptr_light_triangle_mesh_indices);

	if (light_triangle_data.empty()) {
		cuda_module.get_global("light_triangle_count").set_value_async(0, memory_stream);
		global_lights_total_weight.set_value_async(0.0f, memory_stream);
		return;
	}

	std::vector<int> transform_indices(scene.meshes.size(), INVALID);
	for (int transform_index = 0; transform_index < tlas->indices.size(); ++transform_index) {
		transform_indices[tlas->indices[transform_index]] = transform_index;
	}

	std::vector<int> triangle_indices;
	std::vector<int> triangle_mesh_indices;
	std::vector<float> cumulative_probability;
	triangle_indices.reserve(light_triangle_data.size());
	triangle_mesh_indices.reserve(light_triangle_data.size());
	cumulative_probability.reserve(light_triangle_data.size());

	double total_weight = 0.0;
	for (const LightTriangleData & light : light_triangle_data) {
		const int transform_index = transform_indices[light.scene_mesh_index];
		if (transform_index == INVALID) continue;
		total_weight += light.weight;
		triangle_indices.push_back(light.triangle_index);
		triangle_mesh_indices.push_back(transform_index);
		cumulative_probability.push_back(float(total_weight));
	}

	if (triangle_indices.empty() || total_weight <= 0.0) {
		cuda_module.get_global("light_triangle_count").set_value_async(0, memory_stream);
		global_lights_total_weight.set_value_async(0.0f, memory_stream);
		return;
	}
	for (float & value : cumulative_probability) value /= float(total_weight);

	ptr_light_triangle_indices = CUDAMemory::malloc(triangle_indices.data(), triangle_indices.size());
	ptr_light_triangle_cumulative_probability = CUDAMemory::malloc(cumulative_probability.data(), cumulative_probability.size());
	ptr_light_triangle_mesh_indices = CUDAMemory::malloc(triangle_mesh_indices.data(), triangle_mesh_indices.size());
	cuda_module.get_global("light_triangle_indices").set_value_async(ptr_light_triangle_indices, memory_stream);
	cuda_module.get_global("light_triangle_cumulative_probability").set_value_async(ptr_light_triangle_cumulative_probability, memory_stream);
	cuda_module.get_global("light_triangle_mesh_indices").set_value_async(ptr_light_triangle_mesh_indices, memory_stream);
	cuda_module.get_global("light_triangle_count").set_value_async(int(triangle_indices.size()), memory_stream);
	global_lights_total_weight.set_value_async(float(total_weight), memory_stream);
}

void Pathtracer::update(float delta, Allocator * frame_allocator) {
	if (invalidated_sky) {
		invalidated_sky = false;
		global_sky_scale.set_value_async(scene.sky.scale, memory_stream);

		sample_index = 0;
	}

	if (invalidated_materials) {
		const Array<Material> & materials = scene.asset_manager.materials;

		Array<Material::Type> cuda_material_types(materials.size(), frame_allocator);
		Array<CUDAMaterial>   cuda_materials     (materials.size(), frame_allocator);
		Array<int>             cuda_material_emissive_texture_ids(materials.size(), frame_allocator);
	Array<int>             cuda_material_emissive_texture_is_srgb(materials.size(), frame_allocator);
		Array<int>             cuda_material_normal_texture_ids(materials.size(), frame_allocator);
		Array<int>             cuda_material_occlusion_texture_ids(materials.size(), frame_allocator);
		Array<Vector4>         cuda_material_emissions(materials.size(), frame_allocator);

		for (int i = 0; i < materials.size(); i++) {
			const Material & material = materials[i];

			cuda_material_types[i] = material.type;
			cuda_material_emissive_texture_ids[i] = material.emissive_texture_handle.handle;
		cuda_material_emissive_texture_is_srgb[i] = material.emissive_texture_is_srgb;
			cuda_material_normal_texture_ids[i] = material.normal_texture_handle.handle;
			cuda_material_occlusion_texture_ids[i] = material.occlusion_texture_handle.handle;
			cuda_material_emissions[i] = Vector4(material.emission.x, material.emission.y, material.emission.z, 0.0f);

			switch (material.type) {
				case Material::Type::LIGHT: {
					cuda_materials[i].light.emission = material.emission;
					break;
				}
				case Material::Type::DIFFUSE: {
					cuda_materials[i].diffuse.diffuse    = material.diffuse;
					cuda_materials[i].diffuse.texture_id = material.texture_handle.handle;
					break;
				}
				case Material::Type::PLASTIC: {
					cuda_materials[i].plastic.diffuse          = material.diffuse;
					cuda_materials[i].plastic.texture_id       = material.texture_handle.handle;
					cuda_materials[i].plastic.linear_roughness = material.linear_roughness;
					break;
				}
				case Material::Type::PBR_METALLIC_ROUGHNESS: {
					cuda_materials[i].pbr_metallic_roughness.base_color = material.diffuse;
					cuda_materials[i].pbr_metallic_roughness.base_color_texture_id = material.texture_handle.handle;
					cuda_materials[i].pbr_metallic_roughness.metallic = material.metallic;
					cuda_materials[i].pbr_metallic_roughness.linear_roughness = material.linear_roughness;
					cuda_materials[i].pbr_metallic_roughness.metallic_roughness_texture_id = material.metallic_roughness_texture_handle.handle;
					cuda_materials[i].pbr_metallic_roughness.alpha_masked = material.alpha_masked;
					cuda_materials[i].pbr_metallic_roughness.alpha = material.alpha;
					cuda_materials[i].pbr_metallic_roughness.alpha_cutoff = material.alpha_cutoff;
					cuda_materials[i].pbr_metallic_roughness.base_color_texture_is_srgb = material.base_color_texture_is_srgb;
					cuda_materials[i].pbr_metallic_roughness.occlusion_strength = material.occlusion_strength;
					break;
				}
				case Material::Type::DIELECTRIC: {
					cuda_materials[i].dielectric.medium_id        = material.medium_handle.handle;
					cuda_materials[i].dielectric.ior              = Math::max(material.index_of_refraction, 1.0001f);
					cuda_materials[i].dielectric.linear_roughness = material.linear_roughness;
					break;
				}
				case Material::Type::CONDUCTOR: {
					cuda_materials[i].conductor.eta              = material.eta;
					cuda_materials[i].conductor.linear_roughness = material.linear_roughness;
					cuda_materials[i].conductor.k                = material.k;
					break;
				}
				default: ASSERT_UNREACHABLE();
			}
		}

		CUDAMemory::memcpy_async(ptr_material_types, cuda_material_types.data(), materials.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_materials,      cuda_materials     .data(), materials.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_material_emissive_texture_ids, cuda_material_emissive_texture_ids.data(), materials.size(), memory_stream);
	CUDAMemory::memcpy_async(ptr_material_emissive_texture_is_srgb, cuda_material_emissive_texture_is_srgb.data(), materials.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_material_normal_texture_ids, cuda_material_normal_texture_ids.data(), materials.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_material_occlusion_texture_ids, cuda_material_occlusion_texture_ids.data(), materials.size(), memory_stream);
		CUDAMemory::memcpy_async(ptr_material_emissions, cuda_material_emissions.data(), materials.size(), memory_stream);

		bool had_diffuse    = scene.has_diffuse;
		bool had_plastic    = scene.has_plastic;
		bool had_pbr_metallic_roughness = scene.has_pbr_metallic_roughness;
		bool had_dielectric = scene.has_dielectric;
		bool had_conductor  = scene.has_conductor;
		bool had_lights     = scene.has_lights;

		scene.check_materials();

		bool material_types_changed =
			(had_diffuse    ^ scene.has_diffuse) |
			(had_plastic    ^ scene.has_plastic) |
			(had_pbr_metallic_roughness ^ scene.has_pbr_metallic_roughness) |
			(had_dielectric ^ scene.has_dielectric) |
			(had_conductor  ^ scene.has_conductor);

		if (material_types_changed) {
			int num_different_materials =
				int(scene.has_diffuse) +
				int(scene.has_plastic) +
				int(scene.has_pbr_metallic_roughness) +
				int(scene.has_dielectric) +
				int(scene.has_conductor);
			// 2 different Materials can share the same MaterialBuffer, one growing left to right, one growing right to left
			int num_material_buffers_needed = Math::divide_round_up(num_different_materials, 2);

			if (num_material_buffers_needed < material_ray_buffers.size()) {
				// Free MaterialBuffers that are not needed
				for (int i = num_material_buffers_needed; i < material_ray_buffers.size(); i++) {
					material_ray_buffers[i].free();
				}
			} else if (num_material_buffers_needed > material_ray_buffers.size()) {
				// Allocate new required MaterialBuffers
				for (int i = material_ray_buffers.size(); i < num_material_buffers_needed; i++) {
					material_ray_buffers.emplace_back().init(BATCH_SIZE);
				}
			}

			if (ptr_material_ray_buffers.ptr) {
				CUDAMemory::free(ptr_material_ray_buffers);
			}
			ptr_material_ray_buffers = CUDAMemory::malloc(material_ray_buffers);

			int material_buffer_index = 0;

			auto set_material_buffer = [&](const char * global_name) {
				// Two consecutive buffers can share the same underlying allocation, every odd buffer is reversed
				CUDAMemory::Ptr<MaterialBuffer> ptr_buffer = ptr_material_ray_buffers + material_buffer_index / 2;
				bool reversed = material_buffer_index & 1;

				ASSERT((ptr_buffer.ptr & 1) == 0);
				uintptr_t packed = uintptr_t(ptr_buffer.ptr) | uintptr_t(reversed);
				cuda_module.get_global(global_name).set_value_async(packed, memory_stream);

				material_buffer_index++;
			};
			if (scene.has_diffuse)    set_material_buffer("material_buffer_diffuse");
			if (scene.has_plastic)    set_material_buffer("material_buffer_plastic");
			if (scene.has_pbr_metallic_roughness) set_material_buffer("material_buffer_pbr_metallic_roughness");
			if (scene.has_dielectric) set_material_buffer("material_buffer_dielectric");
			if (scene.has_conductor)  set_material_buffer("material_buffer_conductor");
		}

		// Handle (dis)appearance of Light materials
		bool lights_changed = had_lights ^ scene.has_lights;
		if (lights_changed) {
			if (scene.has_lights) {
				// Keep three BATCH_SIZE-sized shadow-ray regions. The actual path
				// batch is reduced below when all analytic lights are evaluated.
				ray_buffer_shadow.init(BATCH_SIZE * 3);

				invalidated_scene = true;
			} else {
				ray_buffer_shadow.free();

				if (ptr_light_triangle_indices.ptr) CUDAMemory::free(ptr_light_triangle_indices);
				if (ptr_light_triangle_cumulative_probability.ptr) CUDAMemory::free(ptr_light_triangle_cumulative_probability);
				if (ptr_light_triangle_mesh_indices.ptr) CUDAMemory::free(ptr_light_triangle_mesh_indices);

				global_lights_total_weight.set_value_async(0.0f, memory_stream);

				for (int i = 0; i < scene.meshes.size(); i++) {
					scene.meshes[i].light.weight = 0.0f;
				}
			}

			global_ray_buffer_shadow.set_value_async(ray_buffer_shadow, memory_stream);
		}

		if (had_lights) {
			if (ptr_light_triangle_indices.ptr) CUDAMemory::free(ptr_light_triangle_indices);
			if (ptr_light_triangle_cumulative_probability.ptr) CUDAMemory::free(ptr_light_triangle_cumulative_probability);
			if (ptr_light_triangle_mesh_indices.ptr) CUDAMemory::free(ptr_light_triangle_mesh_indices);
		}
		if (scene.has_lights) {
			calc_light_power(frame_allocator);
		}

		sample_index = 0;
		invalidated_materials = false;
	}

	if (invalidated_mediums) {
		size_t medium_count = scene.asset_manager.media.size();
		if (medium_count > 0) {
			Array<CUDAMedium> cuda_mediums(medium_count, frame_allocator);

			for (size_t i = 0; i < medium_count; i++) {
				const Medium & medium = scene.asset_manager.media[i];
				medium.to_sigmas(cuda_mediums[i].sigma_a, cuda_mediums[i].sigma_s);
				cuda_mediums[i].g = medium.g;
			}

			CUDAMemory::memcpy_async(ptr_media, cuda_mediums.data(), medium_count, memory_stream);
		}

		sample_index = 0;
		invalidated_mediums = false;
	}

	// Save this here, TLAS will be updated in Integrator::update if invalidated_scene == true,
	// calc_light_mesh_weights() will need to be called AFTER the TLAS has been updated.
	bool invalidated_light_mesh_weights = invalidated_scene;

	if (gpu_config.enable_svgf) {
		struct SVGFData {
			alignas(16) Matrix4 view_projection;
			alignas(16) Matrix4 view_projection_prev;
		} svgf_data;

		svgf_data.view_projection      = scene.camera.view_projection;
		svgf_data.view_projection_prev = scene.camera.view_projection_prev;

		global_svgf_data.set_value_async(svgf_data, memory_stream);
	}

	if (invalidated_aovs) {
		if (gpu_config.enable_svgf && !aov_is_enabled(AOVType::ALBEDO)) {
			aov_enable(AOVType::ALBEDO); // SVGF cannot function without ALBEDO
		}
	}

	Integrator::update(delta, frame_allocator);

	if (invalidated_light_sampling) {
		calc_light_power(frame_allocator);
		calc_light_mesh_weights();
		invalidated_light_sampling = false;
	}

	if (invalidated_light_mesh_weights) {
		calc_light_mesh_weights();

		// If SVGF is enabled we can handle Scene updates using reprojection,
		// otherwise 'frames_accumulated' needs to be reset in order to avoid ghosting
		if (!gpu_config.enable_svgf) {
			sample_index = 0;
		}
	}
}

static int get_child_node_index(const BVHNode8& node, int child_slot) {
	unsigned bit = 1u << child_slot;

	// Leaf child는 triangle을 가리킬 뿐 BVH8 child node가 없음
	if ((unsigned(node.imask) & bit) == 0) {
		return INVALID;
	}

	int internal_children_before = 0;

	for (int i = 0; i < child_slot; i++) {
		if (unsigned(node.imask) & (1u << i)) {
			internal_children_before++;
		}
	}

	return int(node.base_index_child) + internal_children_before;
}

static void get_child_aabb(const BVHNode8& node, int child_slot, float bounds[6]) {
	// e stores IEEE-754 exponent bits for a power-of-two quantization scale.
	const Vector3 scale(
		std::ldexp(1.0f, int(node.e[0]) - 127),
		std::ldexp(1.0f, int(node.e[1]) - 127),
		std::ldexp(1.0f, int(node.e[2]) - 127)
	);

	bounds[0] = node.p.x + float(node.quantized_min_x[child_slot]) * scale.x;
	bounds[1] = node.p.y + float(node.quantized_min_y[child_slot]) * scale.y;
	bounds[2] = node.p.z + float(node.quantized_min_z[child_slot]) * scale.z;
	bounds[3] = node.p.x + float(node.quantized_max_x[child_slot]) * scale.x;
	bounds[4] = node.p.y + float(node.quantized_max_y[child_slot]) * scale.y;
	bounds[5] = node.p.z + float(node.quantized_max_z[child_slot]) * scale.z;
}

static const char* get_node_type(
	size_t node_index,
	size_t tlas_node_count,
	const Array<int>& mesh_data_bvh_offsets,
	const Scene& scene
) {
	if (node_index < tlas_node_count) {
		return "TLAS";
	}

	for (int i = 0; i < scene.asset_manager.mesh_datas.size(); i++) {
		size_t begin = mesh_data_bvh_offsets[i];
		size_t end =
			begin + scene.asset_manager.mesh_datas[i].bvh->node_count();

		if (node_index >= begin && node_index < end) {
			return "BLAS";
		}
	}

	return "RESERVED";
}

void Pathtracer::begin_wide_bvh_measurement() {
	counter_mode = false;
	// The counter pass may intentionally use a shorter path than the timed
	// render. update() uploads this modified GPU configuration before the next
	// render call, after the asynchronous BVH8 upload is visible.
	gpu_config.num_bounces = cpu_config.measurement_bounces;
	if (russian_roulette_disabled_for_counter_collection) {
		gpu_config.enable_russian_roulette = russian_roulette_before_counter_collection;
		russian_roulette_disabled_for_counter_collection = false;
	}
	invalidated_gpu_config = true;

	// Gu's reported pipeline performs contraction after its sparse pre-render.
	// Synchronize both streams so this interval contains the CPU conversion and
	// the complete GPU upload, but no outstanding counter-render work.
	CUDACALL(cuStreamSynchronize(nullptr));
	CUDACALL(cuStreamSynchronize(memory_stream));
	const auto contraction_start = std::chrono::steady_clock::now();
	collapseBVH();
	CUDACALL(cuStreamSynchronize(memory_stream));
	const auto contraction_end = std::chrono::steady_clock::now();
	wide_bvh_contraction_time_ms = std::chrono::duration<double, std::milli>(
		contraction_end - contraction_start).count();
	if (cpu_config.enable_gu_hybrid_bvh2) {
		IO::print("Gu physical hybrid: {} compact upper nodes ({} expanded, {} binary routing), {} threshold stops, max {} children.\n"_sv,
			guHybridOutputNodeCount, guHybridExpandedNodeCount,
			guHybridTwoChildNodeCount, guHybridStoppedNodeCount,
			guHybridMaximumChildCount);
	} else if (cpu_config.enable_gu_hybrid_bvh8) {
		IO::print("Gu hybrid BVH8 structure: {} output nodes, {} two-child nodes, {} threshold-stopped nodes, {} expanded nodes, {} single-leaf roots, max {} children.\n"_sv,
			guHybridOutputNodeCount, guHybridTwoChildNodeCount,
			guHybridStoppedNodeCount, guHybridExpandedNodeCount,
			guHybridSingleLeafRootCount, guHybridMaximumChildCount);
	}
	if (cpu_config.enable_gu_pipeline_timing) {
		IO::print("Gu contraction/upload time: {} ms.\n"_sv, wide_bvh_contraction_time_ms);
	}
	if (cpu_config.enable_gu_hybrid_bvh2) {
		kernel_trace = &kernel_trace_gu_hybrid;
		kernel_trace_shadow = &kernel_trace_shadow_gu_hybrid;
	} else if (target_wide_bvh_type == BVHType::BVH4) {
		kernel_trace = &kernel_trace_bvh4;
		kernel_trace_shadow = &kernel_trace_shadow_bvh4;
	} else {
		kernel_trace = &kernel_trace_bvh8;
		kernel_trace_shadow = &kernel_trace_shadow_bvh8;
	}
	invalidated_light_sampling = true;

	CUDAMemory::memset_async(ptr_counter_mode, counter_mode, 1, memory_stream);
	measuringFrame = 0;
	fps_rotation_index = 0;
	fps_station_index = 0;
	total_frame_time_ms = 0.0;
	fps_rotation_times_ms.clear();
	fps_rotation_values.clear();
	experiment_state = cpu_config.enable_experiment_fps_measurement
		? (cpu_config.fps_warmup_frames > 0 ? ExperimentState::WARMING_UP_FPS : ExperimentState::MEASURING_FPS)
		: ExperimentState::FINISHED;
	if (experiment_state == ExperimentState::FINISHED) {
		experiment_finished = true;
	}
}

void Pathtracer::render_vertex_counter_paths(int path_sample_index, int batch_size) {
	const size_t total_rays = vertex_counter_seed_count * size_t(cpu_config.counter_rays_per_vertex);
	global_counter_only_mode.set_value(true);

	for (size_t ray_offset = 0; ray_offset < total_rays; ray_offset += size_t(batch_size)) {
		const int ray_count = int(Math::min(size_t(batch_size), total_rays - ray_offset));
		pinned_buffer_sizes->reset(ray_count);
		global_buffer_sizes.set_value(*pinned_buffer_sizes);

		kernel_generate_vertex_counter.execute(
			path_sample_index,
			int(ray_offset),
			ray_count,
			cpu_config.counter_rays_per_vertex);

		for (int bounce = 0; bounce < gpu_config.num_bounces; ++bounce) {
			kernel_trace->execute(bounce);
			kernel_sort.execute(bounce, path_sample_index);

			if (scene.has_diffuse) kernel_material_diffuse.execute(bounce, path_sample_index);
			if (scene.has_plastic) kernel_material_plastic.execute(bounce, path_sample_index);
			if (scene.has_pbr_metallic_roughness) kernel_material_pbr_metallic_roughness.execute(bounce, path_sample_index);
			if (scene.has_dielectric) kernel_material_dielectric.execute(bounce, path_sample_index);
			if (scene.has_conductor) kernel_material_conductor.execute(bounce, path_sample_index);

			if ((cpu_config.enable_vertex_counter_shadow_nee || cpu_config.separate_primary_shadow_counters) &&
				scene.has_lights && gpu_config.enable_next_event_estimation) {
				kernel_trace_shadow->execute(bounce);
			}
		}
	}

	global_counter_only_mode.set_value(false);
}

void Pathtracer::render_quaternion_counter_paths(int position_index, int batch_size) {
	const int total_rays = int(quaternion_counter_direction_count);
	const int path_index_base = position_index * total_rays;
	const bool position_window =
		cpu_config.counter_quaternion_distribution == CounterQuaternionDistribution::PATH_CONE_REJECTION ||
		cpu_config.counter_quaternion_distribution == CounterQuaternionDistribution::WORLD_PITCH_REJECTION;
	const int direction_base = position_window ? path_index_base : 0;
	global_counter_only_mode.set_value(true);
	global_quaternion_counter_batched_mode.set_value(true);

	for (int direction_offset = 0; direction_offset < total_rays; direction_offset += batch_size) {
		const int ray_count = Math::min(batch_size, total_rays - direction_offset);
		const int path_sample_index = path_index_base + direction_offset;
		pinned_buffer_sizes->reset(ray_count);
		global_buffer_sizes.set_value(*pinned_buffer_sizes);

		kernel_generate_quaternion_counter.set_grid_dim(
			Math::divide_round_up(ray_count, kernel_generate_quaternion_counter.block_dim_x), 1, 1);
		kernel_sort.set_grid_dim(Math::divide_round_up(ray_count, kernel_sort.block_dim_x), 1, 1);
		kernel_material_diffuse.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_diffuse.block_dim_x), 1, 1);
		kernel_material_plastic.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_plastic.block_dim_x), 1, 1);
		kernel_material_pbr_metallic_roughness.set_grid_dim(
			Math::divide_round_up(ray_count, kernel_material_pbr_metallic_roughness.block_dim_x), 1, 1);
		kernel_material_dielectric.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_dielectric.block_dim_x), 1, 1);
		kernel_material_conductor.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_conductor.block_dim_x), 1, 1);

		kernel_generate_quaternion_counter.execute(path_index_base, direction_base, direction_offset, ray_count);
		for (int bounce = 0; bounce < gpu_config.num_bounces; ++bounce) {
			kernel_trace->execute(bounce);
			kernel_sort.execute(bounce, path_sample_index);

			if (scene.has_diffuse) kernel_material_diffuse.execute(bounce, path_sample_index);
			if (scene.has_plastic) kernel_material_plastic.execute(bounce, path_sample_index);
			if (scene.has_pbr_metallic_roughness) kernel_material_pbr_metallic_roughness.execute(bounce, path_sample_index);
			if (scene.has_dielectric) kernel_material_dielectric.execute(bounce, path_sample_index);
			if (scene.has_conductor) kernel_material_conductor.execute(bounce, path_sample_index);

			if ((cpu_config.enable_vertex_counter_shadow_nee || cpu_config.separate_primary_shadow_counters) &&
				scene.has_lights && gpu_config.enable_next_event_estimation) {
				kernel_trace_shadow->execute(bounce);
			}
		}
	}

	global_quaternion_counter_batched_mode.set_value(false);
	global_counter_only_mode.set_value(false);
}

void Pathtracer::render_gu_sparse_counter_paths(int counter_frame_index, int batch_size) {
	const int tile_size = cpu_config.gu_sparse_tile_size;
	const int tiles_x = Math::divide_round_up(screen_width, tile_size);
	const int tiles_y = Math::divide_round_up(screen_height, tile_size);
	const int total_tiles = tiles_x * tiles_y;
	const bool configured_shadow_nee =
		cpu_config.enable_vertex_counter_shadow_nee || cpu_config.separate_primary_shadow_counters;

	global_counter_only_mode.set_value(true);
	global_quaternion_counter_batched_mode.set_value(false);
	// The paper protocol uses the camera ray only to locate a surface and counts
	// the first continuation probes. The legacy sparse mode keeps its full-path
	// plus NEE behavior for reproducibility.
	global_vertex_counter_shadow_nee.set_value(!cpu_config.enable_gu_paper_sampling);

	for (int sample = 0; sample < cpu_config.gu_sparse_samples_per_pixel; ++sample) {
		const int path_sample_index =
			counter_frame_index * cpu_config.gu_sparse_samples_per_pixel + sample + 1;
		for (int tile_offset = 0; tile_offset < total_tiles; tile_offset += batch_size) {
			const int ray_count = Math::min(batch_size, total_tiles - tile_offset);
			pinned_buffer_sizes->reset(ray_count);
			global_buffer_sizes.set_value(*pinned_buffer_sizes);

			kernel_generate_gu_sparse_pixel.set_grid_dim(
				Math::divide_round_up(ray_count, kernel_generate_gu_sparse_pixel.block_dim_x), 1, 1);
			kernel_sort.set_grid_dim(Math::divide_round_up(ray_count, kernel_sort.block_dim_x), 1, 1);
			kernel_material_diffuse.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_diffuse.block_dim_x), 1, 1);
			kernel_material_plastic.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_plastic.block_dim_x), 1, 1);
			kernel_material_pbr_metallic_roughness.set_grid_dim(
				Math::divide_round_up(ray_count, kernel_material_pbr_metallic_roughness.block_dim_x), 1, 1);
			kernel_material_dielectric.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_dielectric.block_dim_x), 1, 1);
			kernel_material_conductor.set_grid_dim(Math::divide_round_up(ray_count, kernel_material_conductor.block_dim_x), 1, 1);

			kernel_generate_gu_sparse_pixel.execute(
				path_sample_index, counter_frame_index, tile_offset, ray_count,
				tiles_x, tile_size, cpu_config.gu_sparse_seed);
			if (cpu_config.enable_gu_paper_sampling) {
				// Primary camera intersections are not part of the diffuse-probe
				// distribution. The default-stream writes are ordered with the trace
				// launches that consume the flag.
				CUDAMemory::memset_async(ptr_counter_mode, false, 1, nullptr);
				kernel_trace->execute(0);
				kernel_sort.execute(0, path_sample_index);
				if (scene.has_diffuse) kernel_material_diffuse.execute(0, path_sample_index);
				if (scene.has_plastic) kernel_material_plastic.execute(0, path_sample_index);
				if (scene.has_pbr_metallic_roughness) kernel_material_pbr_metallic_roughness.execute(0, path_sample_index);
				if (scene.has_dielectric) kernel_material_dielectric.execute(0, path_sample_index);
				if (scene.has_conductor) kernel_material_conductor.execute(0, path_sample_index);

				CUDAMemory::memset_async(ptr_counter_mode, true, 1, nullptr);
				kernel_trace->execute(1);
				continue;
			}
			for (int bounce = 0; bounce < gpu_config.num_bounces; ++bounce) {
				kernel_trace->execute(bounce);
				kernel_sort.execute(bounce, path_sample_index);
				if (scene.has_diffuse) kernel_material_diffuse.execute(bounce, path_sample_index);
				if (scene.has_plastic) kernel_material_plastic.execute(bounce, path_sample_index);
				if (scene.has_pbr_metallic_roughness) kernel_material_pbr_metallic_roughness.execute(bounce, path_sample_index);
				if (scene.has_dielectric) kernel_material_dielectric.execute(bounce, path_sample_index);
				if (scene.has_conductor) kernel_material_conductor.execute(bounce, path_sample_index);
				if (scene.has_lights && gpu_config.enable_next_event_estimation) {
					kernel_trace_shadow->execute(bounce);
				}
			}
		}
	}

	gu_sparse_primary_path_count += uint64_t(total_tiles) *
		uint64_t(cpu_config.gu_sparse_samples_per_pixel);
	global_vertex_counter_shadow_nee.set_value(configured_shadow_nee);
	global_counter_only_mode.set_value(false);
}

void Pathtracer::render() {
	event_pool.reset();

	CUDACALL(cuStreamSynchronize(memory_stream));
	if (experiment_state == ExperimentState::PREPARING_WIDE_BVH) {
		begin_wide_bvh_measurement();
		return; // The asynchronous wide-BVH upload becomes visible next frame.
	}
	// Start on entry to the first measured frame, rather than at the end of the
	// final warmup frame. This keeps the warmup frame's trailing CUDA work out
	// of a cudaProfilerApi capture range.
	if (
		cpu_config.profile_fps_cuda_kernels &&
		experiment_state == ExperimentState::MEASURING_FPS &&
		!fps_cuda_profiler_active) {
		CUDACALL(cuProfilerStart());
		fps_cuda_profiler_active = true;
	}

	// Area lights remain importance-sampled once per path. Punctual and
	// directional analytic lights are evaluated exhaustively, so reduce the
	// number of concurrently shaded paths rather than overrun the fixed shadow
	// ray buffer. Its capacity remains BATCH_SIZE * 3.
	const int max_shadow_rays_per_path = scene.has_lights && gpu_config.enable_next_event_estimation
		? 1 + int(scene.punctual_lights.size()) + int(scene.directional_lights.size())
		: 1;
	const int shadow_limited_batch_size = Math::max(1, (BATCH_SIZE * 3) / max_shadow_rays_per_path);
	int batch_size = Math::min(Math::min(BATCH_SIZE, pixel_count), shadow_limited_batch_size);

	if (experiment_state == ExperimentState::GU_SAMPLING_FRAME) {
		// Each frame starts again from the unchanged source BVH2 and an empty set
		// of Pass-test counters. Sampling, readback and counter maintenance are all
		// part of the measured pre-render cost.
		activate_source_bvh2();
		kernel_trace = &kernel_trace_bvh2;
		kernel_trace_shadow = &kernel_trace_shadow_bvh2;
		counter_mode = true;
		CUDAMemory::memset_async(ptr_counter_mode, true, 1, memory_stream);
		CUDAMemory::memset_async(ptr_bvh_counter, 0, bvh_counter_count, memory_stream);
		if (cpu_config.separate_primary_shadow_counters) {
			CUDAMemory::memset_async(ptr_bvh_counter_shadow, 0, bvh_counter_count, memory_stream);
		}
		CUDAMemory::memset_async(ptr_triangle_counter, 0, triangle_counter_count, memory_stream);
		CUDAMemory::memset_async(ptr_mesh_counter, 0, mesh_counter_count, memory_stream);
		CUDACALL(cuStreamSynchronize(memory_stream));
		CUDACALL(cuStreamSynchronize(nullptr));

		const auto sample_start = std::chrono::steady_clock::now();
		render_gu_sparse_counter_paths(static_cast<int>(measuringFrame), shadow_limited_batch_size);
		CUDACALL(cuStreamSynchronize(nullptr));
		bvh_counter_results.resize(bvh_counter_count);
		if (cpu_config.separate_primary_shadow_counters) bvh_counter_shadow_results.resize(bvh_counter_count);
		triangle_counter_results.resize(triangle_counter_count);
		mesh_counter_results.resize(mesh_counter_count);
		CUDAMemory::memcpy<uint64_t>(bvh_counter_results.data(), ptr_bvh_counter, bvh_counter_count);
		if (cpu_config.separate_primary_shadow_counters) {
			CUDAMemory::memcpy<uint64_t>(bvh_counter_shadow_results.data(), ptr_bvh_counter_shadow, bvh_counter_count);
		}
		CUDAMemory::memcpy<uint64_t>(triangle_counter_results.data(), ptr_triangle_counter, triangle_counter_count);
		CUDAMemory::memcpy<uint64_t>(mesh_counter_results.data(), ptr_mesh_counter, mesh_counter_count);
		const auto sample_end = std::chrono::steady_clock::now();
		gu_runtime_current_sample_ms = std::chrono::duration<double, std::milli>(
			sample_end - sample_start).count();

		counter_mode = false;
		CUDAMemory::memset_async(ptr_counter_mode, false, 1, memory_stream);
		const auto contraction_start = std::chrono::steady_clock::now();
		collapseBVH();
		CUDACALL(cuStreamSynchronize(memory_stream));
		const auto contraction_end = std::chrono::steady_clock::now();
		gu_runtime_current_contraction_ms = std::chrono::duration<double, std::milli>(
			contraction_end - contraction_start).count();
		if (cpu_config.enable_gu_hybrid_bvh2 && measuringFrame == 0) {
			IO::print("Gu physical hybrid: {} compact upper nodes ({} expanded, {} binary routing), {} threshold stops, max {} children.\n"_sv,
				guHybridOutputNodeCount, guHybridExpandedNodeCount,
				guHybridTwoChildNodeCount, guHybridStoppedNodeCount,
				guHybridMaximumChildCount);
		} else if (cpu_config.enable_gu_hybrid_bvh8 && measuringFrame == 0) {
			IO::print("Gu hybrid BVH8 structure: {} output nodes, {} two-child nodes, {} threshold-stopped nodes, {} expanded nodes, {} single-leaf roots, max {} children.\n"_sv,
				guHybridOutputNodeCount, guHybridTwoChildNodeCount,
				guHybridStoppedNodeCount, guHybridExpandedNodeCount,
				guHybridSingleLeafRootCount, guHybridMaximumChildCount);
		}

		if (cpu_config.enable_gu_hybrid_bvh2) {
			kernel_trace = &kernel_trace_gu_hybrid;
			kernel_trace_shadow = &kernel_trace_shadow_gu_hybrid;
		} else {
			kernel_trace = &kernel_trace_bvh8;
			kernel_trace_shadow = &kernel_trace_shadow_bvh8;
		}
		gpu_config.num_bounces = cpu_config.measurement_bounces;
		invalidated_gpu_config = true;
		invalidated_light_sampling = true;
		experiment_state = ExperimentState::GU_RENDERING_FRAME;

		// Restore regular full-frame launch capacities for the next render call.
		pinned_buffer_sizes->reset(batch_size);
		global_buffer_sizes.set_value(*pinned_buffer_sizes);
		kernel_generate_gu_sparse_pixel.set_grid_dim(1, 1, 1);
		kernel_sort.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_sort.block_dim_x), 1, 1);
		kernel_material_diffuse.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_diffuse.block_dim_x), 1, 1);
		kernel_material_plastic.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_plastic.block_dim_x), 1, 1);
		kernel_material_pbr_metallic_roughness.set_grid_dim(
			Math::divide_round_up(BATCH_SIZE, kernel_material_pbr_metallic_roughness.block_dim_x), 1, 1);
		kernel_material_dielectric.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_dielectric.block_dim_x), 1, 1);
		kernel_material_conductor.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_conductor.block_dim_x), 1, 1);
		return;
	}

	const bool quaternion_counter_pass =
		experiment_state == ExperimentState::COLLECTING_COUNTERS &&
		cpu_config.counter_quaternion_single_ray &&
		cpu_config.counter_quaternions_per_position > 0 &&
		quaternion_counter_direction_count > 0;
	const bool vertex_counter_pass =
		experiment_state == ExperimentState::COLLECTING_COUNTERS &&
		cpu_config.enable_vertex_counter_rays &&
		vertex_counter_seed_count > 0;
	const bool gu_sparse_counter_pass =
		experiment_state == ExperimentState::COLLECTING_COUNTERS &&
		cpu_config.enable_gu_sparse_pixel_sampling;
	if (quaternion_counter_pass || vertex_counter_pass || gu_sparse_counter_pass) {
		// Couple synthetic counter sampling directly to the completed counter-frame
		// count. Camera changes reset the normal renderer sample index.
		const int counter_frame_sample_index = static_cast<int>(bvh_counter_dumped);
		if (gu_sparse_counter_pass) {
			if (bvh_counter_dumped == 0) {
				const int tiles_x = Math::divide_round_up(screen_width, cpu_config.gu_sparse_tile_size);
				const int tiles_y = Math::divide_round_up(screen_height, cpu_config.gu_sparse_tile_size);
				IO::print("Gu sparse pre-render: {}x{} tiles ({} pixels/frame), {} SPP, {} camera_keyframe positions.\n"_sv,
					tiles_x, tiles_y, tiles_x * tiles_y, cpu_config.gu_sparse_samples_per_pixel,
					cpu_config.counter_collection_frames);
			}
			CUDACALL(cuStreamSynchronize(nullptr));
			const auto counter_start = std::chrono::steady_clock::now();
			render_gu_sparse_counter_paths(counter_frame_sample_index, shadow_limited_batch_size);
			CUDACALL(cuStreamSynchronize(nullptr));
			const auto counter_end = std::chrono::steady_clock::now();
			gu_sparse_counter_time_ms += std::chrono::duration<double, std::milli>(
				counter_end - counter_start).count();
		} else if (quaternion_counter_pass) {
			const int quaternion_batch_size = Math::min(
				shadow_limited_batch_size, int(quaternion_counter_direction_count));
			render_quaternion_counter_paths(counter_frame_sample_index, quaternion_batch_size);
		} else {
			const int vertex_batch_size = Math::min(
				shadow_limited_batch_size,
				int(vertex_counter_seed_count * size_t(cpu_config.counter_rays_per_vertex)));
			render_vertex_counter_paths(counter_frame_sample_index, vertex_batch_size);
		}

		if (bvh_counter_dumped + 1 >= cpu_config.counter_collection_render_frames()) {
			CUDACALL(cuStreamSynchronize(nullptr));
			if (cpu_config.enable_bounce_ray_count_dump) {
				write_bounce_ray_counts_csv();
				experiment_state = ExperimentState::FINISHED;
				experiment_finished = true;
			} else {
				const auto readback_start = std::chrono::steady_clock::now();
				bvh_counter_results.resize(bvh_counter_count);
				if (cpu_config.separate_primary_shadow_counters) bvh_counter_shadow_results.resize(bvh_counter_count);
				triangle_counter_results.resize(triangle_counter_count);
				mesh_counter_results.resize(mesh_counter_count);
				CUDAMemory::memcpy<uint64_t>(bvh_counter_results.data(), ptr_bvh_counter, bvh_counter_count);
				if (cpu_config.separate_primary_shadow_counters) {
					CUDAMemory::memcpy<uint64_t>(bvh_counter_shadow_results.data(), ptr_bvh_counter_shadow, bvh_counter_count);
				}
				CUDAMemory::memcpy<uint64_t>(triangle_counter_results.data(), ptr_triangle_counter, triangle_counter_count);
				CUDAMemory::memcpy<uint64_t>(mesh_counter_results.data(), ptr_mesh_counter, mesh_counter_count);
				if (gu_sparse_counter_pass) {
					const auto readback_end = std::chrono::steady_clock::now();
					gu_sparse_counter_time_ms += std::chrono::duration<double, std::milli>(
						readback_end - readback_start).count();
				}
				begin_wide_bvh_measurement();
			}
		} else {
			++bvh_counter_dumped;
		}

		// Restore the exact regular-render batch size so the following BVH8 FPS
		// pass cannot consume stale synthetic-counter entries.
		pinned_buffer_sizes->reset(batch_size);
		global_buffer_sizes.set_value(*pinned_buffer_sizes);
		kernel_generate_quaternion_counter.set_grid_dim(
			Math::divide_round_up(BATCH_SIZE, kernel_generate_quaternion_counter.block_dim_x), 1, 1);
		kernel_generate_gu_sparse_pixel.set_grid_dim(1, 1, 1);
		kernel_sort.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_sort.block_dim_x), 1, 1);
		kernel_material_diffuse.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_diffuse.block_dim_x), 1, 1);
		kernel_material_plastic.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_plastic.block_dim_x), 1, 1);
		kernel_material_pbr_metallic_roughness.set_grid_dim(
			Math::divide_round_up(BATCH_SIZE, kernel_material_pbr_metallic_roughness.block_dim_x), 1, 1);
		kernel_material_dielectric.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_dielectric.block_dim_x), 1, 1);
		kernel_material_conductor.set_grid_dim(Math::divide_round_up(BATCH_SIZE, kernel_material_conductor.block_dim_x), 1, 1);
		return;
	}

	// SVGF's temporal reprojection consumes one framebuffer result per display
	// frame. Standard path accumulation below supports multiple independent
	// samples per pixel; preserve the established SVGF behavior.
	const int rays_per_pixel = gpu_config.enable_svgf ? 1 : cpu_config.rays_per_pixel_per_frame;
	// Camera changes reset the ordinary accumulation sample index. During a
	// counter pass, derive sampling directly from the completed counter-render
	// count so every position/orientation pair receives distinct random samples.
	// Keep the established one-based per-path convention.
	const int first_path_sample_index = experiment_state == ExperimentState::COLLECTING_COUNTERS
		? int(bvh_counter_dumped * uint64_t(rays_per_pixel)) + 1
		: (sample_index - 1) * rays_per_pixel + 1;

	for (int local_sample = 0; local_sample < rays_per_pixel; local_sample++) {
		// The previous sample may have ended in a partial batch. Restore the
		// full batch capacity before generating the next per-pixel path sample.
		if (local_sample > 0) {
			pinned_buffer_sizes->reset(batch_size);
			global_buffer_sizes.set_value(*pinned_buffer_sizes);
		}

		const int path_sample_index = first_path_sample_index + local_sample;
		int pixels_left = pixel_count;

		// Render one complete path sample for every pixel, in batches.
		while (pixels_left > 0) {
			int pixel_offset = pixel_count - pixels_left;
			int pixel_count  = Math::min(batch_size, pixels_left);

			event_pool.record(&event_desc_primary);
			kernel_generate.execute(path_sample_index, pixel_offset, pixel_count);

			for (int bounce = 0; bounce < gpu_config.num_bounces; bounce++) {
				event_pool.record(&event_desc_trace[bounce]);
				kernel_trace->execute(bounce);

				event_pool.record(&event_desc_sort[bounce]);
				kernel_sort.execute(bounce, path_sample_index);

				if (scene.has_diffuse) {
					event_pool.record(&event_desc_material_diffuse[bounce]);
					kernel_material_diffuse.execute(bounce, path_sample_index);
				}
				if (scene.has_plastic) {
					event_pool.record(&event_desc_material_plastic[bounce]);
					kernel_material_plastic.execute(bounce, path_sample_index);
				}
				if (scene.has_pbr_metallic_roughness) {
					kernel_material_pbr_metallic_roughness.execute(bounce, path_sample_index);
				}
				if (scene.has_dielectric) {
					event_pool.record(&event_desc_material_dielectric[bounce]);
					kernel_material_dielectric.execute(bounce, path_sample_index);
				}
				if (scene.has_conductor) {
					event_pool.record(&event_desc_material_conductor[bounce]);
					kernel_material_conductor.execute(bounce, path_sample_index);
				}

				if (scene.has_lights && gpu_config.enable_next_event_estimation) {
					event_pool.record(&event_desc_shadow_trace[bounce]);
					kernel_trace_shadow->execute(bounce);
				}
			}

			pixels_left -= batch_size;

			if (pixels_left > 0) {
				pinned_buffer_sizes->reset(Math::min(batch_size, pixels_left));
				global_buffer_sizes.set_value(*pinned_buffer_sizes);
			}
		}

		if (!gpu_config.enable_svgf) {
			event_pool.record(&event_desc_accumulate);
			// Counter collection intentionally moves the camera between render
			// frames. Do not average unrelated views into the presentation buffer;
			// only accumulate the samples that belong to this camera frame. This
			// affects display output only--the traversal counters were collected by
			// the path kernels above and remain cumulative across counter frames.
			const float accumulation_sample_count = experiment_state == ExperimentState::COLLECTING_COUNTERS
				? float(local_sample + 1) : float(path_sample_index);
			kernel_accumulate.execute(accumulation_sample_count);
			// Accumulation and this clear must stay ordered with the path kernels.
			aovs_clear_to_zero(nullptr);
		}
	}

	if (experiment_state == ExperimentState::COLLECTING_COUNTERS) {
		if (bvh_counter_dumped + 1 >= cpu_config.counter_collection_render_frames()) {
			CUDACALL(cuStreamSynchronize(nullptr));
			if (cpu_config.enable_bounce_ray_count_dump) {
				write_bounce_ray_counts_csv();
				experiment_state = ExperimentState::FINISHED;
				experiment_finished = true;
				pinned_buffer_sizes->reset(batch_size);
				global_buffer_sizes.set_value(*pinned_buffer_sizes);
				return;
			}

			bvh_counter_results.resize(bvh_counter_count);
			if (cpu_config.separate_primary_shadow_counters) bvh_counter_shadow_results.resize(bvh_counter_count);
			triangle_counter_results.resize(triangle_counter_count);
			mesh_counter_results.resize(mesh_counter_count);
			CUDAMemory::memcpy<uint64_t>(bvh_counter_results.data(), ptr_bvh_counter, bvh_counter_count);
			if (cpu_config.separate_primary_shadow_counters) {
				CUDAMemory::memcpy<uint64_t>(bvh_counter_shadow_results.data(), ptr_bvh_counter_shadow, bvh_counter_count);
			}
			CUDAMemory::memcpy<uint64_t>(triangle_counter_results.data(), ptr_triangle_counter, triangle_counter_count);
			CUDAMemory::memcpy<uint64_t>(mesh_counter_results.data(), ptr_mesh_counter, mesh_counter_count);

			begin_wide_bvh_measurement();
			// Do not count the final BVH2 counter frame as a BVH8 warm-up frame.
			pinned_buffer_sizes->reset(batch_size);
			global_buffer_sizes.set_value(*pinned_buffer_sizes);
			return;
		}
		else {
			bvh_counter_dumped++;
		}
	}
	
	
	if (gpu_config.enable_svgf) {
		// Temporal reprojection + integration
		event_pool.record(&event_desc_svgf_reproject);
		kernel_svgf_reproject.execute(sample_index);

		CUdeviceptr direct_in    = get_aov(AOVType::RADIANCE_DIRECT)  .framebuffer.ptr;
		CUdeviceptr indirect_in  = get_aov(AOVType::RADIANCE_INDIRECT).framebuffer.ptr;
		CUdeviceptr direct_out   = get_aov(AOVType::RADIANCE_DIRECT)  .accumulator.ptr;
		CUdeviceptr indirect_out = get_aov(AOVType::RADIANCE_INDIRECT).accumulator.ptr;

		if (gpu_config.enable_spatial_variance) {
			// Estimate Variance spatially
			event_pool.record(&event_desc_svgf_variance);
			kernel_svgf_variance.execute(direct_in, indirect_in, direct_out, indirect_out);

			Util::swap(direct_in,   direct_out);
			Util::swap(indirect_in, indirect_out);
		}

		// �-Trous Filter
		for (int i = 0; i < gpu_config.num_atrous_iterations; i++) {
			int step_size = 1 << i;

			event_pool.record(&event_desc_svgf_atrous[i]);
			kernel_svgf_atrous.execute(direct_in, indirect_in, direct_out, indirect_out, step_size);

			// Ping-Pong the Frame Buffers
			Util::swap(direct_in,   direct_out);
			Util::swap(indirect_in, indirect_out);
		}

		event_pool.record(&event_desc_svgf_finalize);
		kernel_svgf_finalize.execute(direct_in, indirect_in);

		if (gpu_config.enable_taa) {
			event_pool.record(&event_desc_taa);

			kernel_taa         .execute(sample_index);
			kernel_taa_finalize.execute();
		}
	}

	event_pool.record(&event_desc_end);

	if (experiment_state == ExperimentState::GU_RENDERING_FRAME) {
		ASSERT(event_pool.num_used >= 2);
		CUDACALL(cuEventSynchronize(event_pool.pool[event_pool.num_used - 1].event));
		const double render_time_ms = CUDAEvent::time_elapsed_between(
			event_pool.pool[0], event_pool.pool[event_pool.num_used - 1]);
		const bool measured_frame = measuringFrame >= cpu_config.fps_warmup_frames;
		if (measured_frame) {
			gu_runtime_sample_times_ms.push_back(gu_runtime_current_sample_ms);
			gu_runtime_contraction_times_ms.push_back(gu_runtime_current_contraction_ms);
			gu_runtime_render_times_ms.push_back(render_time_ms);
		}
		++measuringFrame;
		const uint64_t total_pipeline_frames =
			cpu_config.fps_warmup_frames + cpu_config.fps_measurement_frames;
		if (measuringFrame >= total_pipeline_frames) {
			write_gu_per_frame_pipeline_csv();
			experiment_state = ExperimentState::FINISHED;
			experiment_finished = true;
		} else {
			// Switch back to the preserved source BVH2. The following update/render
			// pair advances the camera only after this frame's full render completed.
			activate_source_bvh2();
			kernel_trace = &kernel_trace_bvh2;
			kernel_trace_shadow = &kernel_trace_shadow_bvh2;
			counter_mode = true;
			CUDAMemory::memset_async(ptr_counter_mode, true, 1, memory_stream);
			gpu_config.num_bounces = cpu_config.counter_collection_bounces;
			invalidated_gpu_config = true;
			experiment_state = ExperimentState::GU_SAMPLING_FRAME;
		}
	}
	else if (experiment_state == ExperimentState::WARMING_UP_FPS) {
		if (++measuringFrame >= cpu_config.fps_warmup_frames) {
			measuringFrame = 0;
			total_frame_time_ms = 0.0;
			experiment_state = ExperimentState::MEASURING_FPS;
		}
	}
	else if (experiment_state == ExperimentState::MEASURING_FPS) {
		ASSERT(event_pool.num_used >= 2);
		CUDACALL(cuEventSynchronize(event_pool.pool[event_pool.num_used - 1].event));
		total_frame_time_ms += CUDAEvent::time_elapsed_between(
			event_pool.pool[0], event_pool.pool[event_pool.num_used - 1]);

		if (++measuringFrame >= cpu_config.fps_measurement_frames) {
			const float segment_fps = total_frame_time_ms > 0.0
				? float(1000.0 * double(cpu_config.fps_measurement_frames) / total_frame_time_ms)
				: 0.0f;
			bool has_more_fps_segments = false;
			if (cpu_config.fps_uniform_quaternion_count > 0) {
				const bool enclosed_grid = cpu_config.use_enclosed_camera_views &&
					scene.enclosed_camera_views.size() > 0;
				const uint64_t rotation_count = uint64_t(cpu_config.fps_uniform_quaternion_count);
				const uint64_t station_count = enclosed_grid
					? uint64_t(scene.enclosed_camera_views.size()) : 1ull;
				fps_rotation_times_ms.push_back(total_frame_time_ms);
				fps_rotation_values.push_back(segment_fps);
				if (enclosed_grid) {
					IO::print("Experiment FPS station S{} rotation B{}: {} ({} frames, {} ms)\n"_sv,
						fps_station_index, fps_rotation_index, segment_fps,
						cpu_config.fps_measurement_frames, total_frame_time_ms);
				} else {
					IO::print("Experiment FPS rotation B{}: {} ({} frames, {} ms)\n"_sv,
						fps_rotation_index, segment_fps, cpu_config.fps_measurement_frames, total_frame_time_ms);
				}

				++fps_rotation_index;
				if (fps_rotation_index >= rotation_count && enclosed_grid) {
					fps_rotation_index = 0;
					++fps_station_index;
				}
				has_more_fps_segments = enclosed_grid
					? fps_station_index < station_count
					: fps_rotation_index < rotation_count;
				if (has_more_fps_segments) {
					measuringFrame = 0;
					total_frame_time_ms = 0.0;
					// A station/rotation pair is an independent timing block. Give every
					// block the same warmup budget before its measured frames.
					experiment_state = cpu_config.fps_warmup_frames > 0
						? ExperimentState::WARMING_UP_FPS : ExperimentState::MEASURING_FPS;
				} else {
					double aggregate_time_ms = 0.0;
					for (double rotation_time_ms : fps_rotation_times_ms) aggregate_time_ms += rotation_time_ms;
					total_frame_time_ms = aggregate_time_ms;
					const uint64_t aggregate_frames = cpu_config.fps_measurement_frames * fps_rotation_values.size();
					experiment_fps = aggregate_time_ms > 0.0
						? float(1000.0 * double(aggregate_frames) / aggregate_time_ms) : 0.0f;
					if (enclosed_grid) {
						for (uint64_t rotation_index = 0; rotation_index < rotation_count; ++rotation_index) {
							double rotation_time_ms = 0.0;
							for (uint64_t station_index = 0; station_index < station_count; ++station_index) {
								rotation_time_ms += fps_rotation_times_ms[size_t(station_index * rotation_count + rotation_index)];
							}
							const uint64_t rotation_frames = cpu_config.fps_measurement_frames * station_count;
							const float rotation_fps = rotation_time_ms > 0.0
								? float(1000.0 * double(rotation_frames) / rotation_time_ms) : 0.0f;
							IO::print("Experiment FPS rotation B{}: {} ({} frames across {} stations, {} ms)\n"_sv,
								rotation_index, rotation_fps, rotation_frames, station_count, rotation_time_ms);
						}
						IO::print("Experiment FPS: {} ({} frames, {} ms; {} stations x {} rotations)\n"_sv,
							experiment_fps, aggregate_frames, aggregate_time_ms, station_count, rotation_count);
					} else {
						IO::print("Experiment FPS: {} ({} frames, {} ms; {} fixed rotations)\n"_sv,
							experiment_fps, aggregate_frames, aggregate_time_ms, fps_rotation_values.size());
					}
				}
			} else {
				experiment_fps = segment_fps;
				IO::print("Experiment FPS: {} ({} frames, {} ms)\n"_sv,
					experiment_fps, cpu_config.fps_measurement_frames, total_frame_time_ms);
			}

			if (cpu_config.fps_uniform_quaternion_count > 0 && has_more_fps_segments) {
				// Reuse the already collapsed BVH and continue directly with the
				// next fixed rotation. The profiler remains active across all segments.
			} else {
			// Persist the authoritative FPS result before ending an Nsight
			// cudaProfilerApi capture. With capture-range-end=stop, report shutdown
			// may otherwise race the CPU-side CSV write that follows cuProfilerStop.
			// This file I/O launches no CUDA work, so the captured kernel range is
			// still exactly the measured render frames.
			write_experiment_fps_csv();
			write_experiment_fps_rotations_csv();
			write_gu_pipeline_csv();
			// The end event synchronized above covers every kernel included in the
			// FPS timing interval. Stop before the post-frame clear below so Nsight
			// contains no later CUDA work.
			if (fps_cuda_profiler_active) {
				CUDACALL(cuProfilerStop());
				fps_cuda_profiler_active = false;
			}
			experiment_state = ExperimentState::FINISHED;
			experiment_finished = true;
			}
		}
	}

	// Reset buffer sizes to default for next frame
	pinned_buffer_sizes->reset(batch_size);
	global_buffer_sizes.set_value(*pinned_buffer_sizes);

	// Non-SVGF samples are cleared immediately after their independent
	// accumulation. Keep this final clear for SVGF and as a harmless reset.
	aovs_clear_to_zero();

	// If a pixel query was previously pending, it has just been resolved in the current frame
	if (pixel_query_status == PixelQueryStatus::PENDING) {
		pixel_query_status =  PixelQueryStatus::OUTPUT_READY;
	}
}

void Pathtracer::render_gui() {
	if (ImGui::CollapsingHeader("Integrator", ImGuiTreeNodeFlags_DefaultOpen)) {
		invalidated_gpu_config |= ImGui::SliderInt("Num Bounces", &gpu_config.num_bounces, 0, MAX_BOUNCES);
		if (ImGui::InputInt("Rays / Pixel / Frame", &cpu_config.rays_per_pixel_per_frame)) {
			cpu_config.rays_per_pixel_per_frame = Math::max(cpu_config.rays_per_pixel_per_frame, 1);
			sample_index = 0;
		}

		invalidated_gpu_config |= ImGui::Checkbox("NEE", &gpu_config.enable_next_event_estimation);
		invalidated_gpu_config |= ImGui::Checkbox("MIS", &gpu_config.enable_multiple_importance_sampling);

		invalidated_gpu_config |= ImGui::Checkbox("Russian Roulete", &gpu_config.enable_russian_roulette);
	}

	if (ImGui::CollapsingHeader("Auxilary AOVs", ImGuiTreeNodeFlags_DefaultOpen)) {
		invalidated_aovs |= aov_render_gui_checkbox(AOVType::ALBEDO,   "Albedo");
		invalidated_aovs |= aov_render_gui_checkbox(AOVType::NORMAL,   "Normal");
		invalidated_aovs |= aov_render_gui_checkbox(AOVType::POSITION, "Position");
	}

	if (ImGui::CollapsingHeader("SVGF")) {
		if (ImGui::Checkbox("Enable", &gpu_config.enable_svgf)) {
			if (gpu_config.enable_svgf) {
				svgf_init();
			} else {
				svgf_free();
			}
			invalidated_gpu_config = true;
		}

		invalidated_gpu_config |= ImGui::Checkbox("Spatial Variance", &gpu_config.enable_spatial_variance);
		invalidated_gpu_config |= ImGui::Checkbox("TAA",              &gpu_config.enable_taa);

		invalidated_gpu_config |= ImGui::SliderInt("A Trous iterations", &gpu_config.num_atrous_iterations, 0, MAX_ATROUS_ITERATIONS);

		invalidated_gpu_config |= ImGui::SliderFloat("Alpha colour", &gpu_config.alpha_colour, 0.0f, 1.0f);
		invalidated_gpu_config |= ImGui::SliderFloat("Alpha moment", &gpu_config.alpha_moment, 0.0f, 1.0f);
	}
}
