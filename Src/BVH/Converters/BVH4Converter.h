#pragma once
#include "BVHConverter.h"
#include "Config.h"

struct BVH4Converter final : BVHConverter {
	      BVH4 & bvh4;
	const BVH2 & bvh2;

	Array<uint64_t> counter;
	bool counterCollapse = false;
	float counterCostLambda = 1.0f;
	CounterCostMode counterCostMode = CounterCostMode::ADDITIVE;
	int counterCollapseMaxDepth = -1;
	bool legacyCounterPrimitiveCost = true;
	// TLAS traversal consumes exactly one mesh per leaf. Disable subtree leaf
	// merging for TLAS conversion while retaining it for triangle BLASes.
	bool allowLeafMerging = true;

	BVH4Converter(BVH4 & bvh4, const BVH2 & bvh2) : bvh4(bvh4), bvh2(bvh2) { }

	// Preserve the historical BVH4 path: Wald-style top-down greedy collapse.
	void convert() override;
	void convert_greedy();
	// Ylitie-style bottom-up dynamic-programming collapse with four children.
	void convert_dp();

private:
	static constexpr int MAX_CHILDREN = 4;
	static constexpr int DECISION_COUNT = MAX_CHILDREN - 1;

	struct Decision {
		enum struct Type : char {
			LEAF,
			INTERNAL,
			DISTRIBUTE
		} type;

		char distribute_left = INVALID;
		char distribute_right = INVALID;
		float cost = 0.0f;
	};

	Array<Decision> decisions;
	Array<int> nodeDepths;
	double rootSurfaceArea = 0.0;
	double inverseRootCounter = 0.0;

	float counter_visit_cost(int node_index) const;
	float combine_counter_cost(int node_index, float surface_cost, bool use_counter) const;
	bool counter_enabled_at_depth(int depth) const;
	void calculate_depths(int node_index, int depth);

	void initialize_binary_nodes();
	void collapse_greedy(int node_index);

	int calculate_cost(int node_index, int depth);
	void get_children(int node_index, int children[MAX_CHILDREN], int & child_count, int decision_index);
	int append_primitives(int node_index);
	void collapse_dp(int node_index);

	void set_child(int node_index, int slot, const AABB & aabb, int index, int count);
	void invalidate_child(int node_index, int slot);
	void initialize_root_trampoline();
	int calculate_max_stack_entries(int node_index) const;
	void print_stack_requirement(StringView method) const;
};
