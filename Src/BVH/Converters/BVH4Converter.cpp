#include "BVH4Converter.h"

#include <cmath>
#include <limits>

#include "Core/IO.h"

void BVH4Converter::set_child(int node_index, int slot, const AABB & aabb, int index, int count) {
	BVHNode4 & node = bvh4.nodes[node_index];
	node.aabb_min_x[slot] = aabb.min.x;
	node.aabb_min_y[slot] = aabb.min.y;
	node.aabb_min_z[slot] = aabb.min.z;
	node.aabb_max_x[slot] = aabb.max.x;
	node.aabb_max_y[slot] = aabb.max.y;
	node.aabb_max_z[slot] = aabb.max.z;
	node.get_index(slot) = index;
	node.get_count(slot) = count;
}

void BVH4Converter::invalidate_child(int node_index, int slot) {
	bvh4.nodes[node_index].get_index(slot) = INVALID;
	bvh4.nodes[node_index].get_count(slot) = INVALID;
}

void BVH4Converter::initialize_root_trampoline() {
	// BVH4 traversal starts from packed value 1, i.e. node 1 / slot 0.
	ASSERT(bvh4.nodes.size() > 1);
	for (int slot = 0; slot < MAX_CHILDREN; ++slot) invalidate_child(1, slot);
	bvh4.nodes[1].get_index(0) = 0;
	bvh4.nodes[1].get_count(0) = 0;
}

int BVH4Converter::calculate_max_stack_entries(int node_index) const {
	const BVHNode4 & node = bvh4.nodes[node_index];
	const int child_count = node.get_child_count();
	int maximum = child_count;
	for (int slot = 0; slot < child_count; ++slot) {
		if (node.get_count(slot) > 0) continue;
		const int child_index = node.get_index(slot);
		ASSERT(child_index >= 0 && child_index < int(bvh4.nodes.size()));
		// A ray may descend into this child while every sibling remains pending.
		maximum = Math::max(maximum,
			child_count - 1 + calculate_max_stack_entries(child_index));
	}
	return maximum;
}

void BVH4Converter::print_stack_requirement(StringView method) const {
	const int required_entries = calculate_max_stack_entries(0);
	IO::print("BVH4 {} conservative traversal-stack requirement: {} / {} entries.\n"_sv,
		method, required_entries, BVH4_STACK_SIZE);
	if (required_entries > BVH4_STACK_SIZE) {
		IO::print("ERROR: BVH4 traversal stack is too small for the converted tree.\n"_sv);
		IO::exit(1);
	}
}

float BVH4Converter::counter_visit_cost(int node_index) const {
	if (inverseRootCounter == 0.0) return 0.0f;
	double probability = double(counter[node_index]) * inverseRootCounter;
	ASSERT(std::isfinite(probability));
	probability = Math::clamp(probability, 0.0, 1.0);
	return float(rootSurfaceArea * probability);
}

float BVH4Converter::combine_counter_cost(int node_index, float surface_cost, bool use_counter) const {
	if (!use_counter) return surface_cost;
	const float measured_cost = counterCostLambda * counter_visit_cost(node_index);
	switch (counterCostMode) {
		case CounterCostMode::ADDITIVE:     return surface_cost + measured_cost;
		case CounterCostMode::COUNTER_ONLY: return counter[node_index] > 0 ? measured_cost : surface_cost;
		case CounterCostMode::MAXIMUM:      return Math::max(surface_cost, measured_cost);
		default: ASSERT_UNREACHABLE();       return surface_cost;
	}
}

bool BVH4Converter::counter_enabled_at_depth(int depth) const {
	return counterCollapse && (counterCollapseMaxDepth < 0 || depth < counterCollapseMaxDepth);
}

void BVH4Converter::calculate_depths(int node_index, int depth) {
	nodeDepths[node_index] = depth;
	const BVHNode2 & node = bvh2.nodes[node_index];
	if (node.is_leaf()) return;
	calculate_depths(node.left, depth + 1);
	calculate_depths(node.left + 1, depth + 1);
}

void BVH4Converter::initialize_binary_nodes() {
	bvh4.indices = bvh2.indices;
	bvh4.nodes.clear();
	bvh4.nodes.resize(bvh2.nodes.size());

	for (size_t node_index = 0; node_index < bvh2.nodes.size(); ++node_index) {
		if (node_index == 1 || bvh2.nodes[node_index].is_leaf()) continue;
		const BVHNode2 & node = bvh2.nodes[node_index];
		for (int slot = 0; slot < 2; ++slot) {
			const int child_index = node.left + slot;
			const BVHNode2 & child = bvh2.nodes[child_index];
			set_child(int(node_index), slot, child.aabb,
				child.is_leaf() ? child.first : child_index,
				child.is_leaf() ? child.count : 0);
		}
		for (int slot = 2; slot < MAX_CHILDREN; ++slot) invalidate_child(int(node_index), slot);
	}

	if (bvh2.nodes[0].is_leaf()) {
		set_child(0, 0, bvh2.nodes[0].aabb, bvh2.nodes[0].first, bvh2.nodes[0].count);
		for (int slot = 1; slot < MAX_CHILDREN; ++slot) invalidate_child(0, slot);
	}
	initialize_root_trampoline();
}

void BVH4Converter::convert() {
	convert_greedy();
}

void BVH4Converter::convert_greedy() {
	if (bvh2.nodes.size() < 2) {
		IO::print("ERROR: BVH4 converter requires the root trampoline node!\n"_sv);
		IO::exit(1);
	}
	if (counterCollapse) ASSERT(counter.size() == bvh2.nodes.size());

	initialize_binary_nodes();
	nodeDepths.resize(bvh2.nodes.size());
	calculate_depths(0, 0);
	if (!bvh2.nodes[0].is_leaf()) collapse_greedy(0);
	print_stack_requirement("Wald"_sv);
}

void BVH4Converter::collapse_greedy(int node_index) {
	BVHNode4 & node = bvh4.nodes[node_index];
	const bool use_counter = counter_enabled_at_depth(nodeDepths[node_index]);

	while (true) {
		const int child_count = node.get_child_count();
		int selected_slot = INVALID;
		float selected_heuristic = -std::numeric_limits<float>::infinity();
		float selected_surface_share = -std::numeric_limits<float>::infinity();

		for (int slot = 0; slot < child_count; ++slot) {
			if (node.is_leaf(slot)) continue;
			const int child_index = node.get_index(slot);
			const int grandchild_count = bvh4.nodes[child_index].get_child_count();
			if (child_count + grandchild_count - 1 > MAX_CHILDREN) continue;

			const float parent_area = bvh2.nodes[node_index].aabb.surface_area();
			const float surface_share = parent_area > 0.0f
				? bvh2.nodes[child_index].aabb.surface_area() / parent_area : 0.0f;
			float heuristic = surface_share;
			if (use_counter) {
				const uint64_t parent_counter = counter[node_index];
				const uint64_t child_counter = counter[child_index];
				const float traversal_share = parent_counter > 0
					? float(double(child_counter) / double(parent_counter)) : 0.0f;
				switch (counterCostMode) {
					case CounterCostMode::ADDITIVE:
						heuristic = surface_share + counterCostLambda * traversal_share;
						break;
					case CounterCostMode::COUNTER_ONLY:
						heuristic = parent_counter > 0 && child_counter > 0
							? counterCostLambda * traversal_share : surface_share;
						break;
					case CounterCostMode::MAXIMUM:
						heuristic = parent_counter > 0
							? Math::max(surface_share, counterCostLambda * traversal_share) : surface_share;
						break;
					default: ASSERT_UNREACHABLE();
				}
			}

			const bool counter_tie = use_counter && counterCostMode == CounterCostMode::COUNTER_ONLY &&
				heuristic == selected_heuristic && surface_share > selected_surface_share;
			if (selected_slot == INVALID || heuristic > selected_heuristic || counter_tie) {
				selected_slot = slot;
				selected_heuristic = heuristic;
				selected_surface_share = surface_share;
			}
		}

		if (selected_slot == INVALID) break;
		const BVHNode4 selected_child = bvh4.nodes[node.get_index(selected_slot)];
		const int child_count_before = node.get_child_count();
		const int selected_child_count = selected_child.get_child_count();
		for (int child_slot = 0; child_slot < selected_child_count; ++child_slot) {
			const int destination = child_slot == 0 ? selected_slot : child_count_before + child_slot - 1;
			AABB child_aabb;
			child_aabb.min = Vector3(selected_child.aabb_min_x[child_slot], selected_child.aabb_min_y[child_slot], selected_child.aabb_min_z[child_slot]);
			child_aabb.max = Vector3(selected_child.aabb_max_x[child_slot], selected_child.aabb_max_y[child_slot], selected_child.aabb_max_z[child_slot]);
			set_child(node_index, destination, child_aabb,
				selected_child.get_index(child_slot), selected_child.get_count(child_slot));
		}
	}

	for (int slot = 0; slot < node.get_child_count(); ++slot) {
		if (!node.is_leaf(slot)) collapse_greedy(node.get_index(slot));
	}
}

int BVH4Converter::calculate_cost(int node_index, int depth) {
	const BVHNode2 & node = bvh2.nodes[node_index];
	const bool use_counter = counter_enabled_at_depth(depth);
	if (node.is_leaf()) {
		const float leaf_cost = combine_counter_cost(node_index, node.aabb.surface_area(), use_counter);
		for (int i = 0; i < DECISION_COUNT; ++i) {
			Decision & decision = decisions[node_index * DECISION_COUNT + i];
			decision.type = Decision::Type::LEAF;
			decision.cost = leaf_cost;
		}
		return node.count;
	}

	const int primitive_count = calculate_cost(node.left, depth + 1) + calculate_cost(node.left + 1, depth + 1);
	{
		const float primitive_factor = use_counter && legacyCounterPrimitiveCost ? 1.0f : float(primitive_count);
		const float leaf_cost = allowLeafMerging && primitive_count <= 3
			? primitive_factor * combine_counter_cost(node_index, node.aabb.surface_area(), use_counter)
			: std::numeric_limits<float>::infinity();
		float distribute_cost = std::numeric_limits<float>::infinity();
		char distribute_left = INVALID;
		char distribute_right = INVALID;
		for (int k = 0; k < DECISION_COUNT; ++k) {
			const float candidate = decisions[node.left * DECISION_COUNT + k].cost +
				decisions[(node.left + 1) * DECISION_COUNT + (DECISION_COUNT - 1 - k)].cost;
			if (candidate < distribute_cost) {
				distribute_cost = candidate;
				distribute_left = char(k);
				distribute_right = char(DECISION_COUNT - 1 - k);
			}
		}
		Decision & decision = decisions[node_index * DECISION_COUNT];
		const float internal_cost = distribute_cost + combine_counter_cost(node_index, node.aabb.surface_area(), use_counter);
		decision.type = leaf_cost < internal_cost ? Decision::Type::LEAF : Decision::Type::INTERNAL;
		decision.cost = Math::min(leaf_cost, internal_cost);
		decision.distribute_left = distribute_left;
		decision.distribute_right = distribute_right;
	}

	for (int i = 1; i < DECISION_COUNT; ++i) {
		Decision decision = decisions[node_index * DECISION_COUNT + i - 1];
		for (int k = 0; k < i; ++k) {
			const float candidate = decisions[node.left * DECISION_COUNT + k].cost +
				decisions[(node.left + 1) * DECISION_COUNT + (i - k - 1)].cost;
			if (candidate < decision.cost) {
				decision.type = Decision::Type::DISTRIBUTE;
				decision.cost = candidate;
				decision.distribute_left = char(k);
				decision.distribute_right = char(i - k - 1);
			}
		}
		decisions[node_index * DECISION_COUNT + i] = decision;
	}
	return primitive_count;
}

void BVH4Converter::get_children(int node_index, int children[MAX_CHILDREN], int & child_count, int decision_index) {
	const BVHNode2 & node = bvh2.nodes[node_index];
	if (node.is_leaf()) {
		children[child_count++] = node_index;
		return;
	}
	const Decision & decision = decisions[node_index * DECISION_COUNT + decision_index];
	ASSERT(decision.distribute_left >= 0 && decision.distribute_left < DECISION_COUNT);
	ASSERT(decision.distribute_right >= 0 && decision.distribute_right < DECISION_COUNT);
	if (decisions[node.left * DECISION_COUNT + decision.distribute_left].type == Decision::Type::DISTRIBUTE)
		get_children(node.left, children, child_count, decision.distribute_left);
	else
		children[child_count++] = node.left;
	if (decisions[(node.left + 1) * DECISION_COUNT + decision.distribute_right].type == Decision::Type::DISTRIBUTE)
		get_children(node.left + 1, children, child_count, decision.distribute_right);
	else
		children[child_count++] = node.left + 1;
}

int BVH4Converter::append_primitives(int node_index) {
	const BVHNode2 & node = bvh2.nodes[node_index];
	if (node.is_leaf()) {
		for (unsigned i = 0; i < node.count; ++i) bvh4.indices.push_back(bvh2.indices[node.first + i]);
		return node.count;
	}
	return append_primitives(node.left) + append_primitives(node.left + 1);
}

void BVH4Converter::collapse_dp(int node_index) {
	int children[MAX_CHILDREN] = { INVALID, INVALID, INVALID, INVALID };
	int child_count = 0;
	get_children(node_index, children, child_count, 0);
	ASSERT(child_count > 0 && child_count <= MAX_CHILDREN);

	for (int slot = 0; slot < child_count; ++slot) {
		const int child_index = children[slot];
		const Decision & child_decision = decisions[child_index * DECISION_COUNT];
		if (child_decision.type == Decision::Type::LEAF) {
			const int first = int(bvh4.indices.size());
			const int count = append_primitives(child_index);
			ASSERT(count > 0 && count <= 3);
			set_child(node_index, slot, bvh2.nodes[child_index].aabb, first, count);
		} else {
			set_child(node_index, slot, bvh2.nodes[child_index].aabb, child_index, 0);
		}
	}
	for (int slot = child_count; slot < MAX_CHILDREN; ++slot) invalidate_child(node_index, slot);
	for (int slot = 0; slot < child_count; ++slot) {
		const int child_index = children[slot];
		if (decisions[child_index * DECISION_COUNT].type == Decision::Type::INTERNAL) collapse_dp(child_index);
	}
}

void BVH4Converter::convert_dp() {
	if (bvh2.nodes.size() < 2) {
		IO::print("ERROR: BVH4 DP converter requires the root trampoline node!\n"_sv);
		IO::exit(1);
	}
	if (counterCollapse) ASSERT(counter.size() == bvh2.nodes.size());
	bvh4.nodes.clear();
	bvh4.nodes.resize(bvh2.nodes.size());
	bvh4.indices.clear();
	bvh4.indices.reserve(bvh2.indices.size());
	decisions.resize(bvh2.nodes.size() * DECISION_COUNT);
	if (counterCollapse) {
		rootSurfaceArea = double(bvh2.nodes[0].aabb.surface_area());
		inverseRootCounter = counter[0] > 0 ? 1.0 / double(counter[0]) : 0.0;
	}
	calculate_cost(0, 0);
	if (bvh2.nodes[0].is_leaf()) {
		const int count = append_primitives(0);
		set_child(0, 0, bvh2.nodes[0].aabb, 0, count);
		for (int slot = 1; slot < MAX_CHILDREN; ++slot) invalidate_child(0, slot);
	} else {
		collapse_dp(0);
	}
	initialize_root_trampoline();
	ASSERT(bvh4.indices.size() == bvh2.indices.size());
	print_stack_requirement("Ylitie"_sv);
}
