import json
import random
import time
from datetime import datetime
from itertools import combinations
from z3 import Int, If, Or, Solver, unsat
from neural_proposer import NeuralProposer


def build_zero_one_vectors(n_wires):
    total_cases = 1 << n_wires
    vectors = [0] * n_wires
    for case_idx in range(total_cases):
        for wire in range(n_wires):
            if (case_idx >> wire) & 1:
                vectors[wire] |= (1 << case_idx)
    return vectors, (1 << total_cases) - 1


def evaluate_network_bitwise(network, base_vectors, mask):
    w = list(base_vectors)
    for i, j in network:
        wi, wj = w[i], w[j]
        w[i] = wi & wj
        w[j] = wi | wj

    unsorted_mask = 0
    for k in range(len(w) - 1):
        unsorted_mask |= (w[k] & ~w[k + 1]) & mask
    return unsorted_mask.bit_count()


def schedule_parallel_layers(n_wires, network):
    """حساب العمق المتوازي (عدد دورات المعالج) وتجميع البوابات المستقلة في طبقات"""
    wire_time = [0] * n_wires
    layer_map = {}
    for i, j in network:
        stage = max(wire_time[i], wire_time[j]) + 1
        wire_time[i] = stage
        wire_time[j] = stage
        layer_map.setdefault(stage, []).append((i, j))

    depth = max(wire_time) if wire_time else 0
    layers = [layer_map[s] for s in range(1, depth + 1)]
    return depth, layers


def render_ascii_circuit(n_wires, layers):
    """رسم مخطط هندسي يوضح البوابات التي تعمل بالتوازي في كل دورة معالج"""
    grid = [f"w{w}: " for w in range(n_wires)]
    for stage_idx, stage_gates in enumerate(layers):
        cols = [["─"] * n_wires for _ in range(len(stage_gates))]
        for g_idx, (i, j) in enumerate(stage_gates):
            cols[g_idx][i] = "●"
            cols[g_idx][j] = "●"
            for mid in range(i + 1, j):
                cols[g_idx][mid] = "│"
        for w in range(n_wires):
            segment = "".join(cols[g][w] for g in range(len(stage_gates)))
            sep = "─╂─" if stage_idx < len(layers) - 1 else "─"
            grid[w] += segment + sep
    return "\n".join("   " + line for line in grid)


def verify_sorting_network_z3(n_wires, network):
    wires = [Int(f'x{i}') for i in range(n_wires)]
    for i, j in network:
        a, b = wires[i], wires[j]
        wires[i] = If(a > b, b, a)
        wires[j] = If(a > b, a, b)

    not_sorted = Or([wires[k] > wires[k + 1] for k in range(n_wires - 1)])
    solver = Solver()
    solver.add(not_sorted)
    return solver.check() == unsat


def get_symmetry_prefix(n_wires):
    return [(i, i + 1) for i in range(0, n_wires - 1, 2)]


def mutate_tail(tail, all_pairs):
    child = list(tail)
    r = random.random()
    if r < 0.55:
        idx = random.randrange(len(child))
        child[idx] = random.choice(all_pairs)
    elif r < 0.88 and len(child) >= 2:
        idx = random.randrange(len(child) - 1)
        child[idx], child[idx + 1] = child[idx + 1], child[idx]
    else:
        for _ in range(2):
            idx = random.randrange(len(child))
            child[idx] = random.choice(all_pairs)
    return child


def discover_optimal_parallel_network(n_wires, target_gates, target_depth, neural_seed=None, pop_size=380, max_gens=3500):
    start_time = time.perf_counter()
    all_pairs = list(combinations(range(n_wires), 2))
    prefix = get_symmetry_prefix(n_wires)
    tail_len = target_gates - len(prefix)

    base_vectors, mask = build_zero_one_vectors(n_wires)
    population = [
        [random.choice(all_pairs) for _ in range(tail_len)]
        for _ in range(pop_size)
    ]

    if neural_seed and len(neural_seed) > len(prefix):
        population[0] = neural_seed[len(prefix):len(prefix) + tail_len]

    best_proven_net = None
    best_proven_depth = 999

    for gen in range(1, max_gens + 1):
        scored = []
        for tail in population:
            net = prefix + tail
            failures = evaluate_network_bitwise(net, base_vectors, mask)
            depth, _ = schedule_parallel_layers(n_wires, net)
            scored.append((failures, depth, tail))

        scored.sort(key=lambda item: (item[0], item[1]))
        best_failures, best_depth, best_tail = scored[0]

        # بحث محلي مزدوج: يقلل الأخطاء أولاً ثم يضغط العمق المتوازي (Parallel Depth Compression)
        candidate = list(best_tail)
        for _ in range(35):
            trial = mutate_tail(candidate, all_pairs)
            trial_net = prefix + trial
            f = evaluate_network_bitwise(trial_net, base_vectors, mask)
            d, _ = schedule_parallel_layers(n_wires, trial_net)
            if (f, d) <= (best_failures, best_depth):
                candidate = trial
                best_failures, best_depth = f, d
                if best_failures == 0 and best_depth <= target_depth:
                    break
        best_tail = candidate

        if best_failures == 0:
            candidate_net = prefix + best_tail
            if best_depth < best_proven_depth and verify_sorting_network_z3(n_wires, candidate_net):
                best_proven_net = candidate_net
                best_proven_depth = best_depth
                if best_proven_depth <= target_depth:
                    elapsed = time.perf_counter() - start_time
                    layers = schedule_parallel_layers(n_wires, best_proven_net)[1]
                    return best_proven_net, best_proven_depth, layers, gen, elapsed

        if gen % 500 == 0:
            elites = [item[2] for item in scored[:20]]
            population = elites + [
                [random.choice(all_pairs) for _ in range(tail_len)]
                for _ in range(pop_size - 20)
            ]
            continue

        elites = [item[2] for item in scored[:35]]
        next_gen = [best_tail] + elites[:34]
        while len(next_gen) < pop_size:
            p1, p2 = random.sample(elites, 2)
            cut = random.randint(1, tail_len - 1)
            child = p1[:cut] + p2[cut:]
            next_gen.append(mutate_tail(child, all_pairs))
        population = next_gen

    if best_proven_net is not None:
        elapsed = time.perf_counter() - start_time
        layers = schedule_parallel_layers(n_wires, best_proven_net)[1]
        return best_proven_net, best_proven_depth, layers, max_gens, elapsed

    raise RuntimeError(f"لم يكتمل اكتشاف شبكة {n_wires} عناصر ضمن الحد الأقصى.")


def export_c_code(discoveries):
    """توليد كود C أصيل مرتب حسب مراحل التوازي لخطوط أنابيب المعالج (CPU Pipelines)"""
    lines = [
        "/* تم توليد هذا الملف آلياً بواسطة مختبر NeuroSymbolic-Algo-Lab v2.0 */",
        "/* البوابات مجمعة حسب دورات التوازي (Parallel Stages) لتعظيم سرعة المعالج */",
        "#define CAS(a, b) do { int t = (a); if (t > (b)) { (a) = (b); (b) = t; } } while (0)\n"
    ]
    for item in discoveries:
        n = item["n_wires"]
        depth = item["parallel_depth"]
        layers = item["parallel_layers"]
        lines.append(f"static inline void sort_{n}_parallel_proven(int *arr) {{ /* Depth: {depth} cycles */")
        for stage_idx, stage_gates in enumerate(layers, start=1):
            gates_str = " ".join(f"CAS(arr[{i}], arr[{j}]);" for i, j in stage_gates)
            lines.append(f"    /* Stage {stage_idx} */ {gates_str}")
        lines.append("}\n")
    with open("proven_algorithms.c", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    proposer = NeuralProposer()
    mode = "Hybrid Neural-Symbolic (GitHub Models Connected)" if proposer.is_connected() else "Multi-Objective Pareto Symbolic Engine v2.0"

    print("=" * 76)
    print(f"🧠 مختبر الاكتشاف العصبي-الرمزي | الوضع: {mode}")
    print("=" * 76)

    # (عدد العناصر، الحد الأدنى للبوابات، الحد الأدنى لدورات التوازي)
    benchmarks = [
        (4, 5, 3),
        (5, 9, 5),
        (6, 12, 5),
        (7, 16, 6)
    ]

    discoveries = []
    for n, gates, target_depth in benchmarks:
        print(f"\n🔬 البحث متعدد الأهداف لـ {n} عناصر ({gates} بوابة | عمق مستهدف: {target_depth} دورات)...")
        seed = proposer.propose_network_seed(n, gates)
        net, depth, layers, gen, elapsed = discover_optimal_parallel_network(
            n, gates, target_depth, neural_seed=seed
        )
        print(f"   ✅ تم الإثبات الرياضي (Z3) في الجيل {gen} خلال {elapsed:.3f} ثانية!")
        print(f"   ⚡ النتيجة: {gates} بوابات في {depth} دورات متوازية فقط (منظمة في {len(layers)} مراحل):")
        print(render_ascii_circuit(n, layers))

        discoveries.append({
            "n_wires": n,
            "gate_count": gates,
            "parallel_depth": depth,
            "generations": gen,
            "discovery_seconds": round(elapsed, 4),
            "verified_by": "Z3-Theorem-Prover",
            "timestamp": datetime.now().isoformat(),
            "parallel_layers": layers
        })

    with open("discovered_algorithms.json", "w", encoding="utf-8") as f:
        json.dump(discoveries, f, indent=2, ensure_ascii=False)
    export_c_code(discoveries)

    print("\n" + "=" * 76)
    print("📦 تم تحديث قاعدة البيانات العلمية: discovered_algorithms.json")
    print("⚡ تم توليد كود C المتوازي: proven_algorithms.c")
    print("=" * 76)


if __name__ == "__main__":
    main()