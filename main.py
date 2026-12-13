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


def sanitize_tail(tail, prefix_last, all_pairs):
    """إزالة أي بوابتين متطابقتين متتاليتين لأن تكرارهما عقيم رياضياً"""
    prev = prefix_last
    for idx, gate in enumerate(tail):
        if gate == prev:
            alt = random.choice(all_pairs)
            while alt == prev:
                alt = random.choice(all_pairs)
            tail[idx] = alt
            prev = alt
        else:
            prev = gate
    return tail


def mutate_tail(tail, prefix_last, all_pairs):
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
    return sanitize_tail(child, prefix_last, all_pairs)


def compress_parallel_depth(n_wires, prefix, tail, base_vectors, mask, target_depth, steps=350):
    """الطور الثاني: إعادة ترتيب البوابات مع الحفاظ على 0 أخطاء لضغط دورات المعالج"""
    all_pairs = list(combinations(range(n_wires), 2))
    prefix_last = prefix[-1]
    best_tail = list(tail)
    best_depth, _ = schedule_parallel_layers(n_wires, prefix + best_tail)

    for _ in range(steps):
        if best_depth <= target_depth:
            break
        trial = mutate_tail(best_tail, prefix_last, all_pairs)
        trial_net = prefix + trial
        if evaluate_network_bitwise(trial_net, base_vectors, mask) == 0:
            d, _ = schedule_parallel_layers(n_wires, trial_net)
            if d <= best_depth:
                best_tail = trial
                best_depth = d

    return best_tail, best_depth


def discover_optimal_parallel_network(n_wires, target_gates, target_depth, neural_seed=None, pop_size=360, max_gens=6000):
    start_time = time.perf_counter()
    all_pairs = list(combinations(range(n_wires), 2))
    prefix = get_symmetry_prefix(n_wires)
    prefix_last = prefix[-1]
    tail_len = target_gates - len(prefix)

    base_vectors, mask = build_zero_one_vectors(n_wires)
    population = [
        sanitize_tail([random.choice(all_pairs) for _ in range(tail_len)], prefix_last, all_pairs)
        for _ in range(pop_size)
    ]

    if neural_seed and len(neural_seed) > len(prefix):
        population[0] = sanitize_tail(neural_seed[len(prefix):len(prefix) + tail_len], prefix_last, all_pairs)

    best_proven_net = None
    best_proven_depth = 999
    global_best_failures = 999
    stagnation_gens = 0
    restarts = 0

    for gen in range(1, max_gens + 1):
        # الطور الأول: تقييم سريع للأخطاء فقط دون عبء جدولة الطبقات
        scored = []
        for tail in population:
            failures = evaluate_network_bitwise(prefix + tail, base_vectors, mask)
            scored.append((failures, tail))

        scored.sort(key=lambda item: item[0])
        best_failures, best_tail = scored[0]

        # بحث محلي سريع على أفضل فرد
        candidate = list(best_tail)
        for _ in range(30):
            trial = mutate_tail(candidate, prefix_last, all_pairs)
            f = evaluate_network_bitwise(prefix + trial, base_vectors, mask)
            if f <= best_failures:
                candidate = trial
                best_failures = f
                if best_failures == 0:
                    break
        best_tail = candidate

        if best_failures < global_best_failures:
            global_best_failures = best_failures
            stagnation_gens = 0
        else:
            stagnation_gens += 1

        # الطور الثاني: عند الوصول إلى 0 أخطاء، نضغط العمق المتوازي ونبرهن عبر Z3
        if best_failures == 0:
            compressed_tail, depth = compress_parallel_depth(
                n_wires, prefix, best_tail, base_vectors, mask, target_depth
            )
            candidate_net = prefix + compressed_tail
            if depth < best_proven_depth and verify_sorting_network_z3(n_wires, candidate_net):
                best_proven_net = candidate_net
                best_proven_depth = depth
                if best_proven_depth <= target_depth:
                    elapsed = time.perf_counter() - start_time
                    layers = schedule_parallel_layers(n_wires, best_proven_net)[1]
                    return best_proven_net, best_proven_depth, layers, gen, elapsed

            # إذا وصلنا لـ 0 أخطاء بعمق أكبر بدرجة واحدة، نعيد التشغيل للبحث عن عمق أقل
            stagnation_gens = 140

        # كسر الفخ المحلي: هدم كامل وإعادة بناء عند الركود
        if stagnation_gens >= 140:
            restarts += 1
            stagnation_gens = 0
            global_best_failures = 999
            population = [
                sanitize_tail([random.choice(all_pairs) for _ in range(tail_len)], prefix_last, all_pairs)
                for _ in range(pop_size)
            ]
            continue

        elites = [item[1] for item in scored[:35]]
        next_gen = [best_tail] + elites[:34]
        while len(next_gen) < pop_size:
            p1, p2 = random.sample(elites, 2)
            cut = random.randint(1, tail_len - 1)
            child = sanitize_tail(p1[:cut] + p2[cut:], prefix_last, all_pairs)
            next_gen.append(mutate_tail(child, prefix_last, all_pairs))
        population = next_gen

    if best_proven_net is not None:
        elapsed = time.perf_counter() - start_time
        layers = schedule_parallel_layers(n_wires, best_proven_net)[1]
        return best_proven_net, best_proven_depth, layers, max_gens, elapsed

    raise RuntimeError(f"لم يكتمل اكتشاف شبكة {n_wires} عناصر ضمن الحد الأقصى.")


def export_c_header_library(discoveries):
    """توليد مكتبة C/C++ قياسية موحدة (Single-Header Library) جاهزة للإنتاج"""
    lines = [
        "/* neuro_sort.h - Auto-Generated & Formally Verified Sorting Library (Z3 Proven) */",
        "#ifndef NEURO_SORT_H",
        "#define NEURO_SORT_H",
        "",
        "#include <stddef.h>",
        "#define NEURO_CAS(a, b) do { int _t = (a); if (_t > (b)) { (a) = (b); (b) = _t; } } while (0)",
        ""
    ]
    for item in discoveries:
        n = item["n_wires"]
        depth = item["parallel_depth"]
        layers = item["parallel_layers"]
        lines.append(f"static inline void neuro_sort_{n}(int *arr) {{ /* {item['gate_count']} gates, {depth} parallel cycles */")
        for stage_idx, stage_gates in enumerate(layers, start=1):
            gates_str = " ".join(f"NEURO_CAS(arr[{i}], arr[{j}]);" for i, j in stage_gates)
            lines.append(f"    /* Cycle {stage_idx} */ {gates_str}")
        lines.append("}\n")

    lines.extend([
        "static inline int neuro_sort_fixed(int *arr, size_t n) {",
        "    switch (n) {",
        "        case 0: case 1: return 1;",
        "        case 2: NEURO_CAS(arr[0], arr[1]); return 1;",
        "        case 3: NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[1], arr[2]); NEURO_CAS(arr[0], arr[1]); return 1;"
    ])
    for item in discoveries:
        n = item["n_wires"]
        lines.append(f"        case {n}: neuro_sort_{n}(arr); return 1;")
    lines.extend([
        "        default: return 0;",
        "    }",
        "}",
        "",
        "#endif /* NEURO_SORT_H */"
    ])

    with open("neuro_sort.h", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    proposer = NeuralProposer()
    mode = "Hybrid Neural-Symbolic (GitHub Models Connected)" if proposer.is_connected() else "Two-Phase Pareto Symbolic Engine v3.1"

    print("=" * 76)
    print(f"🧠 مختبر الاكتشاف العصبي-الرمزي | الوضع: {mode}")
    print("=" * 76)

    benchmarks = [
        (4, 5, 3),
        (5, 9, 5),
        (6, 12, 5),
        (7, 16, 6),
        (8, 19, 6)  # المعيار الكلاسيكي: 19 بوابة في 6 دورات متوازية فقط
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
    export_c_header_library(discoveries)

    print("\n" + "=" * 76)
    print("📦 تم تحديث قاعدة البيانات العلمية: discovered_algorithms.json")
    print("📚 تم توليد مكتبة C القياسية الجاهزة للإنتاج: neuro_sort.h")
    print("=" * 76)


if __name__ == "__main__":
    main()