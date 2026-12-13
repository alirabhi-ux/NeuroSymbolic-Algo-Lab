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
    if r < 0.60:
        idx = random.randrange(len(child))
        child[idx] = random.choice(all_pairs)
    elif r < 0.90 and len(child) >= 2:
        idx = random.randrange(len(child) - 1)
        child[idx], child[idx + 1] = child[idx + 1], child[idx]
    else:
        for _ in range(2):
            idx = random.randrange(len(child))
            child[idx] = random.choice(all_pairs)
    return child


def discover_optimal_network(n_wires, target_gates, neural_seed=None, pop_size=350, max_gens=3500):
    start_time = time.perf_counter()
    all_pairs = list(combinations(range(n_wires), 2))
    prefix = get_symmetry_prefix(n_wires)
    tail_len = target_gates - len(prefix)

    base_vectors, mask = build_zero_one_vectors(n_wires)
    population = [
        [random.choice(all_pairs) for _ in range(tail_len)]
        for _ in range(pop_size)
    ]

    # حقن البذرة العصبية إذا توفرت من نموذج الذكاء الاصطناعي
    if neural_seed and len(neural_seed) > len(prefix):
        population[0] = neural_seed[len(prefix):len(prefix) + tail_len]

    for gen in range(1, max_gens + 1):
        scored = []
        for tail in population:
            failures = evaluate_network_bitwise(prefix + tail, base_vectors, mask)
            scored.append((failures, tail))

        scored.sort(key=lambda item: item[0])
        best_failures, best_tail = scored[0]

        # بحث محلي بالانجراف المحايد (Neutral Drift) لتجاوز الهضاب الرياضية
        if best_failures > 0:
            candidate = list(best_tail)
            for _ in range(20):
                trial = mutate_tail(candidate, all_pairs)
                f = evaluate_network_bitwise(prefix + trial, base_vectors, mask)
                if f <= best_failures:
                    candidate = trial
                    best_failures = f
                    if best_failures == 0:
                        break
            best_tail = candidate

        if best_failures == 0:
            best_net = prefix + best_tail
            if verify_sorting_network_z3(n_wires, best_net):
                elapsed = time.perf_counter() - start_time
                return best_net, gen, elapsed

        if gen % 500 == 0:
            elites = [item[1] for item in scored[:20]]
            population = elites + [
                [random.choice(all_pairs) for _ in range(tail_len)]
                for _ in range(pop_size - 20)
            ]
            continue

        elites = [item[1] for item in scored[:35]]
        next_gen = [best_tail] + elites[:34]
        while len(next_gen) < pop_size:
            p1, p2 = random.sample(elites, 2)
            cut = random.randint(1, tail_len - 1)
            child = p1[:cut] + p2[cut:]
            next_gen.append(mutate_tail(child, all_pairs))
        population = next_gen

    raise RuntimeError(f"لم يكتمل اكتشاف شبكة {n_wires} عناصر ضمن الحد الأقصى.")


def export_c_code(discoveries):
    """توليد كود C أصيل خالٍ من الحلقات للتنفيذ فائق السرعة على المعالج"""
    lines = [
        "/* تم توليد هذا الملف آلياً بواسطة مختبر NeuroSymbolic_Lab */",
        "#define CAS(a, b) do { int t = (a); if (t > (b)) { (a) = (b); (b) = t; } } while (0)\n"
    ]
    for item in discoveries:
        n = item["n_wires"]
        net = item["gates"]
        lines.append(f"static inline void sort_{n}_proven(int *arr) {{")
        for i, j in net:
            lines.append(f"    CAS(arr[{i}], arr[{j}]);")
        lines.append("}\n")
    with open("proven_algorithms.c", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    proposer = NeuralProposer()
    mode = "Hybrid Neural-Symbolic (GitHub Models Connected)" if proposer.is_connected() else "Autonomous Bitwise-Symbolic (Ready for GitHub Token)"

    print("=" * 72)
    print(f"🧠 مختبر الاكتشاف العصبي-الرمزي | الوضع: {mode}")
    print("=" * 72)

    benchmarks = [
        (4, 5),
        (5, 9),
        (6, 12),
        (7, 16)  # الحد الأدنى النظري العالمي لفرز 7 عناصر
    ]

    discoveries = []
    for n, gates in benchmarks:
        print(f"\n🔬 البحث عن الشبكة المثلى لـ {n} عناصر ({gates} بوابة)...")
        seed = proposer.propose_network_seed(n, gates)
        net, gen, elapsed = discover_optimal_network(n, gates, neural_seed=seed)
        print(f"   ✅ تم الإثبات الرياضي (Z3) في الجيل {gen} خلال {elapsed:.3f} ثانية!")
        print(f"   📐 البوابات: {net}")
        discoveries.append({
            "n_wires": n,
            "gate_count": gates,
            "generations": gen,
            "discovery_seconds": round(elapsed, 4),
            "verified_by": "Z3-Theorem-Prover",
            "timestamp": datetime.now().isoformat(),
            "gates": net
        })

    # حفظ قاعدة البيانات العلمية وتوليد ملف C الأصيل
    with open("discovered_algorithms.json", "w", encoding="utf-8") as f:
        json.dump(discoveries, f, indent=2, ensure_ascii=False)
    export_c_code(discoveries)

    print("\n" + "=" * 72)
    print("📦 تم حفظ قاعدة الاكتشافات: discovered_algorithms.json")
    print("⚡ تم توليد الكود الأصيل فائق السرعة: proven_algorithms.c")
    print("=" * 72)


if __name__ == "__main__":
    main()