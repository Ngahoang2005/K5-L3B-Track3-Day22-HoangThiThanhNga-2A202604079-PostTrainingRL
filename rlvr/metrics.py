"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(x) is not int for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid n, c, or k")
    if n - c < k: return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(x, dict) for x in (a, b, families)) or not a or
            set(a) != set(b) or set(a) != set(families) or
            any(not isinstance(i, str) or not i for i in a) or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in list(a.values()) + list(b.values())) or
            any(not isinstance(x, str) or not x for x in families.values()) or
            type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("invalid bootstrap inputs")
    ids = sorted(a)
    delta = {i: a[i] - b[i] for i in ids}
    grouped = {}
    for i in ids: grouped.setdefault(families[i], []).append(i)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        values = []
        for family in sorted(grouped):
            members = grouped[family]
            values.extend(delta[members[rng.randrange(len(members))]] for _ in members)
        samples.append(sum(values) / len(values))
    samples.sort()
    return (sum(delta.values()) / len(ids), samples[math.ceil(.025 * iters) - 1],
            samples[math.ceil(.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list): raise ValueError("rows must be a list")
    if not rows: return {}
    if not isinstance(k_list, (list, tuple)) or not k_list or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("invalid k_list")
    pairs = {}
    for row in rows:
        required = ("checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length")
        if not isinstance(row, dict) or any(key not in row for key in required): raise ValueError("missing row fields")
        if any(not isinstance(row[key], str) or not row[key] for key in ("checkpoint", "family", "id")): raise ValueError("invalid names")
        if type(row["sample_idx"]) is not int or row["sample_idx"] < 0 or any(type(row[key]) is not bool for key in ("greedy", "formatted", "truncated")) or type(row["correct"]) is not int or row["correct"] not in (0, 1) or type(row["length"]) is not int or row["length"] < 0: raise ValueError("invalid row values")
        key = (row["checkpoint"], row["id"])
        old = pairs.setdefault(key, {"family": row["family"], "rows": [], "samples": set(), "greedy": 0})
        if old["family"] != row["family"]: raise ValueError("id family mismatch")
        if row["sample_idx"] in old["samples"]: raise ValueError("duplicate sample")
        old["samples"].add(row["sample_idx"]); old["rows"].append(row)
        if row["greedy"]:
            old["greedy"] += 1
            if old["greedy"] > 1: raise ValueError("multiple greedy rows")
    for val in pairs.values():
        ordinary = [r for r in val["rows"] if not r["greedy"]]
        if val["greedy"] != 1 or not ordinary or any(k > len(ordinary) for k in k_list): raise ValueError("bad sample coverage")

    def calc(selected_pairs):
        sampled, greedy_rows, all_rows = [], [], []
        fam_ids = {}
        for (checkpoint, ident), val in selected_pairs:
            ordinary = [r for r in val["rows"] if not r["greedy"]]
            correct = sum(r["correct"] for r in ordinary)
            sampled.append((len(ordinary), correct))
            greedy_rows.extend(r for r in val["rows"] if r["greedy"])
            all_rows.extend(val["rows"])
        out = {f"pass_at_{k}": sum(pass_at_k(n, c, k) for n, c in sampled) / len(sampled) for k in k_list}
        out.update(greedy_accuracy=sum(r["correct"] for r in greedy_rows) / len(greedy_rows),
                   format_rate=sum(r["formatted"] for r in all_rows) / len(all_rows),
                   truncation_rate=sum(r["truncated"] for r in all_rows) / len(all_rows),
                   mean_length=sum(r["length"] for r in all_rows) / len(all_rows))
        return out
    result = {}
    checkpoints = sorted({cp for cp, _ in pairs})
    for cp in checkpoints:
        subset = [(key, value) for key, value in pairs.items() if key[0] == cp]
        out = calc(subset)
        families = sorted({value["family"] for _, value in subset})
        out["by_family"] = {family: calc([(key, value) for key, value in subset if value["family"] == family]) for family in families}
        result[cp] = out
    return result
