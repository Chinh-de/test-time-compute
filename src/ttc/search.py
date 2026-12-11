"""Beam search và lookahead search với PRM (Mục 5.2 của bài báo).

policy.generate(queries, n, temperature, max_tokens, stop) với queries = [(đề, phần đã giải)]
trả về mỗi query một list n completion {"text", "ntok", "eos"}.
prm.score(problems, solutions) trả về mỗi lời giải một list điểm từng bước.
"""

STEP_STOP = "\n\n"


def beam_search(problems, policy, prm, N, M, lookahead=0, temperature=0.8, max_tokens=1024,
                step_max_tokens=256, max_rounds=40):
    """Chạy song song cho nhiều câu.

    N là số ứng viên mỗi vòng, M là số nhánh sinh từ mỗi tiền tố được giữ (giữ N // M tiền tố).
    lookahead = k: đi thử thêm k bước (temperature 0) rồi dùng điểm ở cuối để chọn tiền tố.
    Trả về mỗi câu {"finals", "gen_tokens", "n_final", "tree"}.
    """
    keep = max(1, N // M)
    n_problems = len(problems)
    finals = [[] for _ in range(n_problems)]
    trees = [[] for _ in range(n_problems)]
    gen_tokens = [0] * n_problems

    def new_node(i, parent, comp, rnd):
        ntok = (parent["ntok"] if parent else 0) + comp["ntok"]
        node = {"id": len(trees[i]), "parent": parent["id"] if parent else None, "round": rnd,
                "prefix": (parent["prefix"] if parent else "") + comp["text"], "step": comp["text"],
                "ntok": ntok, "nsteps": (parent["nsteps"] if parent else 0) + 1,
                "done": comp["eos"] or ntok >= max_tokens, "kept": False}
        trees[i].append(node)
        gen_tokens[i] += comp["ntok"]
        return node

    def expand(parents, n, rnd):
        """parents = [(i, node hoặc None)] -> {i: các node con}."""
        queries = [(problems[i], node["prefix"] if node else "") for i, node in parents]
        outputs = policy.generate(queries, n=n, temperature=temperature,
                                  max_tokens=step_max_tokens, stop=STEP_STOP)
        children = {}
        for (i, node), comps in zip(parents, outputs):
            children.setdefault(i, []).extend(new_node(i, node, c, rnd) for c in comps)
        return children

    def score(flat):
        """flat = [(i, node)]. Ghi điểm của chính tiền tố và điểm dùng để chọn."""
        steps = prm.score([problems[i] for i, _ in flat], [node["prefix"] for _, node in flat])
        for (_, node), s in zip(flat, steps):
            node["score"] = node["value"] = s[-1]
        if lookahead:
            rollout(flat)

    def rollout(flat):
        live = [(i, node, node["prefix"], node["ntok"]) for i, node in flat if not node["done"]]
        done = []
        for _ in range(lookahead):
            if not live:
                break
            outputs = policy.generate([(problems[i], prefix) for i, _, prefix, _ in live], n=1,
                                      temperature=0.0, max_tokens=step_max_tokens, stop=STEP_STOP)
            still = []
            for (i, node, prefix, ntok), (comp,) in zip(live, outputs):
                gen_tokens[i] += comp["ntok"]
                item = (i, node, prefix + comp["text"], ntok + comp["ntok"])
                (done if comp["eos"] or item[3] >= max_tokens else still).append(item)
            live = still
        ends = done + live
        if ends:
            steps = prm.score([problems[i] for i, *_ in ends], [prefix for _, _, prefix, _ in ends])
            for (_, node, _, _), s in zip(ends, steps):
                node["value"] = s[-1]

    candidates = expand([(i, None) for i in range(n_problems)], N, 0)
    for rnd in range(max_rounds):
        flat = [(i, node) for i, nodes in candidates.items() for node in nodes]
        if not flat:
            break
        score(flat)
        last_round = rnd == max_rounds - 1
        parents = []
        for i, nodes in candidates.items():
            live = [n for n in nodes if not n["done"]]
            finals[i].extend(n for n in nodes if n["done"])
            if len(finals[i]) >= N or not live or last_round:
                if last_round:
                    finals[i].extend(live)
                continue
            for node in sorted(live, key=lambda n: n["value"], reverse=True)[:keep]:
                node["kept"] = True
                parents.append((i, node))
        if not parents:
            break
        candidates = expand(parents, M, rnd + 1)

    results = []
    for i in range(n_problems):
        results.append({
            "finals": [{"text": n["prefix"], "score": n["score"], "nsteps": n["nsteps"]} for n in finals[i]],
            "gen_tokens": gen_tokens[i],
            "n_final": len(finals[i]),
            "tree": [{k: n.get(k) for k in ("id", "parent", "round", "step", "score", "value", "kept", "done")}
                     for n in trees[i]],
        })
    return results
