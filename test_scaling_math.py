"""
Unit tests for Day 10 Chinchilla Scaling Laws math (C = 6*N*D) — runs locally on CPU!
"""

import math


def training_flops(n_params, n_tokens):
    """Forward (2 FLOPs) + Backward (4 FLOPs: weight grad + input grad) = 6 * N * D."""
    return 6.0 * n_params * n_tokens


def inference_flops(n_params, n_tokens):
    """Forward pass only (no backward pass) = 2 * N * D."""
    return 2.0 * n_params * n_tokens


def tokens_for_budget(target_flops, n_params):
    return target_flops / (6.0 * n_params)


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. Single-wire FLOP ratio: training = 3x inference
    t_f = training_flops(1, 1)
    i_f = inference_flops(1, 1)
    tests.append(run_test(f"1 weight x 1 token: train=6 FLOPs, infer=2 FLOPs (3x ratio)", t_f == 6.0 and i_f == 2.0))

    # 2. Historical DeepMind Chinchilla (70B x 1.4T = 20x) vs Gopher (280B x 300B = 1.07x)
    gopher_ratio = 300e9 / 280e9
    chinchilla_ratio = 1.4e12 / 70e9
    tests.append(
        run_test(
            f"Chinchilla ratio = 20.0x (got {chinchilla_ratio:.1f}x), Gopher = {gopher_ratio:.2f}x",
            math.isclose(chinchilla_ratio, 20.0, abs_tol=1e-6) and gopher_ratio < 1.2,
        )
    )

    # 3. Meta Llama 3 8B overtraining (15T / 8B = 1,875x)
    llama3_ratio = 15e12 / 8e9
    tests.append(run_test(f"Llama 3 8B overtraining = 1,875x (got {llama3_ratio:.0f}x)", math.isclose(llama3_ratio, 1875.0)))

    # 4. Fixed-budget IsoFLOP check (0.36 PetaFLOPs across 4 model sizes)
    budget = 3.6e14
    sizes = [0.85e6, 1.9e6, 3.7e6, 9.3e6]
    flops_list = [training_flops(n, tokens_for_budget(budget, n)) for n in sizes]
    tests.append(
        run_test(
            "All 4 race models receive the exact same 0.36 PetaFLOP budget",
            all(math.isclose(f, budget, rel_tol=1e-9) for f in flops_list),
        )
    )

    # 5. Bigger model gets fewer tokens under fixed budget
    toks = [tokens_for_budget(budget, n) for n in sizes]
    tests.append(run_test("Tokens strictly decrease as model size increases", toks == sorted(toks, reverse=True)))

    print(f"\nResult: {sum(tests)}/{len(tests)} passed.")
    assert all(tests), "Some tests failed!"


if __name__ == "__main__":
    main()
