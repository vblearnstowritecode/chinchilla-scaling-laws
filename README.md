# Live Chinchilla Scaling Laws Race (`WikiText-103`, Fixed `0.36 PetaFLOP` Budget)

A hands-on pretraining experiment racing **4 GPT model sizes** (`0.89M` to `10.33M` params, built from scratch with RoPE + GQA + RMSNorm + MLP) on the **exact same compute budget (`C = 6 × N × D = 0.36 PetaFLOPs`)** using the standard **WikiText-103** Wikipedia benchmark.

Run on a single Google Colab **Tesla T4 (16 GB)** (`0.64` compute units total).

---

## Live Fixed-Compute Scoreboard (`0.36 PetaFLOPs` Each)

Every model starts from **100% random weights** and is graded on the **exact same official unseen WikiText-103 validation split** (`323,515` Wikipedia tokens, `4,096`-token BPE vocab).

| Model | Params (`N`) | Tokens (`D`) | `D/N` Ratio | Unseen Val Loss | Perplexity | Time |
|---|---:|---:|---:|---:|---:|---:|
| **Tiny** *(Winner!)* | **`0.89M`** | **`67.76M`** | **`76.5×`** | **`4.057`** | **`57.8`** | `361.8s` |
| **Small-Med** | `1.78M` | `33.65M` | `18.9×` | `4.188` | `65.9` | `370.0s` |
| **Medium** | `3.71M` | `16.17M` | `4.4×` | `4.550` | `94.6` | `330.3s` |
| **Large** *(Mini Gopher)* | `10.33M` | `5.82M` | `0.6×` | **`5.425`** | **`227.0`** | `262.5s` |

![Chinchilla Scaling Curve on WikiText-103](chinchilla_scaling_curve.png)

---

## Key Takeaways

1. **Data-starved giant models lose badly (Gopher's mistake, live):** `Large` had an **11.6× bigger brain** than `Tiny`, yet lost by a massive **`1.37` validation loss gap** (`5.425` vs. `4.057`, Perplexity `227.0` vs. `57.8`) because it burned its entire `0.36 PF` budget after just `5.82M` tokens (`355` steps).
2. **Smaller + well-fed wins on BOTH quality AND serving cost:** `Tiny` (`0.89M`, `76.5×` tokens/param) beat every larger model at this fixed compute budget *and* is **11.6× cheaper to serve** (fewer weights to stream from VRAM per output token).
3. **Training-optimal (`20×` Chinchilla) vs. Inference-optimal (`1,875×` Llama 3):** Chinchilla's `20×` rule minimizes the *one-time training bill* for a target loss, while overtraining a smaller model past `20×` pays more once in training to dramatically cut forever-serving costs.

---

## Try It

Run all 5 FLOP & scaling-law math unit tests locally on CPU:

```bash
python test_scaling_math.py
```

Run the full 4-model fixed-compute race on a GPU (Colab T4 / L4 / A100):

```bash
python train_chinchilla_race.py
```
