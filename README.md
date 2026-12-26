# Chinchilla Scaling Laws Race on `WikiText-103`

## For Humans

Four from-scratch GPT models (`0.89M` to `10.33M` params) raced on the **exact same compute budget (`0.36 PetaFLOPs`)** to see how model size trades off against training tokens.

### The Idea

Training compute follows `C = 6 × N × D` (parameters × tokens). With a fixed compute budget, a bigger model sees far fewer tokens. Starving a big model of data loses badly to a smaller, well-fed model.

![Chinchilla Scaling Curve on WikiText-103](chinchilla_scaling_curve.png)

### Headline Results (Tesla T4 · `0.36 PF` Each · Unseen WikiText-103 Val)

All models start from random weights and are scored on the same `323,515`-token unseen validation split (`4,096` BPE vocab).

| Model | Params (`N`) | Tokens (`D`) | `D/N` Ratio | Val Loss | Perplexity |
|---|---:|---:|---:|---:|---:|
| **Tiny** *(Winner)* | **0.89M** | **67.76M** | **76.5×** | **4.057** | **57.8** |
| **Small-Med** | 1.78M | 33.65M | 18.9× | 4.188 | 65.9 |
| **Medium** | 3.71M | 16.17M | 4.4× | 4.550 | 94.6 |
| **Large** *(Mini Gopher)* | 10.33M | 5.82M | 0.6× | 5.425 | 227.0 |

- **Data-starved giants lose badly:** `Large` had an **11.6× bigger brain** than `Tiny` yet scored `1.37` worse in loss (`227.0` vs `57.8` perplexity) because it ran out of compute after just `5.82M` tokens.
- **Smaller + well-fed wins twice:** `Tiny` achieved the lowest loss *and* is **11.6× cheaper to serve** per token.
- **Training-optimal vs. inference-optimal:** Chinchilla's `20×` rule minimizes one-time training cost; overtraining a smaller model past `20×` cuts forever-serving cost.

## For Agents

Want to run the FLOP math unit tests or reproduce the 4-model fixed-compute race on GPU?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
