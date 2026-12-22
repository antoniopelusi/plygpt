<div align="center">
<table>
  <tr>
    <td align="center" valign="middle">
      <h3>
          <img src="logo.svg" height="20" align="absmiddle"> PlyGPT
      </h3>
      <sub><code>What if plies were words?</code></sub>
      <br><br>
    </td>
  </tr>
</table>

<br>

<b>A 100M-parameter language model that plays chess, trained from scratch on 14 million games.</b>

<a href="https://huggingface.co/antoniopelusi/plygpt"><b>Model</b></a> · <a href="https://huggingface.co/datasets/antoniopelusi/plygpt-dataset"><b>Dataset</b></a>

Level: Stockfish ~1800 ELO with the default settings (Temperature 0, Assist 1); ~1500 ELO with the model alone (Temperature 0, Assist 0).<br>

<br>

</div>

PlyGPT is a GPT-style language model written in PyTorch that learns chess the way a language model learns text. Instead of words, it reads **chess moves**. It is trained on millions of real games, move after move, with a single objective: **given the moves played so far, predict the next move.**

Everything is here: the data pipeline, the model, the training loop and a UCI chess engine to play against it.

## Contents

1. [Architecture](#architecture)
2. [How the engine plays](#how-the-engine-plays)
3. [Quick start](#quick-start)
4. [Training](#training)
5. [Results](#results)
6. [Configuration](#configuration)
7. [Project structure](#project-structure)

---

## Architecture

### The idea

A chess game is written as a list of moves in SAN notation: `e4 e5 Nf3 Nc6 Bb5 ...`. The model treats **each move as one token**, like a word in a sentence. Its input is `<bos> e4 e5 Nf3 ...` (`<bos>` marks the start of the game) and for **every position** it outputs a score for each of the 5,504 possible next tokens. The highest score is the move it thinks is most likely.

The data flows through four stages:

1. **Embedding**: every token (a move) becomes a vector of 896 numbers.
2. **10 identical Blocks**: the vectors are refined Block after Block (each Block is one layer). Each Block lets every move look at the previous moves (**attention**) and then thinks about what it found (**feed-forward network**).
3. **Final LayerNorm**: puts the numbers back on a stable scale.
4. **Output head**: turns each vector back into 5,504 scores, one per token.

### Numbers at a glance

| Setting | Value | Meaning |
|---|---|---|
| Vocabulary `V` | 5,504 | 5,498 distinct moves + `<pad>` + `<bos>` + 4 unused rows (padding to a multiple of 64, which is faster on a GPU) |
| Hidden size `d` | 896 | length of the vector that represents each token |
| Layers `L` | 10 | number of identical Blocks stacked in a row. One layer = one Block (`ln1`, attention, `ln2`, feed-forward) |
| Attention heads | 14 per layer | every Block has its own 14 heads of 64 dimensions each (14 × 64 = 896), so 140 heads in the whole model |
| Feed-forward width | 3,584 | 4 × 896 |
| Context length | 704 | maximum number of tokens the model sees (the longest game has 692 half-moves, called plies, and each ply is one token) |
| Biases, dropout | none | no bias in the linear layers (`qkv`, `proj`, `ff_in`, `ff_out`) and no dropout. The LayerNorms keep their `β` shift, which is already counted in the parameters |

**Total: 101,307,136 parameters** (a parameter is one learned number, also called a weight).

```
N = V·d  +  L · (12·d² + 4·d)  +  2·d
  = 4,931,584  +  10 · 9,637,376  +  1,792
  = 101,307,136
```

Here `V·d` is the token embedding (`V` = 5,504, `d` = 896), `12·d²` is the attention (`4·d²`: `qkv` `3·d²` + `proj` `d²`) plus the feed-forward (`8·d²`: `ff_in` `4·d²` + `ff_out` `4·d²`), `4·d` is the two LayerNorms of a Block (`ln1`, `ln2`, each `2·d` for `γ` and `β`), `L` = 10 is the number of Blocks, and the final `2·d` is `ln_f`.

**Why no biases.** `qkv` and `ff_in` read the output of a LayerNorm, which already has a learned shift `β` that moves the input of the layer, so a bias would mostly repeat it. In `proj` and `ff_out` a bias would add the same constant vector to every token of the residual stream, something the model can already encode in the token embeddings. In total the biases would be only 80,640 parameters (0.08% of the model) plus one more tensor to store and read at every step, with no expected gain.

### Where the parameters are

All percentages in this table are relative to the whole model (101,307,136). The rows follow the same numbering as the diagram and the sections below.

| Part | How many | Parameters (each) | Parameters (total) | % of the model |
|---|---|---|---|---|
| 1. Token embedding `tok_emb` | 1 | 4,931,584 | 4,931,584 | 4.868% |
| 2. Block | 10 | 9,637,376 | 96,373,760 | 95.130% |
| &nbsp;&nbsp;&nbsp;2.1 LayerNorm `ln1` | 10 | 1,792 | 17,920 | 0.018% |
| &nbsp;&nbsp;&nbsp;2.2 Attention | 10 | 3,211,264 | 32,112,640 | 31.698% |
| &nbsp;&nbsp;&nbsp;2.3 LayerNorm `ln2` | 10 | 1,792 | 17,920 | 0.018% |
| &nbsp;&nbsp;&nbsp;2.4 Feed-forward | 10 | 6,422,528 | 64,225,280 | 63.397% |
| 3. Final LayerNorm `ln_f` | 1 | 1,792 | 1,792 | 0.002% |
| 4. Output head | 1 | 0 (shares `tok_emb`) | 0 | 0% |
| **Total** | | | **101,307,136** | **100%** |

Percentages are rounded to three decimals, so a sum can differ from its total by 0.001%.

### Architecture diagram

The diagram follows the sections below, top to bottom. Every box shows its parameters and its share of the model. Inside the Block each box shows two percentages: relative to **one Block** (9,637,376 parameters) and relative to **the whole model** (the 10 Blocks together).

```mermaid
flowchart TB
    IN["INPUT<br/>token ids: bos, m1, m2, ... mn<br/>0 parameters"]
    EMB["1. TOKEN EMBEDDING tok_emb<br/>5,504 x 896<br/>4,931,584 parameters<br/>4.868% of the model"]
    IN --> EMB

    subgraph BLOCK["2. BLOCK, repeated 10 times: 9,637,376 parameters each (9.513% of the model), 96,373,760 in total (95.130% of the model)"]
        direction TB
        X0(("x"))
        LN1["2.1 LayerNorm ln1<br/>1,792 parameters<br/>0.019% of the block<br/>0.018% of the model (x10)"]

        subgraph ATT["2.2 MULTI-HEAD SELF-ATTENTION: 3,211,264 parameters, 33.321% of the block, 31.698% of the model (x10)"]
            direction TB
            QKV["qkv: Linear 896 to 2,688<br/>2,408,448 parameters<br/>24.991% of the block<br/>23.774% of the model (x10)<br/>split into Q, K, V: 14 heads x 64"]
            ROPE["RoPE on Q and K<br/>0 parameters"]
            SDPA["Causal attention<br/>softmax of Q.K / sqrt 64, times V<br/>0 parameters"]
            PROJ["proj: Linear 896 to 896<br/>802,816 parameters<br/>8.330% of the block<br/>7.925% of the model (x10)"]
            QKV --> ROPE --> SDPA --> PROJ
        end

        ADD1(("+<br/>residual"))
        LN2["2.3 LayerNorm ln2<br/>1,792 parameters<br/>0.019% of the block<br/>0.018% of the model (x10)"]

        subgraph MLP["2.4 FEED-FORWARD NETWORK: 6,422,528 parameters, 66.642% of the block, 63.397% of the model (x10)"]
            direction TB
            FFIN["ff_in: Linear 896 to 3,584<br/>3,211,264 parameters<br/>33.321% of the block<br/>31.698% of the model (x10)"]
            GELU["GELU activation<br/>0 parameters"]
            FFOUT["ff_out: Linear 3,584 to 896<br/>3,211,264 parameters<br/>33.321% of the block<br/>31.698% of the model (x10)"]
            FFIN --> GELU --> FFOUT
        end

        ADD2(("+<br/>residual"))

        X0 --> LN1 --> QKV
        PROJ --> ADD1
        X0 --> ADD1
        ADD1 --> LN2 --> FFIN
        FFOUT --> ADD2
        ADD1 --> ADD2
    end

    LNF["3. FINAL LayerNorm ln_f<br/>1,792 parameters<br/>0.002% of the model"]
    HEAD["4. OUTPUT HEAD<br/>tok_emb transposed: 896 to 5,504<br/>0 extra parameters (weight tying)"]
    OUT["OUTPUT<br/>5,504 scores, one per token<br/>the best legal one is the next move"]

    EMB --> X0
    ADD2 --> LNF --> HEAD --> OUT
```

For the detailed view, with the 14 attention heads drawn separately (Q, K and V of every head), the exact tensor names, shapes and parameter counts, see the **[weight structure diagram (SVG)](utils/plygpt_weights.svg)**. It is generated from `model.safetensors` by [`utils/plygpt_weights.py`](utils/plygpt_weights.py).

### 1. Token embedding

**What it is.** A lookup table with one row for each of the 5,504 tokens. Each row is a vector of 896 numbers that the model learns during training. When the token `Nf3` arrives, the model replaces it with its row.

| | |
|---|---|
| Shape | 5,504 × 896 |
| Parameters | 4,931,584 |
| Share of the model | 4.868% |

### 2. The Block (×10)

**What it is.** The part that does the thinking. There are 10 Blocks with the same structure but different weights, stacked one after the other: the output of one is the input of the next.

Each Block has the same four steps, in this order. Two ideas are used throughout:

- **Residual connection** (`+` in the diagram): a step does not replace its input, it **adds** its result to it, `x = x + step(x)`. This keeps information flowing through the 10 Blocks and makes training stable. It has no parameters.
- **Pre-LayerNorm**: before each step the vector is normalized (mean 0, spread 1), so numbers do not grow out of control.

| Block part | Parameters | % of one Block | % of the model (×10) |
|---|---|---|---|
| 2.1 LayerNorm `ln1` | 1,792 | 0.019% | 0.018% |
| 2.2 Attention | 3,211,264 | 33.321% | 31.698% |
| 2.3 LayerNorm `ln2` | 1,792 | 0.019% | 0.018% |
| 2.4 Feed-forward | 6,422,528 | 66.642% | 63.397% |
| **One Block** | **9,637,376** | **100%** | **9.513%** (each) |
| **10 Blocks** | **96,373,760** | | **95.130%** |

#### 2.1 LayerNorm `ln1`

**What it is.** Normalizes the 896 numbers of each token, then rescales them with two learned vectors: `γ` (scale) and `β` (shift).

| | |
|---|---|
| Parameters | 2 × 896 = 1,792 |
| Share of one Block | 0.019% |
| Share of the model | 0.018% for the 10 Blocks |

#### 2.2 Multi-head self-attention

**What it is.** The step that lets each move **look at all the previous moves** and decide which ones matter. For example, a move can attend to the earlier moves that moved the same piece or opened a line for it. Every Block has its own attention with 14 heads (the heads of different Blocks do not share weights), so the model has 10 × 14 = 140 heads. It works in four parts:

| Part | What it does | Shape | Parameters | % of one Block | % of the model (×10) |
|---|---|---|---|---|---|
| `qkv` | One linear layer that produces, for each token, a **Query** ("what am I looking for?"), a **Key** ("what do I contain?") and a **Value** ("what do I give if chosen?"). They are split into 14 heads of 64 numbers, so each head can look for a different kind of relation | 896 × 2,688 | 2,408,448 | 24.991% | 23.774% |
| RoPE | **Rotary position encoding**: rotates Q and K by an angle that depends on the position, so the model knows the order of the moves. It is a formula, not learned | none | 0 | 0% | 0% |
| Causal attention | Each token compares its Query with the Keys of itself and of **earlier** tokens only (it can never see the future), turns the similarities into weights that sum to 1 (softmax), and takes the weighted mix of the Values | none | 0 | 0% | 0% |
| `proj` | Merges the 14 heads back into a single vector of 896 numbers | 896 × 896 | 802,816 | 8.330% | 7.925% |
| **Attention total** | | | **3,211,264** | **33.321%** | **31.698%** |

#### 2.3 LayerNorm `ln2`

**What it is.** The same operation as `ln1`, applied before the feed-forward network, with its own `γ` and `β`.

| | |
|---|---|
| Parameters | 2 × 896 = 1,792 |
| Share of one Block | 0.019% |
| Share of the model | 0.018% for the 10 Blocks |

#### 2.4 Feed-forward network (MLP)

**What it is.** If attention is where tokens **exchange information**, the feed-forward network is where each token **processes** what it collected, on its own. It is two linear transformations with a non-linear function in the middle: the vector is expanded to 4 times its size (more room to compute), passed through GELU, and compressed back.

| Part | What it does | Shape | Parameters | % of one Block | % of the model (×10) |
|---|---|---|---|---|---|
| `ff_in` | Expands each token from 896 to 3,584 numbers | 896 × 3,584 | 3,211,264 | 33.321% | 31.698% |
| GELU | Smooth non-linear function. Without it two linear layers would collapse into one and the network could only learn straight-line relations | none | 0 | 0% | 0% |
| `ff_out` | Compresses each token from 3,584 back to 896 numbers | 3,584 × 896 | 3,211,264 | 33.321% | 31.698% |
| **Feed-forward total** | | | **6,422,528** | **66.642%** | **63.397%** |

### 3. Final LayerNorm `ln_f`

**What it is.** A last LayerNorm applied after the 10 Blocks and before the output, to give the output head a well-scaled vector.

| | |
|---|---|
| Parameters | 2 × 896 = 1,792 |
| Share of the model | 0.002% |

### 4. Output head

**What it is.** The step that turns the final vector of each position (896 numbers) into **5,504 scores**, one per token. It does not have its own weights: it reuses the **transposed embedding matrix** (this trick is called **weight tying**). The same table that turns a move into a vector is used to turn a vector back into a move, which saves 4.9M parameters.

| | |
|---|---|
| Shape | 896 × 5,504 (the transposed `tok_emb`) |
| Extra parameters | 0 |
| Output | 5,504 scores (logits) for every position |

The scores are turned into probabilities with a softmax. During training they are compared with the move that was really played; when playing, the best legal move is chosen.

### What is not a parameter

- **RoPE tables**: precomputed `cos` and `sin` values (704 × 64 each), fixed and never trained.
- **The KV cache** used while playing: keys and values of past moves, kept in memory to avoid recomputing them. It is temporary data, not a weight.
- **There is no position embedding table**: positions are handled entirely by RoPE.

### How the weights are initialized

All weight matrices start as random numbers with standard deviation 0.02 (GPT-2 style). The two linear layers that write into the residual stream (`proj` and `ff_out`) start 1/√(2·10) times smaller, so that 10 stacked Blocks do not make the signal grow at the start.

---

## How the engine plays

`./plygpt.py` speaks the **UCI protocol**, so it works in any UCI chess GUI. For every move it does the following:

1. Rebuilds the game as a list of SAN moves and feeds `<bos> m1 ... mn` to the model (only the new moves are processed, the rest comes from the KV cache).
2. Takes the scores of the **last position** and keeps only the **legal** moves, using `python-chess`. This guarantees that the model never plays an illegal move.
3. **Assist** (optional, on by default): a material-only search, 3 plies deep plus captures, removes the moves that lose material or allow a mate. Moves within one pawn of the best are kept.
4. Plays the highest-scoring move that is left. With `Temperature` above 0 it samples among the moves instead, using the scores as probabilities.

| Option | Values | Default | Effect |
|---|---|---|---|
| `Assist` | 0 or 1 | 1 | 1 filters blunders with the search (about +300 ELO). 0 plays the model's move as it is |
| `Temperature` | 0 or more | 0 | 0 always plays the best move. Values between 0.0 and 0.3 are recommended for some variety |

For every move the engine prints one `info string` row in the console of the GUI: move number, the model's top move, its confidence, whether the assist was on, how many moves were kept, the evaluation, the time spent and the move played. If `played` differs from `model`, the assist (or the temperature) changed the model's choice.

---

## Quick start

```bash
make setup              # creates .venv with Python 3.13.15 and installs requirements.txt
./plygpt.py --getmodel  # downloads the trained weights and vocabulary
./plygpt.py             # starts the UCI engine
```

> Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.13.15 in `.venv`.

To play, add `./plygpt.py` as an engine in a UCI GUI (for example CuteChess, installable with `make cutechess`), with the repository root as working directory. It runs on the GPU if available, otherwise on the CPU. To use a model stored elsewhere: `./plygpt.py --model /path/to/directory`; the directory must contain `model.safetensors` and `vocab.json`.

To train from scratch instead of downloading the weights:

```bash
./plygpt.py --train
```

Training needs a CUDA GPU (about 73 GB of peak memory with the default settings) and refuses to run if `model.safetensors` already exists.

---

## Training

### Data

The dataset has one row per game, with the moves in SAN (without check and mate marks) and the ratings of White and Black. It is the union of several public collections, cleaned once and uploaded as a single file: 14,100,262 complete games, 5,498 distinct moves, 1,180,715,061 plies, between 11 and 692 plies per game. Exact duplicates were removed (first occurrence kept). Source composition and columns are in the dataset card. There is no game result, only the ratings.

At the start of training the code turns the games into tokens:

- **Vocabulary.** `<pad>` is 0 and `<bos>` is 1; every distinct move then gets the next id in order of first appearance. The result is deterministic: the same dataset always yields the same vocabulary (5,500 tokens). There is no end token.
- **One game per row.** A training sequence is `<bos> m1 ... mn`, exactly what the model sees when playing. There is no packing of several games into one sequence, no cross-game attention and no cut fragments. All tokens live in one flat `uint16` array, with the start and length of each game.
- **Routing into two stages.** The Elo of a game is the lower of the two ratings (an unknown rating counts as 0). Games with Elo of at least `stage2_min_elo` (2500) go to stage 2, all others to stage 1. A random `val_fraction` (0.2%) of the games, drawn with a fixed seed, is held out as validation. The split is made by the code, not stored in the dataset. The result:

  | | Training games | Training tokens | Validation games |
  |---|---|---|---|
  | Stage 1 | 9,361,240 | 750M | 18,845 |
  | Stage 2 | 4,710,883 | 428M | 9,294 |

- **Batching.** Games are grouped by length into buckets of 16 tokens and each bucket is cut into micro-batches of `micro_tokens // width` games (at most `micro_tokens` padded tokens). The order of games and of micro-batches is reshuffled every epoch. Each game is right-padded with `<pad>` to the bucket width (padding stays under 10%). The input is the sequence without its last token and the target is the sequence without its first token, so every position predicts the next move; padding is ignored by the loss.

### Method

- **Two stages, one model.** The same weights are trained first on stage 1 (all games below the Elo threshold), then on stage 2 (games between players rated 2500 or more). Stage 1 learns the rules and general play; stage 2 moves the model towards the moves of strong players. Each stage builds a fresh AdamW optimizer and its own schedule, and its step counter restarts from zero.
- **Optimizer.** AdamW with betas (0.9, 0.95), weight decay 0.1 on matrices only (the embedding included, the LayerNorm parameters excluded), gradient clipping at 1.0. Learning rate 4e-4 in stage 1 and 6e-5 in stage 2, 4 epochs each.
- **Schedule.** The learning rate is set at every step: linear warmup over `warmup_ratio` of the stage's steps (3% and 2%), then a cosine decay to 0.1 × the peak. There are 4,587 steps per epoch in stage 1 (18,348 in total) and 2,598 in stage 2 (10,392); the few micro-batches left over at the end of an epoch are dropped.
- **One optimizer step.** `batch_tokens` / `micro_tokens` = 1 micro-batch of up to 180,000 padded tokens per step (no gradient accumulation with the default settings). The loss is the sum of the cross-entropy (computed on float32 logits) over all real target tokens, divided by the number of real target tokens of the whole step, so every token weighs the same whatever the length of its game.
- **Precision and speed.** bfloat16 autocast with fp32 master weights, and the model is compiled with `torch.compile`.
- **Monitoring.** Every line of the log starts with the time. Training lines look like `stage1 ep 1/4 step 100/18348 lr 7.27e-05 mem 73.3 GB train_loss 6.3773 grad 3.52`: `mem` is the peak GPU memory, `train_loss` and `grad` are the averages of the loss and of the gradient norm before clipping since the previous report (at most 100 steps; the window restarts at the beginning of each epoch). Four times per epoch (the last one at the end of the epoch) a line reports `eval_train_loss` (a fixed random subset of the training games, the same size as the validation set) and `eval_val_loss` (the held-out games), computed without gradients on the same weights. A validation loss that stops falling or rises while the training loss keeps falling marks the onset of overfitting. The complete log of the training run of the published model is available in this repository as `training.log`.
- **No early stopping.** The final weights are those of the last step of stage 2.
- **No dropout.** Dropout fights overfitting, and here there is little to fight: the model has 101M parameters and is trained on 1.18 billion plies from 14 million different games, and even after 4 epochs per stage the gap between validation and training loss is only 0.06 (stage 1) and 0.04 (stage 2) (see `training.log`). Weight decay (0.1) is enough as regularization. Dropout would add noise to the gradient and slow convergence, in a setting where the model is limited by how much it can learn, not by memorization.

### Output

Training writes `model.safetensors` (the weights, with `d_model`, `n_layers` and `context_len` in the file metadata) and `vocab.json` (the vocabulary) in the current directory.

---

## Results

| Metric | Value |
|---|---|
| Stockfish-equivalent level, model alone (Temperature 0, Assist 0) | ~1500 ELO |
| Stockfish-equivalent level (Temperature 0, Assist 1) | ~1800 ELO |
| Validation loss, end of stage 1 (games below 2500) | 1.423 |
| Validation loss, end of stage 2 (games rated 2500+) | 1.331 |

The final loss corresponds to a perplexity of about 3.8 equally likely moves per position. The validation loss decreased throughout both stages, and at the end the gap between validation and training loss (measured on the subset) is 0.06 in stage 1 and 0.04 in stage 2: the model generalizes and the last weights are also the best. The validation loss measures how well the model predicts held-out games, not how well it plays, which is why the level is measured by playing against Stockfish.

The level is measured with `tournament/elo.sh`, a CuteChess match against Stockfish 19 limited to a given ELO (`UCI_LimitStrength` on, `UCI_Elo`), with 500 random 8-ply openings each played with both colors (1000 games). Stockfish plays at a fixed depth of 8 on one thread, so the result does not depend on the speed of the machine, and neither engine has a clock. Games longer than 150 full moves are declared draws (`-maxmoves 150`). The openings are sent as moves from the starting position, because the model needs the whole game as input.

The two levels come from two matches, each against Stockfish limited to an ELO close to the engine's level, so that the score is near 50%:

- Assist 0 against Stockfish 1500: 390 W - 441 L - 169 D, -17.7 ± 19.7 ELO, about 1482, rounded to 1500.
- Assist 1 against Stockfish 1800: 406 W - 439 L - 155 D, -11.5 ± 19.8 ELO, about 1789, rounded to 1800.

With 1000 games the uncertainty is about ±20 ELO.

The defaults are `Assist` 1 and `Temperature` 0, which gives a deterministic engine that runs the search on every move. The assist is what makes the difference: it adds about 300 ELO to the model alone.

---

## Configuration

Every setting worth changing lives in `config.json`:

| Section | Keys |
|---|---|
| `model` | `d_model`, `n_layers`, `context_len` |
| `data` | `stage2_min_elo`, `val_fraction` |
| `train` | `seed`, `batch_tokens`, `micro_tokens`, `weight_decay` |
| `stage1`, `stage2` | `epochs`, `lr`, `warmup_ratio` |
| `inference` | `temperature` (0), `assist` (1) |

Fixed in code: head dimension 64 (so `n_heads = d_model / 64`), feed-forward width `4 * d_model`, RoPE base 10000, AdamW betas (0.9, 0.95), gradient clipping 1.0, final learning rate `0.1 * lr`, buckets of 16 tokens, 4 evaluations per epoch, a log line every 100 steps, assist search depth 3 and margin of 100 centipawns. `batch_tokens` is the number of (padded) tokens per optimizer step. `micro_tokens` is the number per forward pass and only affects memory and speed.

Checked when the program starts (the last one when training loads the data): `d_model` is a multiple of 64, `0 < val_fraction < 1`, `micro_tokens` divides `batch_tokens` and is at least `context_len`, `context_len` is a multiple of 16 and at least the longest game.

---

## Project structure

```
.
├── plygpt.py               entry point: --train, --getmodel, --model DIR, UCI engine by default
├── config.json             all tunable settings
├── requirements.in         direct dependencies
├── requirements.txt        pinned dependencies, compiled from requirements.in
├── Makefile                setup, reset_venv, lock, cutechess, format
├── training.log            complete log of the training run of the published model
├── logo.svg                project logo
├── LICENSE, NOTICE         license and attributions
├── CITATION.cff            citation metadata
├── plygpt/
│   ├── config.py           loads config.json; constants, file names, device
│   ├── model.py            the architecture (this README) and safetensors save/load
│   ├── data.py             dataset loading, tokenization, length-bucketed batching
│   ├── train.py            two-stage training loop
│   ├── getmodel.py         downloads the pretrained model
│   ├── inference.py        KV-cached engine, UCI loop, startup
│   ├── assist.py           deterministic material search used by the assist
│   └── util.py             logging, CUDA environment, GPU selection
├── utils/
│   ├── plygpt_weights.py   draws the weight structure of the model as an SVG (standard library only)
│   └── plygpt_weights.svg  the generated diagram
└── tournament/
    └── elo.sh              CuteChess match against Stockfish to measure the level
```

Suggested reading order: `model.py` (about 150 lines, the whole architecture), then `data.py`, then `train.py`, and finally `inference.py` and `assist.py`.

---

<p align="center">
  &copy; Antonio Pelusi
</p>
