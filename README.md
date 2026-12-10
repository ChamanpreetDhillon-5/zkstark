# zk-STARK FL

Code for the experiments of the paper *Verifiable Federated Learning with Bidirectional Trust via
Transparent zk-STARKs*.

The same federated training (50 clients, logistic regression on the UCI credit card default data,
fixed-point arithmetic) is run in three ways:

- plain FedAvg, without proofs;
- zk-SNARK FL, used as a baseline (Pinocchio-style proofs, Pedersen commitments to the data);
- zk-STARK FL, the protocol of the paper, in two variants: batches drawn from a shared seed, and batch
  indices derived from public randomness.

All three use the same data split, batches and fixed-point rules, so with honest clients they end with
the same model. Everything, including the provers, is written in Python.

## Contents

- [Folders](#folders)
- [Setup](#setup)
- [Plain FL](#plain-fl)
- [zk-SNARK FL](#zk-snark-fl)
- [zk-STARK FL](#zk-stark-fl)
- [Other experiments](#other-experiments)
- [Parameters](#parameters)
- [Running time](#running-time)
- [Outputs](#outputs)
- [License](#license)

## Folders

| Folder | Contents |
|---|---|
| [`FL/plain_fl`](FL/plain_fl) | data loading, fixed-point training, FedAvg, stopping rule; shared by all three methods |
| [`FL/50_clients`](FL/50_clients) | plain FL with 50 clients |
| [`FL/30_percent_byzantine`](FL/30_percent_byzantine) | the Byzantine clients and attacks (used by all methods), plain FL under attack |
| [`FL/robust_baselines`](FL/robust_baselines) | Krum, Multi-Krum, median, trimmed mean, attacks within the protocol, other controls |
| [`snark/zkfl_snark`](snark/zkfl_snark) | zk-SNARK FL |
| [`stark/pure_python_v2`](stark/pure_python_v2) | zk-STARK FL, seeded batches |
| [`stark/prf/pure_python_v2`](stark/prf/pure_python_v2) | zk-STARK FL, derived batch indices |
| [`stark/analysis`](stark/analysis) | soundness audit, scaling and cost benchmarks |

The scripts find each other through relative paths, so keep this layout.

## Setup

Tested with Python 3.14 on Windows.

```
pip install -r requirements.txt
```

Download the dataset *default of credit card clients* from the
[UCI repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), and save the
`.xls` file as

```
FL/plain_fl/data/default_of_credit_card_clients.xls
```

Then build the train/test split once (24,000 / 6,000, stratified):

```
cd FL/plain_fl
python data.py
```

## Plain FL

```
cd FL/50_clients
python run_50_clients.py
```

This runs seeds 0, 1 and 2. The learning rate and the stopping threshold are read from
[`FL/plain_fl/frozen_params.json`](FL/plain_fl/frozen_params.json); `FL/plain_fl/tune.py` recomputes them.

With 30% Byzantine clients (run the step above first, its result is used as the reference):

```
cd FL/30_percent_byzantine
python run_fl_byzantine.py
```

## zk-SNARK FL

```
cd snark/zkfl_snark
python test_snark.py
python run_snark_commit.py --clients 50 --seed 0 --workers 7
python report_snark.py
python run_snark_commit.py --clients 50 --seed 0 --workers 7 --byzantine 0.3
python report_byzantine.py
```

The trusted setup runs on first use and is cached in `snark/keys_commit` (about 136 MB). Each prover
worker needs about 370 MB of memory. `run_snark.py` is the version without data commitments, and
`demo_data_tamper.py` runs one round with tampered data for five clients.

## zk-STARK FL

Seeded batches:

```
cd stark/pure_python_v2
python poseidon.py
python test_byz.py
python run_stark.py --clients 50 --seed 0 --workers 4 --queries 148
python run_stark_byz.py --clients 50 --seed 0 --workers 4 --queries 148
```

`poseidon.py` checks the hash against the Plonky2 test vectors. `test_byz.py` runs one round and checks
that honest proofs are accepted and every attack is rejected.

Derived batch indices:

```
cd stark/prf/pure_python_v2
python test_byz.py
python run_stark.py --clients 50 --workers 4 --queries 148
python run_stark_byz.py --clients 50 --workers 4 --queries 148
```

Options:

- `--queries` is the number of FRI queries. 148 gives about 100 bits of proven soundness and is the
  setting of the paper. The default, 55, is faster and good enough for testing.
- `--audit all` (default) makes every client check the proof behind every other aggregated update;
  `--audit k` checks k random ones.
- `--workers` is the number of client processes that prove at the same time.

## Other experiments

[`stark/analysis`](stark/analysis):

| Command | What it does |
|---|---|
| `python audit_soundness.py --engine seed --workers 10` | tampered proofs, changed public inputs, cheating clients and a cheating server; `--engine prf` for the derived variant |
| `python bench_scaling.py --workers 7 --queries 148` | proof cost against batch size, model size and number of clients |
| `python bench_proven100.py` | proof cost at 55, 110 and 148 queries |
| `python inprotocol_spotcheck.py --workers 2` | attacks within the protocol, checked with the real prover |

`audit_soundness.py` and `inprotocol_spotcheck.py` read the number of queries from the environment
variable `ZKFL_FRI_QUERIES` (`$env:ZKFL_FRI_QUERIES=148` in PowerShell,
`export ZKFL_FRI_QUERIES=148` in bash).

[`FL/robust_baselines`](FL/robust_baselines) (plain-FL code, 10 seeds):

| Command | What it does |
|---|---|
| `python run_robust.py --workers 4` | FedAvg, median, trimmed mean, Krum, Multi-Krum and verified aggregation under 30% Byzantine clients |
| `python run_inprotocol_attacks.py --workers 2` | label flip, push and backdoor attacks that stay within the protocol; add `--split noniid` for label-skewed clients |
| `python run_server_selection.py --workers 4` | a server that picks the accepted set to lower the AUC |
| `python float_reference.py` | the same training in floating point |
| `python gradient_inversion.py` | what a single update reveals to the server |
| `python fixed_lr_control.py --workers 4` | constant learning rate against the decaying one |
| `python logit_range.py --workers 4` | largest logit over all rows (range check of the client AIR) |

## Parameters

| | |
|---|---|
| Clients | 50; 15 of them Byzantine in the attack runs |
| Model | logistic regression, 23 features + bias, cubic approximation of the sigmoid |
| Training | 2 local steps of batch 32, learning rate 0.5 times 0.8 per round, clip τ = 1, stop when the L2 change of the model is below 0.01, at most 30 rounds |
| Fixed point | 16 fractional bits |
| Field | Goldilocks, p = 2^64 − 2^32 + 1; challenges in the quadratic extension |
| Hash inside the AIR | Poseidon, Plonky2 instance (width 12) |
| Hash for Merkle trees and Fiat–Shamir | BLAKE2b |
| FRI | blow-up 32, rate 1/4, 148 queries |
| zk-SNARK | BN254, Pedersen commitments on Baby Jubjub |

## Running time

The provers are plain Python, so the zk-STARK runs are slow. With 148 queries, a client proof takes about
9 minutes and the aggregation proof about 5 minutes. A full 50-client run took around 30 hours on one
desktop with 4 workers. For a quick test, use `--queries 55` and fewer clients.

## Outputs

Results are JSON files, plus a PDF report for the main runs.

- Plain FL and the scripts in `FL/robust_baselines` and `stark/analysis` write to a `results` folder
  next to the script.
- zk-SNARK FL writes to `snark/0_percent_byzantine` and `snark/30_percent_byzantine`.
- zk-STARK FL writes to `all_honest/results_s148` and `30_percent_byzantine/results_s148` inside the
  variant's folder (`results` when 55 queries are used).

These folders, the dataset and the SNARK keys are listed in `.gitignore`.

## License

MIT, see [LICENSE](LICENSE).
