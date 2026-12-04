
## Task quality (one greedy completion per task)

Timing repeats are not independent quality samples. Scores use repeat 0, including greedy mismatches.

| Policy | GSM8K accuracy | GSM8K tasks | HumanEval pass@1 | HumanEval tasks |
|---|---:|---:|---:|---:|
| frozen_context | 0.1667 | 30 | 0.0000 | 30 |
| del | 0.1667 | 30 | 0.0000 | 30 |
| thompson | 0.1667 | 30 | 0.0000 | 30 |
| dynamic_k | 0.1667 | 30 | 0.0000 | 30 |
| bandit | 0.1667 | 30 | 0.0000 | 30 |
| exp3 | 0.1667 | 30 | 0.0000 | 30 |
| never_observe | 0.1667 | 30 | 0.0000 | 30 |
| fixed | 0.1667 | 30 | 0.0000 | 30 |
| always_observe | 0.1667 | 30 | 0.0000 | 30 |
| adaptive | 0.1667 | 30 | 0.0000 | 30 |
| fixed_d12_k3 | 0.1667 | 30 | 0.0000 | 30 |
| selected_observe | 0.1667 | 30 | 0.0000 | 30 |
| ordinary | 0.1667 | 30 | 0.0000 | 30 |
