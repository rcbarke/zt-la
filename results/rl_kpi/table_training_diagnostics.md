# Training diagnostics (Part II K5/K6). K5 is the diagonal-Gaussian policy differential entropy at the selected checkpoint (nats); epsilon-greedy learners report the exploration-schedule endpoint as the analog. K6 is the first feasible deterministic-eval iteration (convergence) and the iteration-normalized AUC of the eval-objective learning curve (stability proxy). Characterization KPIs; no pass/fail threshold.

| Learner | Run | Variant | Seed | K5 entropy (nats) | K5 analog eps_final | K6 conv. iter | K6 AUC (LC) | Iterations | Evals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dqn | dqn_run5 | dqn_zt_la | 0 | -- | 0.050 | not converged | 0.140 | 680 | 34 |
| dqn | dqn_run5 | dqn_zt_la_fch | 0 | -- | 0.050 | not converged | 0.138 | 1000 | 50 |
| ppo | ppo_zt_la_run5 | full_ppo_zt_la | 0 | 4.246 | -- | not converged | 0.145 | 2500 | 125 |
