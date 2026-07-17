# Zero-Trust CSI Verifier evidence-stream ablations at the frozen per-ablation theta_trust on the held-out blocked_kfold test partition. Each entry summarizes the stratified per-cell distribution (channel x attack family x strength x baseline controller x traffic profile; all seeds) as median (worst); no pooled accuracy is reported. FAR = tampered report granted authority; FRR = honest report rejected; tail-miss counted on event-window slots only. Channel-reference evidence is oracle-mediated on the v1 release.

| Evidence ablation | FAR CQI/SINR bias med (max) | FAR Oscillatory med (max) | FAR Targeted tail med (max) | FAR Spatial RI med (max) | FAR Spatial PMI med (max) | FAR HARQ tamper med (max) | FRR med (max) | Tail-miss med (max) | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reported-only | 0.018 (0.921) | 0.787 (1.000) | 0.543 (0.931) | 0.815 (0.921) | 0.032 (0.270) | 0.790 (1.000) | 0.248 (1.000) | 0.543 (0.931) | 5 |
| HARQ/BLER-only | 0.354 (0.953) | 0.152 (0.942) | 0.160 (0.401) | 0.240 (0.971) | 0.259 (0.866) | 0.000 (0.182) | 0.697 (0.929) | 0.160 (0.401) | 5 |
| Channel-ref (oracle) | 0.000 (0.028) | 0.000 (0.028) | 0.000 (0.000) | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.015) | 0.000 (0.000) | 5 |
| Spatial plausibility | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.500) | 1.000 (1.000) | 1.000 (1.000) | 0.000 (1.000) | 1.000 (1.000) | 5 |
| Controller-state | 0.087 (0.870) | 0.108 (0.914) | 0.093 (0.286) | 0.096 (0.939) | 0.089 (0.888) | 0.338 (0.973) | 0.876 (1.000) | 0.093 (0.286) | 5 |
| Full fusion (MoE) | 0.000 (0.034) | 0.000 (0.049) | 0.000 (0.000) | 0.000 (0.500) | 0.274 (0.361) | 0.065 (0.857) | 0.000 (1.000) | 0.000 (0.000) | 5 |
