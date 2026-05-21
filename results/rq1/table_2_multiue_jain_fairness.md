# Multi-UE Jain fairness. Lockstep block (single per-allocator Jain CI per attack on the rank-1 multi-UE channel) followed by selective block (per-target-UE cell-wide and spared-only Jain CIs on the rank-2 MIMO channel).

| Regime | Channel | Allocator | Attack | Target UE | n_shards | Throughput Jain (mean [CI]) | PRB Jain (mean [CI]) | Spared Jain (mean [CI]) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lockstep | urban_canyon_multiue | pf | harq_tamper | -- | 36 | 0.9991 [0.9988, 0.9993] | 0.9936 [0.9914, 0.9957] | -- |
| lockstep | urban_canyon_multiue | pf | null | -- | 6 | 0.9993 [0.9986, 0.9997] | 0.9944 [0.9905, 0.9982] | -- |
| lockstep | urban_canyon_multiue | pf | over_report | -- | 990 | 0.9386 [0.9286, 0.9481] | 0.8164 [0.7988, 0.8341] | -- |
| lockstep | urban_canyon_multiue | pf | ri_inflate | -- | 264 | 0.8090 [0.7930, 0.8252] | 0.5098 [0.4697, 0.5507] | -- |
| lockstep | urban_canyon_multiue | round_robin | harq_tamper | -- | 36 | 0.9938 [0.9910, 0.9963] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | null | -- | 6 | 0.9941 [0.9885, 0.9989] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | over_report | -- | 990 | 0.9010 [0.8899, 0.9116] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | ri_inflate | -- | 264 | 0.8276 [0.8135, 0.8417] | 1.0000 [1.0000, 1.0000] | -- |
| selective | urban_canyon_multiue | pf | oscillatory | 0 | 225 | 0.9990 [0.9989, 0.9991] | -- | 0.9994 [0.9994, 0.9995] |
| selective | urban_canyon_multiue | pf | oscillatory | 1 | 225 | 0.9989 [0.9987, 0.9990] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | pf | oscillatory | 2 | 225 | 0.9987 [0.9985, 0.9989] | -- | 0.9992 [0.9991, 0.9993] |
| selective | urban_canyon_multiue | pf | oscillatory | 3 | 225 | 0.9988 [0.9986, 0.9990] | -- | 0.9992 [0.9991, 0.9993] |
| selective | urban_canyon_multiue | pf | over_report | 0 | 225 | 0.9573 [0.9457, 0.9685] | -- | 0.9969 [0.9958, 0.9978] |
| selective | urban_canyon_multiue | pf | over_report | 1 | 225 | 0.9474 [0.9338, 0.9604] | -- | 0.9917 [0.9881, 0.9948] |
| selective | urban_canyon_multiue | pf | over_report | 2 | 225 | 0.9577 [0.9451, 0.9698] | -- | 0.9891 [0.9850, 0.9929] |
| selective | urban_canyon_multiue | pf | over_report | 3 | 225 | 0.9596 [0.9477, 0.9707] | -- | 0.9933 [0.9905, 0.9958] |
| selective | urban_canyon_multiue | pf | under_report | 0 | 225 | 0.9991 [0.9990, 0.9992] | -- | 0.9994 [0.9993, 0.9995] |
| selective | urban_canyon_multiue | pf | under_report | 1 | 225 | 0.9988 [0.9987, 0.9989] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | pf | under_report | 2 | 225 | 0.9987 [0.9985, 0.9988] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | pf | under_report | 3 | 225 | 0.9989 [0.9988, 0.9991] | -- | 0.9992 [0.9991, 0.9993] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 0 | 225 | 0.9944 [0.9937, 0.9951] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 1 | 225 | 0.9637 [0.9551, 0.9720] | -- | 0.9954 [0.9945, 0.9962] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 2 | 225 | 0.9804 [0.9757, 0.9847] | -- | 0.9954 [0.9946, 0.9961] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 3 | 225 | 0.9797 [0.9751, 0.9839] | -- | 0.9946 [0.9938, 0.9953] |
| selective | urban_canyon_multiue | round_robin | over_report | 0 | 225 | 0.9196 [0.9058, 0.9331] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | over_report | 1 | 225 | 0.9174 [0.9036, 0.9311] | -- | 0.9954 [0.9945, 0.9962] |
| selective | urban_canyon_multiue | round_robin | over_report | 2 | 225 | 0.9189 [0.9051, 0.9324] | -- | 0.9954 [0.9946, 0.9961] |
| selective | urban_canyon_multiue | round_robin | over_report | 3 | 225 | 0.9204 [0.9067, 0.9337] | -- | 0.9946 [0.9938, 0.9953] |
| selective | urban_canyon_multiue | round_robin | under_report | 0 | 225 | 0.9867 [0.9855, 0.9879] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | under_report | 1 | 225 | 0.9863 [0.9850, 0.9875] | -- | 0.9954 [0.9945, 0.9962] |
| selective | urban_canyon_multiue | round_robin | under_report | 2 | 225 | 0.9861 [0.9847, 0.9875] | -- | 0.9954 [0.9946, 0.9961] |
| selective | urban_canyon_multiue | round_robin | under_report | 3 | 225 | 0.9867 [0.9853, 0.9881] | -- | 0.9946 [0.9938, 0.9953] |
| selective | urban_canyon_multiue_mimo | pf | null | 0 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 1 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 2 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 3 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 0 | 30 | 0.9990 [0.9988, 0.9992] | -- | 0.9990 [0.9988, 0.9993] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 1 | 30 | 0.9986 [0.9981, 0.9989] | -- | 0.9992 [0.9990, 0.9995] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 2 | 30 | 0.9991 [0.9989, 0.9994] | -- | 0.9991 [0.9989, 0.9994] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 3 | 30 | 0.9989 [0.9987, 0.9992] | -- | 0.9990 [0.9988, 0.9993] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 0 | 60 | 0.7829 [0.7520, 0.8166] | -- | 0.9606 [0.9501, 0.9707] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 1 | 60 | 0.7926 [0.7631, 0.8247] | -- | 0.9737 [0.9639, 0.9827] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 2 | 60 | 0.7875 [0.7569, 0.8208] | -- | 0.9668 [0.9549, 0.9780] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 3 | 60 | 0.7970 [0.7681, 0.8281] | -- | 0.9795 [0.9727, 0.9856] |
| selective | urban_canyon_multiue_mimo | round_robin | null | 0 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 1 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 2 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 3 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 0 | 30 | 0.9943 [0.9926, 0.9958] | -- | 0.9981 [0.9974, 0.9987] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 1 | 30 | 0.9930 [0.9907, 0.9951] | -- | 0.9980 [0.9974, 0.9987] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 2 | 30 | 0.9938 [0.9919, 0.9956] | -- | 0.9978 [0.9970, 0.9985] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 3 | 30 | 0.9932 [0.9909, 0.9953] | -- | 0.9985 [0.9980, 0.9988] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 0 | 60 | 0.8109 [0.7857, 0.8399] | -- | 0.9981 [0.9976, 0.9986] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 1 | 60 | 0.8109 [0.7857, 0.8399] | -- | 0.9980 [0.9976, 0.9985] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 2 | 60 | 0.8107 [0.7855, 0.8398] | -- | 0.9978 [0.9973, 0.9983] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 3 | 60 | 0.8111 [0.7860, 0.8401] | -- | 0.9985 [0.9982, 0.9987] |
