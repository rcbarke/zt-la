# Multi-UE Jain fairness. Lockstep block (single per-allocator Jain CI per attack on the rank-1 multi-UE channel) followed by selective block (per-target-UE cell-wide and spared-only Jain CIs on the rank-2 MIMO channel).

| Regime | Channel | Allocator | Attack | Target UE | n_shards | Throughput Jain (mean [CI]) | PRB Jain (mean [CI]) | Spared Jain (mean [CI]) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lockstep | urban_canyon_multiue | pf | harq_tamper | -- | 90 | 0.9990 [0.9988, 0.9992] | 0.9941 [0.9926, 0.9955] | -- |
| lockstep | urban_canyon_multiue | pf | null | -- | 15 | 0.9992 [0.9988, 0.9996] | 0.9953 [0.9923, 0.9981] | -- |
| lockstep | urban_canyon_multiue | pf | over_report | -- | 1125 | 0.9749 [0.9677, 0.9814] | 0.9432 [0.9334, 0.9527] | -- |
| lockstep | urban_canyon_multiue | pf | ri_inflate | -- | 300 | 0.8312 [0.8151, 0.8473] | 0.5661 [0.5256, 0.6070] | -- |
| lockstep | urban_canyon_multiue | round_robin | harq_tamper | -- | 90 | 0.9938 [0.9924, 0.9953] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | null | -- | 15 | 0.9946 [0.9915, 0.9973] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | over_report | -- | 1125 | 0.9586 [0.9512, 0.9652] | 1.0000 [1.0000, 1.0000] | -- |
| lockstep | urban_canyon_multiue | round_robin | ri_inflate | -- | 300 | 0.8474 [0.8334, 0.8616] | 1.0000 [1.0000, 1.0000] | -- |
| selective | urban_canyon_multiue | pf | oscillatory | 0 | 225 | 0.9991 [0.9989, 0.9992] | -- | 0.9994 [0.9994, 0.9995] |
| selective | urban_canyon_multiue | pf | oscillatory | 1 | 225 | 0.9990 [0.9989, 0.9991] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | pf | oscillatory | 2 | 225 | 0.9989 [0.9987, 0.9990] | -- | 0.9993 [0.9992, 0.9994] |
| selective | urban_canyon_multiue | pf | oscillatory | 3 | 225 | 0.9989 [0.9988, 0.9991] | -- | 0.9992 [0.9991, 0.9993] |
| selective | urban_canyon_multiue | pf | over_report | 0 | 225 | 0.9861 [0.9789, 0.9928] | -- | 0.9990 [0.9988, 0.9992] |
| selective | urban_canyon_multiue | pf | over_report | 1 | 225 | 0.9819 [0.9724, 0.9904] | -- | 0.9962 [0.9937, 0.9982] |
| selective | urban_canyon_multiue | pf | over_report | 2 | 225 | 0.9830 [0.9737, 0.9912] | -- | 0.9958 [0.9929, 0.9981] |
| selective | urban_canyon_multiue | pf | over_report | 3 | 225 | 0.9858 [0.9780, 0.9927] | -- | 0.9973 [0.9954, 0.9988] |
| selective | urban_canyon_multiue | pf | under_report | 0 | 225 | 0.9990 [0.9989, 0.9991] | -- | 0.9994 [0.9993, 0.9994] |
| selective | urban_canyon_multiue | pf | under_report | 1 | 225 | 0.9989 [0.9988, 0.9990] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | pf | under_report | 2 | 225 | 0.9988 [0.9986, 0.9989] | -- | 0.9991 [0.9990, 0.9993] |
| selective | urban_canyon_multiue | pf | under_report | 3 | 225 | 0.9988 [0.9987, 0.9990] | -- | 0.9991 [0.9990, 0.9992] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 0 | 225 | 0.9946 [0.9938, 0.9953] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 1 | 225 | 0.9862 [0.9831, 0.9889] | -- | 0.9956 [0.9947, 0.9964] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 2 | 225 | 0.9867 [0.9835, 0.9895] | -- | 0.9957 [0.9949, 0.9964] |
| selective | urban_canyon_multiue | round_robin | oscillatory | 3 | 225 | 0.9864 [0.9832, 0.9892] | -- | 0.9947 [0.9939, 0.9954] |
| selective | urban_canyon_multiue | round_robin | over_report | 0 | 225 | 0.9657 [0.9573, 0.9734] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | over_report | 1 | 225 | 0.9630 [0.9545, 0.9708] | -- | 0.9956 [0.9947, 0.9964] |
| selective | urban_canyon_multiue | round_robin | over_report | 2 | 225 | 0.9648 [0.9564, 0.9726] | -- | 0.9957 [0.9949, 0.9964] |
| selective | urban_canyon_multiue | round_robin | over_report | 3 | 225 | 0.9667 [0.9584, 0.9743] | -- | 0.9947 [0.9939, 0.9954] |
| selective | urban_canyon_multiue | round_robin | under_report | 0 | 225 | 0.9882 [0.9872, 0.9893] | -- | 0.9949 [0.9941, 0.9956] |
| selective | urban_canyon_multiue | round_robin | under_report | 1 | 225 | 0.9881 [0.9871, 0.9891] | -- | 0.9956 [0.9947, 0.9964] |
| selective | urban_canyon_multiue | round_robin | under_report | 2 | 225 | 0.9879 [0.9869, 0.9891] | -- | 0.9957 [0.9949, 0.9964] |
| selective | urban_canyon_multiue | round_robin | under_report | 3 | 225 | 0.9887 [0.9876, 0.9898] | -- | 0.9947 [0.9939, 0.9954] |
| selective | urban_canyon_multiue_mimo | pf | null | 0 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 1 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 2 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | null | 3 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 0 | 30 | 0.9992 [0.9989, 0.9995] | -- | 0.9993 [0.9991, 0.9995] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 1 | 30 | 0.9986 [0.9982, 0.9990] | -- | 0.9991 [0.9988, 0.9994] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 2 | 30 | 0.9991 [0.9988, 0.9993] | -- | 0.9991 [0.9988, 0.9994] |
| selective | urban_canyon_multiue_mimo | pf | pmi_randomize | 3 | 30 | 0.9990 [0.9987, 0.9992] | -- | 0.9993 [0.9990, 0.9995] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 0 | 60 | 0.7860 [0.7554, 0.8189] | -- | 0.9647 [0.9534, 0.9748] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 1 | 60 | 0.7873 [0.7569, 0.8204] | -- | 0.9664 [0.9549, 0.9768] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 2 | 60 | 0.7870 [0.7559, 0.8204] | -- | 0.9660 [0.9538, 0.9774] |
| selective | urban_canyon_multiue_mimo | pf | ri_inflate | 3 | 60 | 0.7965 [0.7679, 0.8280] | -- | 0.9788 [0.9729, 0.9843] |
| selective | urban_canyon_multiue_mimo | round_robin | null | 0 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 1 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 2 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | null | 3 | 0 | -- | -- | -- |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 0 | 30 | 0.9883 [0.9835, 0.9924] | -- | 0.9976 [0.9966, 0.9985] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 1 | 30 | 0.9866 [0.9814, 0.9912] | -- | 0.9976 [0.9967, 0.9984] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 2 | 30 | 0.9875 [0.9822, 0.9920] | -- | 0.9975 [0.9963, 0.9985] |
| selective | urban_canyon_multiue_mimo | round_robin | pmi_randomize | 3 | 30 | 0.9856 [0.9800, 0.9906] | -- | 0.9983 [0.9978, 0.9987] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 0 | 60 | 0.8105 [0.7853, 0.8395] | -- | 0.9976 [0.9969, 0.9982] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 1 | 60 | 0.8105 [0.7853, 0.8395] | -- | 0.9976 [0.9970, 0.9982] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 2 | 60 | 0.8104 [0.7852, 0.8395] | -- | 0.9975 [0.9966, 0.9982] |
| selective | urban_canyon_multiue_mimo | round_robin | ri_inflate | 3 | 60 | 0.8109 [0.7858, 0.8398] | -- | 0.9983 [0.9980, 0.9986] |
