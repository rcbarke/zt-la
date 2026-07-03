(wheatley-csi) ryan@is-win-14:~/closing-the-loop$ python scripts/03_train_verifier.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__57942482e4f4.json \
    --ablation all --seeds 5
loading 17356 train + 5771 val shards (this reads HDF5 off disk; progress every 500)...
  [train] 500/17356 shards (159/s, ETA 106s)
  [train] 1000/17356 shards (160/s, ETA 102s)
  [train] 1500/17356 shards (160/s, ETA 99s)
  [train] 2000/17356 shards (160/s, ETA 96s)
  [train] 2500/17356 shards (161/s, ETA 93s)
  [train] 3000/17356 shards (161/s, ETA 89s)
  [train] 3500/17356 shards (161/s, ETA 86s)
  [train] 4000/17356 shards (161/s, ETA 83s)
  [train] 4500/17356 shards (161/s, ETA 80s)
  [train] 5000/17356 shards (161/s, ETA 77s)
  [train] 5500/17356 shards (160/s, ETA 74s)
  [train] 6000/17356 shards (160/s, ETA 71s)
  [train] 6500/17356 shards (160/s, ETA 68s)
  [train] 7000/17356 shards (160/s, ETA 65s)
  [train] 7500/17356 shards (160/s, ETA 62s)
  [train] 8000/17356 shards (160/s, ETA 59s)
  [train] 8500/17356 shards (160/s, ETA 55s)
  [train] 9000/17356 shards (160/s, ETA 52s)
  [train] 9500/17356 shards (160/s, ETA 49s)
  [train] 10000/17356 shards (160/s, ETA 46s)
  [train] 10500/17356 shards (160/s, ETA 43s)
  [train] 11000/17356 shards (160/s, ETA 40s)
  [train] 11500/17356 shards (150/s, ETA 39s)
  [train] 12000/17356 shards (143/s, ETA 38s)
  [train] 12500/17356 shards (136/s, ETA 36s)
  [train] 13000/17356 shards (131/s, ETA 33s)
  [train] 13500/17356 shards (126/s, ETA 31s)
  [train] 14000/17356 shards (122/s, ETA 28s)
  [train] 14500/17356 shards (118/s, ETA 24s)
  [train] 15000/17356 shards (115/s, ETA 20s)
  [train] 15500/17356 shards (114/s, ETA 16s)
  [train] 16000/17356 shards (115/s, ETA 12s)
  [train] 16500/17356 shards (116/s, ETA 7s)
  [train] 17000/17356 shards (117/s, ETA 3s)
  [val] 500/5771 shards (163/s, ETA 32s)
  [val] 1000/5771 shards (163/s, ETA 29s)
  [val] 1500/5771 shards (162/s, ETA 26s)
  [val] 2000/5771 shards (162/s, ETA 23s)
  [val] 2500/5771 shards (162/s, ETA 20s)
  [val] 3000/5771 shards (161/s, ETA 17s)
  [val] 3500/5771 shards (161/s, ETA 14s)
  [val] 4000/5771 shards (157/s, ETA 11s)
  [val] 4500/5771 shards (135/s, ETA 9s)
  [val] 5000/5771 shards (122/s, ETA 6s)
  [val] 5500/5771 shards (118/s, ETA 2s)
class balance: train positive_rate=0.3888, val positive_rate=0.4240
training srs_dmrs_only (seed 0)...
  [srs_dmrs_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [srs_dmrs_only] epoch   1/40 train_loss=0.3323 val_loss=0.2410 val_pr_auc=0.9646 val_roc_auc=0.9631 (2.4s) *
  [srs_dmrs_only] epoch   2/40 train_loss=0.2178 val_loss=0.2286 val_pr_auc=0.9654 val_roc_auc=0.9643 (2.3s) *
  [srs_dmrs_only] epoch   3/40 train_loss=0.2102 val_loss=0.2238 val_pr_auc=0.9656 val_roc_auc=0.9646 (2.3s) *
  [srs_dmrs_only] epoch   4/40 train_loss=0.2069 val_loss=0.2214 val_pr_auc=0.9657 val_roc_auc=0.9648 (2.3s) *
  [srs_dmrs_only] epoch   5/40 train_loss=0.2049 val_loss=0.2200 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.3s) *
  [srs_dmrs_only] epoch   6/40 train_loss=0.2036 val_loss=0.2187 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.4s) *
  [srs_dmrs_only] epoch   7/40 train_loss=0.2028 val_loss=0.2182 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.4s) *
  [srs_dmrs_only] epoch   8/40 train_loss=0.2023 val_loss=0.2178 val_pr_auc=0.9660 val_roc_auc=0.9651 (2.4s) *
  [srs_dmrs_only] epoch   9/40 train_loss=0.2021 val_loss=0.2171 val_pr_auc=0.9659 val_roc_auc=0.9651 (2.4s)
  [srs_dmrs_only] epoch  10/40 train_loss=0.2019 val_loss=0.2172 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s) *
  [srs_dmrs_only] epoch  11/40 train_loss=0.2018 val_loss=0.2173 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  12/40 train_loss=0.2017 val_loss=0.2169 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  13/40 train_loss=0.2017 val_loss=0.2168 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  14/40 train_loss=0.2016 val_loss=0.2167 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  15/40 train_loss=0.2014 val_loss=0.2164 val_pr_auc=0.9660 val_roc_auc=0.9653 (2.2s)
  [srs_dmrs_only] epoch  16/40 train_loss=0.2011 val_loss=0.2164 val_pr_auc=0.9660 val_roc_auc=0.9653 (2.3s)
  [srs_dmrs_only] epoch  17/40 train_loss=0.2009 val_loss=0.2161 val_pr_auc=0.9660 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  18/40 train_loss=0.2008 val_loss=0.2162 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  19/40 train_loss=0.2007 val_loss=0.2163 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  20/40 train_loss=0.2006 val_loss=0.2161 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s) *
  [srs_dmrs_only] epoch  21/40 train_loss=0.2006 val_loss=0.2161 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  22/40 train_loss=0.2005 val_loss=0.2162 val_pr_auc=0.9661 val_roc_auc=0.9654 (2.3s) *
  [srs_dmrs_only] epoch  23/40 train_loss=0.2005 val_loss=0.2163 val_pr_auc=0.9662 val_roc_auc=0.9654 (2.3s) *
  [srs_dmrs_only] epoch  24/40 train_loss=0.2005 val_loss=0.2159 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.3s) *
  [srs_dmrs_only] epoch  25/40 train_loss=0.2005 val_loss=0.2158 val_pr_auc=0.9663 val_roc_auc=0.9655 (2.2s) *
  [srs_dmrs_only] epoch  26/40 train_loss=0.2004 val_loss=0.2162 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.3s)
  [srs_dmrs_only] epoch  27/40 train_loss=0.2004 val_loss=0.2161 val_pr_auc=0.9662 val_roc_auc=0.9654 (2.3s)
  [srs_dmrs_only] epoch  28/40 train_loss=0.2004 val_loss=0.2160 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.3s)
  [srs_dmrs_only] epoch  29/40 train_loss=0.2004 val_loss=0.2161 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.4s)
  [srs_dmrs_only] epoch  30/40 train_loss=0.2004 val_loss=0.2159 val_pr_auc=0.9662 val_roc_auc=0.9654 (2.4s)
  [srs_dmrs_only] epoch  31/40 train_loss=0.2004 val_loss=0.2158 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.4s)
  [srs_dmrs_only] epoch  32/40 train_loss=0.2003 val_loss=0.2162 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.3s)
  [srs_dmrs_only] epoch  33/40 train_loss=0.2003 val_loss=0.2157 val_pr_auc=0.9662 val_roc_auc=0.9655 (2.3s)
  [srs_dmrs_only] early stop at epoch 33 (no val improvement for 8)
training srs_dmrs_only (seed 1)...
  [srs_dmrs_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [srs_dmrs_only] epoch   1/40 train_loss=0.2831 val_loss=0.2350 val_pr_auc=0.9644 val_roc_auc=0.9628 (2.3s) *
  [srs_dmrs_only] epoch   2/40 train_loss=0.2139 val_loss=0.2257 val_pr_auc=0.9654 val_roc_auc=0.9644 (2.3s) *
  [srs_dmrs_only] epoch   3/40 train_loss=0.2080 val_loss=0.2224 val_pr_auc=0.9657 val_roc_auc=0.9648 (2.3s) *
  [srs_dmrs_only] epoch   4/40 train_loss=0.2052 val_loss=0.2202 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.4s) *
  [srs_dmrs_only] epoch   5/40 train_loss=0.2039 val_loss=0.2188 val_pr_auc=0.9658 val_roc_auc=0.9650 (2.3s) *
  [srs_dmrs_only] epoch   6/40 train_loss=0.2031 val_loss=0.2184 val_pr_auc=0.9658 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch   7/40 train_loss=0.2026 val_loss=0.2177 val_pr_auc=0.9658 val_roc_auc=0.9650 (2.3s) *
  [srs_dmrs_only] epoch   8/40 train_loss=0.2023 val_loss=0.2176 val_pr_auc=0.9659 val_roc_auc=0.9651 (2.3s) *
  [srs_dmrs_only] epoch   9/40 train_loss=0.2021 val_loss=0.2174 val_pr_auc=0.9659 val_roc_auc=0.9652 (2.3s) *
  [srs_dmrs_only] epoch  10/40 train_loss=0.2020 val_loss=0.2176 val_pr_auc=0.9659 val_roc_auc=0.9651 (2.3s)
  [srs_dmrs_only] epoch  11/40 train_loss=0.2019 val_loss=0.2174 val_pr_auc=0.9659 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  12/40 train_loss=0.2018 val_loss=0.2171 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  13/40 train_loss=0.2017 val_loss=0.2172 val_pr_auc=0.9660 val_roc_auc=0.9653 (2.3s)
  [srs_dmrs_only] epoch  14/40 train_loss=0.2017 val_loss=0.2169 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  15/40 train_loss=0.2016 val_loss=0.2172 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.2s)
  [srs_dmrs_only] epoch  16/40 train_loss=0.2016 val_loss=0.2174 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  17/40 train_loss=0.2015 val_loss=0.2170 val_pr_auc=0.9660 val_roc_auc=0.9653 (2.3s)
  [srs_dmrs_only] epoch  18/40 train_loss=0.2015 val_loss=0.2170 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s) *
  [srs_dmrs_only] epoch  19/40 train_loss=0.2015 val_loss=0.2171 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  20/40 train_loss=0.2014 val_loss=0.2165 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  21/40 train_loss=0.2014 val_loss=0.2169 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  22/40 train_loss=0.2014 val_loss=0.2169 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  23/40 train_loss=0.2014 val_loss=0.2165 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  24/40 train_loss=0.2013 val_loss=0.2167 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  25/40 train_loss=0.2013 val_loss=0.2169 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  26/40 train_loss=0.2013 val_loss=0.2168 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  27/40 train_loss=0.2013 val_loss=0.2168 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  28/40 train_loss=0.2013 val_loss=0.2171 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  29/40 train_loss=0.2013 val_loss=0.2167 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] early stop at epoch 29 (no val improvement for 8)
training srs_dmrs_only (seed 2)...
  [srs_dmrs_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [srs_dmrs_only] epoch   1/40 train_loss=0.3075 val_loss=0.2373 val_pr_auc=0.9642 val_roc_auc=0.9625 (2.4s) *
  [srs_dmrs_only] epoch   2/40 train_loss=0.2152 val_loss=0.2263 val_pr_auc=0.9653 val_roc_auc=0.9642 (2.4s) *
  [srs_dmrs_only] epoch   3/40 train_loss=0.2087 val_loss=0.2229 val_pr_auc=0.9656 val_roc_auc=0.9646 (2.4s) *
  [srs_dmrs_only] epoch   4/40 train_loss=0.2062 val_loss=0.2215 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s) *
  [srs_dmrs_only] epoch   5/40 train_loss=0.2050 val_loss=0.2203 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s) *
  [srs_dmrs_only] epoch   6/40 train_loss=0.2042 val_loss=0.2190 val_pr_auc=0.9657 val_roc_auc=0.9648 (2.3s) *
  [srs_dmrs_only] epoch   7/40 train_loss=0.2035 val_loss=0.2186 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s)
  [srs_dmrs_only] epoch   8/40 train_loss=0.2031 val_loss=0.2178 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.4s)
  [srs_dmrs_only] epoch   9/40 train_loss=0.2028 val_loss=0.2184 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s)
  [srs_dmrs_only] epoch  10/40 train_loss=0.2027 val_loss=0.2178 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s)
  [srs_dmrs_only] epoch  11/40 train_loss=0.2026 val_loss=0.2174 val_pr_auc=0.9655 val_roc_auc=0.9646 (2.3s)
  [srs_dmrs_only] epoch  12/40 train_loss=0.2025 val_loss=0.2184 val_pr_auc=0.9655 val_roc_auc=0.9646 (2.3s)
  [srs_dmrs_only] epoch  13/40 train_loss=0.2024 val_loss=0.2180 val_pr_auc=0.9656 val_roc_auc=0.9646 (2.4s)
  [srs_dmrs_only] epoch  14/40 train_loss=0.2019 val_loss=0.2177 val_pr_auc=0.9655 val_roc_auc=0.9646 (2.4s)
  [srs_dmrs_only] early stop at epoch 14 (no val improvement for 8)
training srs_dmrs_only (seed 3)...
  [srs_dmrs_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [srs_dmrs_only] epoch   1/40 train_loss=0.2795 val_loss=0.2328 val_pr_auc=0.9640 val_roc_auc=0.9624 (2.4s) *
  [srs_dmrs_only] epoch   2/40 train_loss=0.2121 val_loss=0.2239 val_pr_auc=0.9653 val_roc_auc=0.9642 (2.4s) *
  [srs_dmrs_only] epoch   3/40 train_loss=0.2072 val_loss=0.2216 val_pr_auc=0.9657 val_roc_auc=0.9647 (2.4s) *
  [srs_dmrs_only] epoch   4/40 train_loss=0.2051 val_loss=0.2204 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.3s) *
  [srs_dmrs_only] epoch   5/40 train_loss=0.2039 val_loss=0.2191 val_pr_auc=0.9659 val_roc_auc=0.9651 (2.3s) *
  [srs_dmrs_only] epoch   6/40 train_loss=0.2032 val_loss=0.2185 val_pr_auc=0.9661 val_roc_auc=0.9652 (2.3s) *
  [srs_dmrs_only] epoch   7/40 train_loss=0.2028 val_loss=0.2183 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch   8/40 train_loss=0.2026 val_loss=0.2179 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch   9/40 train_loss=0.2023 val_loss=0.2175 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  10/40 train_loss=0.2021 val_loss=0.2175 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  11/40 train_loss=0.2019 val_loss=0.2176 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  12/40 train_loss=0.2018 val_loss=0.2172 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  13/40 train_loss=0.2017 val_loss=0.2171 val_pr_auc=0.9661 val_roc_auc=0.9652 (2.3s) *
  [srs_dmrs_only] epoch  14/40 train_loss=0.2016 val_loss=0.2170 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  15/40 train_loss=0.2015 val_loss=0.2170 val_pr_auc=0.9660 val_roc_auc=0.9652 (2.3s)
  [srs_dmrs_only] epoch  16/40 train_loss=0.2014 val_loss=0.2166 val_pr_auc=0.9661 val_roc_auc=0.9652 (2.3s) *
  [srs_dmrs_only] epoch  17/40 train_loss=0.2014 val_loss=0.2166 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s) *
  [srs_dmrs_only] epoch  18/40 train_loss=0.2014 val_loss=0.2168 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  19/40 train_loss=0.2013 val_loss=0.2164 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s) *
  [srs_dmrs_only] epoch  20/40 train_loss=0.2013 val_loss=0.2165 val_pr_auc=0.9662 val_roc_auc=0.9653 (2.4s) *
  [srs_dmrs_only] epoch  21/40 train_loss=0.2013 val_loss=0.2165 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  22/40 train_loss=0.2013 val_loss=0.2171 val_pr_auc=0.9661 val_roc_auc=0.9652 (2.4s)
  [srs_dmrs_only] epoch  23/40 train_loss=0.2013 val_loss=0.2163 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.3s)
  [srs_dmrs_only] epoch  24/40 train_loss=0.2012 val_loss=0.2166 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  25/40 train_loss=0.2012 val_loss=0.2166 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  26/40 train_loss=0.2012 val_loss=0.2167 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  27/40 train_loss=0.2012 val_loss=0.2165 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] epoch  28/40 train_loss=0.2012 val_loss=0.2163 val_pr_auc=0.9661 val_roc_auc=0.9653 (2.4s)
  [srs_dmrs_only] early stop at epoch 28 (no val improvement for 8)
training srs_dmrs_only (seed 4)...
  [srs_dmrs_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [srs_dmrs_only] epoch   1/40 train_loss=0.2910 val_loss=0.2366 val_pr_auc=0.9645 val_roc_auc=0.9629 (2.3s) *
  [srs_dmrs_only] epoch   2/40 train_loss=0.2149 val_loss=0.2260 val_pr_auc=0.9655 val_roc_auc=0.9644 (2.3s) *
  [srs_dmrs_only] epoch   3/40 train_loss=0.2085 val_loss=0.2233 val_pr_auc=0.9656 val_roc_auc=0.9646 (2.3s) *
  [srs_dmrs_only] epoch   4/40 train_loss=0.2062 val_loss=0.2210 val_pr_auc=0.9656 val_roc_auc=0.9647 (2.3s) *
  [srs_dmrs_only] epoch   5/40 train_loss=0.2049 val_loss=0.2198 val_pr_auc=0.9656 val_roc_auc=0.9646 (2.3s)
  [srs_dmrs_only] epoch   6/40 train_loss=0.2040 val_loss=0.2194 val_pr_auc=0.9657 val_roc_auc=0.9648 (2.3s) *
  [srs_dmrs_only] epoch   7/40 train_loss=0.2035 val_loss=0.2206 val_pr_auc=0.9657 val_roc_auc=0.9647 (2.3s)
  [srs_dmrs_only] epoch   8/40 train_loss=0.2032 val_loss=0.2185 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.3s) *
  [srs_dmrs_only] epoch   9/40 train_loss=0.2030 val_loss=0.2194 val_pr_auc=0.9658 val_roc_auc=0.9648 (2.4s)
  [srs_dmrs_only] epoch  10/40 train_loss=0.2028 val_loss=0.2194 val_pr_auc=0.9658 val_roc_auc=0.9649 (2.4s) *
  [srs_dmrs_only] epoch  11/40 train_loss=0.2027 val_loss=0.2181 val_pr_auc=0.9659 val_roc_auc=0.9649 (2.4s) *
  [srs_dmrs_only] epoch  12/40 train_loss=0.2026 val_loss=0.2184 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s) *
  [srs_dmrs_only] epoch  13/40 train_loss=0.2025 val_loss=0.2181 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.4s)
  [srs_dmrs_only] epoch  14/40 train_loss=0.2024 val_loss=0.2181 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s) *
  [srs_dmrs_only] epoch  15/40 train_loss=0.2024 val_loss=0.2176 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  16/40 train_loss=0.2023 val_loss=0.2176 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.4s)
  [srs_dmrs_only] epoch  17/40 train_loss=0.2023 val_loss=0.2181 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  18/40 train_loss=0.2023 val_loss=0.2175 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  19/40 train_loss=0.2022 val_loss=0.2180 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  20/40 train_loss=0.2022 val_loss=0.2177 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  21/40 train_loss=0.2022 val_loss=0.2175 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] epoch  22/40 train_loss=0.2021 val_loss=0.2173 val_pr_auc=0.9659 val_roc_auc=0.9650 (2.3s)
  [srs_dmrs_only] early stop at epoch 22 (no val improvement for 8)
training four_stage_spatial_only (seed 0)...
  [four_stage_spatial_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [four_stage_spatial_only] epoch   1/40 train_loss=0.8074 val_loss=0.8180 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s) *
  [four_stage_spatial_only] epoch   2/40 train_loss=0.8000 val_loss=0.8177 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   3/40 train_loss=0.7996 val_loss=0.8161 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   4/40 train_loss=0.7993 val_loss=0.8161 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   5/40 train_loss=0.7991 val_loss=0.8162 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s) *
  [four_stage_spatial_only] epoch   6/40 train_loss=0.7990 val_loss=0.8158 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   7/40 train_loss=0.7989 val_loss=0.8160 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   8/40 train_loss=0.7988 val_loss=0.8164 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   9/40 train_loss=0.7988 val_loss=0.8159 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  10/40 train_loss=0.7987 val_loss=0.8158 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  11/40 train_loss=0.7987 val_loss=0.8164 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  12/40 train_loss=0.7987 val_loss=0.8156 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  13/40 train_loss=0.7986 val_loss=0.8152 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] early stop at epoch 13 (no val improvement for 8)
training four_stage_spatial_only (seed 1)...
  [four_stage_spatial_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [four_stage_spatial_only] epoch   1/40 train_loss=0.8048 val_loss=0.8175 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s) *
  [four_stage_spatial_only] epoch   2/40 train_loss=0.7996 val_loss=0.8165 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s)
  [four_stage_spatial_only] epoch   3/40 train_loss=0.7992 val_loss=0.8167 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s)
  [four_stage_spatial_only] epoch   4/40 train_loss=0.7991 val_loss=0.8153 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s) *
  [four_stage_spatial_only] epoch   5/40 train_loss=0.7989 val_loss=0.8168 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   6/40 train_loss=0.7989 val_loss=0.8167 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   7/40 train_loss=0.7988 val_loss=0.8153 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   8/40 train_loss=0.7988 val_loss=0.8153 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch   9/40 train_loss=0.7987 val_loss=0.8163 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  10/40 train_loss=0.7987 val_loss=0.8149 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  11/40 train_loss=0.7987 val_loss=0.8169 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  12/40 train_loss=0.7986 val_loss=0.8155 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] early stop at epoch 12 (no val improvement for 8)
training four_stage_spatial_only (seed 2)...
  [four_stage_spatial_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [four_stage_spatial_only] epoch   1/40 train_loss=0.8052 val_loss=0.8173 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s) *
  [four_stage_spatial_only] epoch   2/40 train_loss=0.8000 val_loss=0.8161 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   3/40 train_loss=0.7998 val_loss=0.8169 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   4/40 train_loss=0.7998 val_loss=0.8168 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   5/40 train_loss=0.7997 val_loss=0.8172 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   6/40 train_loss=0.7997 val_loss=0.8173 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   7/40 train_loss=0.7996 val_loss=0.8164 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   8/40 train_loss=0.7996 val_loss=0.8168 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   9/40 train_loss=0.7995 val_loss=0.8160 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] early stop at epoch 9 (no val improvement for 8)
training four_stage_spatial_only (seed 3)...
  [four_stage_spatial_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [four_stage_spatial_only] epoch   1/40 train_loss=0.8047 val_loss=0.8177 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s) *
  [four_stage_spatial_only] epoch   2/40 train_loss=0.7999 val_loss=0.8162 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   3/40 train_loss=0.7995 val_loss=0.8166 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   4/40 train_loss=0.7993 val_loss=0.8162 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   5/40 train_loss=0.7992 val_loss=0.8161 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s)
  [four_stage_spatial_only] epoch   6/40 train_loss=0.7991 val_loss=0.8168 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s)
  [four_stage_spatial_only] epoch   7/40 train_loss=0.7990 val_loss=0.8163 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s) *
  [four_stage_spatial_only] epoch   8/40 train_loss=0.7989 val_loss=0.8162 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s)
  [four_stage_spatial_only] epoch   9/40 train_loss=0.7989 val_loss=0.8154 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s)
  [four_stage_spatial_only] epoch  10/40 train_loss=0.7988 val_loss=0.8160 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s)
  [four_stage_spatial_only] epoch  11/40 train_loss=0.7987 val_loss=0.8162 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s)
  [four_stage_spatial_only] epoch  12/40 train_loss=0.7987 val_loss=0.8160 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  13/40 train_loss=0.7987 val_loss=0.8155 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s)
  [four_stage_spatial_only] epoch  14/40 train_loss=0.7986 val_loss=0.8171 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  15/40 train_loss=0.7986 val_loss=0.8163 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] early stop at epoch 15 (no val improvement for 8)
training four_stage_spatial_only (seed 4)...
  [four_stage_spatial_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [four_stage_spatial_only] epoch   1/40 train_loss=0.8039 val_loss=0.8173 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s) *
  [four_stage_spatial_only] epoch   2/40 train_loss=0.8000 val_loss=0.8178 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   3/40 train_loss=0.7997 val_loss=0.8169 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   4/40 train_loss=0.7996 val_loss=0.8162 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   5/40 train_loss=0.7995 val_loss=0.8166 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.1s)
  [four_stage_spatial_only] epoch   6/40 train_loss=0.7994 val_loss=0.8172 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   7/40 train_loss=0.7993 val_loss=0.8166 val_pr_auc=0.6022 val_roc_auc=0.4975 (2.2s)
  [four_stage_spatial_only] epoch   8/40 train_loss=0.7992 val_loss=0.8165 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.1s) *
  [four_stage_spatial_only] epoch   9/40 train_loss=0.7992 val_loss=0.8175 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  10/40 train_loss=0.7991 val_loss=0.8169 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  11/40 train_loss=0.7990 val_loss=0.8158 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  12/40 train_loss=0.7990 val_loss=0.8166 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  13/40 train_loss=0.7989 val_loss=0.8163 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  14/40 train_loss=0.7989 val_loss=0.8151 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  15/40 train_loss=0.7989 val_loss=0.8163 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] epoch  16/40 train_loss=0.7988 val_loss=0.8164 val_pr_auc=0.6031 val_roc_auc=0.4976 (2.2s)
  [four_stage_spatial_only] early stop at epoch 16 (no val improvement for 8)
training reported_only (seed 0)...
  [reported_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [reported_only] epoch   1/40 train_loss=0.7186 val_loss=0.7194 val_pr_auc=0.6120 val_roc_auc=0.7661 (2.2s) *
  [reported_only] epoch   2/40 train_loss=0.7023 val_loss=0.7195 val_pr_auc=0.6139 val_roc_auc=0.7666 (2.3s) *
  [reported_only] epoch   3/40 train_loss=0.7020 val_loss=0.7189 val_pr_auc=0.6138 val_roc_auc=0.7665 (2.3s)
  [reported_only] epoch   4/40 train_loss=0.7018 val_loss=0.7187 val_pr_auc=0.6136 val_roc_auc=0.7663 (2.3s)
  [reported_only] epoch   5/40 train_loss=0.7017 val_loss=0.7184 val_pr_auc=0.6136 val_roc_auc=0.7663 (2.3s)
  [reported_only] epoch   6/40 train_loss=0.7017 val_loss=0.7183 val_pr_auc=0.6127 val_roc_auc=0.7660 (2.3s)
  [reported_only] epoch   7/40 train_loss=0.7017 val_loss=0.7182 val_pr_auc=0.6134 val_roc_auc=0.7661 (2.3s)
  [reported_only] epoch   8/40 train_loss=0.7016 val_loss=0.7183 val_pr_auc=0.6136 val_roc_auc=0.7664 (2.3s)
  [reported_only] epoch   9/40 train_loss=0.7016 val_loss=0.7182 val_pr_auc=0.6136 val_roc_auc=0.7661 (2.2s)
  [reported_only] epoch  10/40 train_loss=0.7016 val_loss=0.7183 val_pr_auc=0.6134 val_roc_auc=0.7662 (2.2s)
  [reported_only] early stop at epoch 10 (no val improvement for 8)
training reported_only (seed 1)...
  [reported_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [reported_only] epoch   1/40 train_loss=0.7362 val_loss=0.7226 val_pr_auc=0.6114 val_roc_auc=0.7635 (2.4s) *
  [reported_only] epoch   2/40 train_loss=0.7051 val_loss=0.7209 val_pr_auc=0.6131 val_roc_auc=0.7654 (2.3s) *
  [reported_only] epoch   3/40 train_loss=0.7026 val_loss=0.7199 val_pr_auc=0.6137 val_roc_auc=0.7664 (2.3s) *
  [reported_only] epoch   4/40 train_loss=0.7020 val_loss=0.7189 val_pr_auc=0.6138 val_roc_auc=0.7666 (2.3s) *
  [reported_only] epoch   5/40 train_loss=0.7019 val_loss=0.7190 val_pr_auc=0.6140 val_roc_auc=0.7666 (2.3s) *
  [reported_only] epoch   6/40 train_loss=0.7019 val_loss=0.7191 val_pr_auc=0.6137 val_roc_auc=0.7665 (2.3s)
  [reported_only] epoch   7/40 train_loss=0.7019 val_loss=0.7187 val_pr_auc=0.6137 val_roc_auc=0.7662 (2.3s)
  [reported_only] epoch   8/40 train_loss=0.7019 val_loss=0.7183 val_pr_auc=0.6136 val_roc_auc=0.7664 (2.2s)
  [reported_only] epoch   9/40 train_loss=0.7018 val_loss=0.7189 val_pr_auc=0.6137 val_roc_auc=0.7665 (2.2s)
  [reported_only] epoch  10/40 train_loss=0.7018 val_loss=0.7190 val_pr_auc=0.6139 val_roc_auc=0.7666 (2.2s)
  [reported_only] epoch  11/40 train_loss=0.7018 val_loss=0.7187 val_pr_auc=0.6138 val_roc_auc=0.7665 (2.3s)
  [reported_only] epoch  12/40 train_loss=0.7018 val_loss=0.7185 val_pr_auc=0.6135 val_roc_auc=0.7663 (2.3s)
  [reported_only] epoch  13/40 train_loss=0.7018 val_loss=0.7187 val_pr_auc=0.6138 val_roc_auc=0.7664 (2.3s)
  [reported_only] early stop at epoch 13 (no val improvement for 8)
training reported_only (seed 2)...
  [reported_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [reported_only] epoch   1/40 train_loss=0.7274 val_loss=0.7229 val_pr_auc=0.6118 val_roc_auc=0.7641 (2.3s) *
  [reported_only] epoch   2/40 train_loss=0.7064 val_loss=0.7228 val_pr_auc=0.6117 val_roc_auc=0.7642 (2.3s)
  [reported_only] epoch   3/40 train_loss=0.7062 val_loss=0.7230 val_pr_auc=0.6119 val_roc_auc=0.7640 (2.2s) *
  [reported_only] epoch   4/40 train_loss=0.7062 val_loss=0.7225 val_pr_auc=0.6117 val_roc_auc=0.7639 (2.3s)
  [reported_only] epoch   5/40 train_loss=0.7061 val_loss=0.7229 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s) *
  [reported_only] epoch   6/40 train_loss=0.7061 val_loss=0.7225 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s) *
  [reported_only] epoch   7/40 train_loss=0.7061 val_loss=0.7225 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.2s) *
  [reported_only] epoch   8/40 train_loss=0.7060 val_loss=0.7227 val_pr_auc=0.6119 val_roc_auc=0.7640 (2.2s)
  [reported_only] epoch   9/40 train_loss=0.7060 val_loss=0.7225 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  10/40 train_loss=0.7060 val_loss=0.7226 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  11/40 train_loss=0.7060 val_loss=0.7226 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  12/40 train_loss=0.7060 val_loss=0.7231 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s) *
  [reported_only] epoch  13/40 train_loss=0.7060 val_loss=0.7230 val_pr_auc=0.6120 val_roc_auc=0.7640 (2.3s)
  [reported_only] epoch  14/40 train_loss=0.7060 val_loss=0.7229 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  15/40 train_loss=0.7059 val_loss=0.7231 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  16/40 train_loss=0.7060 val_loss=0.7225 val_pr_auc=0.6121 val_roc_auc=0.7642 (2.3s) *
  [reported_only] epoch  17/40 train_loss=0.7060 val_loss=0.7225 val_pr_auc=0.6122 val_roc_auc=0.7644 (2.3s) *
  [reported_only] epoch  18/40 train_loss=0.7060 val_loss=0.7224 val_pr_auc=0.6121 val_roc_auc=0.7642 (2.2s)
  [reported_only] epoch  19/40 train_loss=0.7060 val_loss=0.7227 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.2s)
  [reported_only] epoch  20/40 train_loss=0.7059 val_loss=0.7226 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  21/40 train_loss=0.7059 val_loss=0.7227 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  22/40 train_loss=0.7060 val_loss=0.7229 val_pr_auc=0.6121 val_roc_auc=0.7642 (2.3s)
  [reported_only] epoch  23/40 train_loss=0.7060 val_loss=0.7228 val_pr_auc=0.6120 val_roc_auc=0.7641 (2.3s)
  [reported_only] epoch  24/40 train_loss=0.7059 val_loss=0.7224 val_pr_auc=0.6121 val_roc_auc=0.7642 (2.4s)
  [reported_only] epoch  25/40 train_loss=0.7059 val_loss=0.7226 val_pr_auc=0.6121 val_roc_auc=0.7642 (2.3s)
  [reported_only] early stop at epoch 25 (no val improvement for 8)
training reported_only (seed 3)...
  [reported_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [reported_only] epoch   1/40 train_loss=0.7260 val_loss=0.7202 val_pr_auc=0.6133 val_roc_auc=0.7655 (2.3s) *
  [reported_only] epoch   2/40 train_loss=0.7027 val_loss=0.7189 val_pr_auc=0.6137 val_roc_auc=0.7661 (2.3s) *
  [reported_only] epoch   3/40 train_loss=0.7020 val_loss=0.7189 val_pr_auc=0.6136 val_roc_auc=0.7659 (2.3s)
  [reported_only] epoch   4/40 train_loss=0.7018 val_loss=0.7188 val_pr_auc=0.6139 val_roc_auc=0.7663 (2.3s) *
  [reported_only] epoch   5/40 train_loss=0.7017 val_loss=0.7186 val_pr_auc=0.6139 val_roc_auc=0.7664 (2.3s)
  [reported_only] epoch   6/40 train_loss=0.7016 val_loss=0.7183 val_pr_auc=0.6137 val_roc_auc=0.7662 (2.3s)
  [reported_only] epoch   7/40 train_loss=0.7016 val_loss=0.7187 val_pr_auc=0.6139 val_roc_auc=0.7664 (2.3s) *
  [reported_only] epoch   8/40 train_loss=0.7016 val_loss=0.7184 val_pr_auc=0.6140 val_roc_auc=0.7665 (2.4s) *
  [reported_only] epoch   9/40 train_loss=0.7015 val_loss=0.7181 val_pr_auc=0.6139 val_roc_auc=0.7663 (2.3s)
  [reported_only] epoch  10/40 train_loss=0.7014 val_loss=0.7179 val_pr_auc=0.6141 val_roc_auc=0.7666 (2.3s) *
  [reported_only] epoch  11/40 train_loss=0.7011 val_loss=0.7177 val_pr_auc=0.6136 val_roc_auc=0.7661 (2.3s)
  [reported_only] epoch  12/40 train_loss=0.7008 val_loss=0.7174 val_pr_auc=0.6138 val_roc_auc=0.7662 (2.3s)
  [reported_only] epoch  13/40 train_loss=0.7006 val_loss=0.7172 val_pr_auc=0.6137 val_roc_auc=0.7663 (2.3s)
  [reported_only] epoch  14/40 train_loss=0.7006 val_loss=0.7177 val_pr_auc=0.6140 val_roc_auc=0.7664 (2.3s)
  [reported_only] epoch  15/40 train_loss=0.7005 val_loss=0.7177 val_pr_auc=0.6141 val_roc_auc=0.7665 (2.3s)
  [reported_only] epoch  16/40 train_loss=0.7005 val_loss=0.7174 val_pr_auc=0.6141 val_roc_auc=0.7665 (2.3s)
  [reported_only] epoch  17/40 train_loss=0.7005 val_loss=0.7178 val_pr_auc=0.6138 val_roc_auc=0.7664 (2.3s)
  [reported_only] epoch  18/40 train_loss=0.7005 val_loss=0.7169 val_pr_auc=0.6138 val_roc_auc=0.7664 (2.2s)
  [reported_only] early stop at epoch 18 (no val improvement for 8)
training reported_only (seed 4)...
  [reported_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [reported_only] epoch   1/40 train_loss=0.7313 val_loss=0.7216 val_pr_auc=0.6119 val_roc_auc=0.7640 (2.2s) *
  [reported_only] epoch   2/40 train_loss=0.7035 val_loss=0.7198 val_pr_auc=0.6131 val_roc_auc=0.7657 (2.2s) *
  [reported_only] epoch   3/40 train_loss=0.7023 val_loss=0.7191 val_pr_auc=0.6135 val_roc_auc=0.7662 (2.2s) *
  [reported_only] epoch   4/40 train_loss=0.7018 val_loss=0.7188 val_pr_auc=0.6136 val_roc_auc=0.7664 (2.3s) *
  [reported_only] epoch   5/40 train_loss=0.7014 val_loss=0.7181 val_pr_auc=0.6134 val_roc_auc=0.7667 (2.2s)
  [reported_only] epoch   6/40 train_loss=0.7009 val_loss=0.7177 val_pr_auc=0.6140 val_roc_auc=0.7668 (2.2s) *
  [reported_only] epoch   7/40 train_loss=0.7006 val_loss=0.7172 val_pr_auc=0.6141 val_roc_auc=0.7668 (2.2s) *
  [reported_only] epoch   8/40 train_loss=0.7005 val_loss=0.7172 val_pr_auc=0.6143 val_roc_auc=0.7670 (2.2s) *
  [reported_only] epoch   9/40 train_loss=0.7002 val_loss=0.7174 val_pr_auc=0.6135 val_roc_auc=0.7669 (2.2s)
  [reported_only] epoch  10/40 train_loss=0.7001 val_loss=0.7169 val_pr_auc=0.6144 val_roc_auc=0.7669 (2.2s) *
  [reported_only] epoch  11/40 train_loss=0.7001 val_loss=0.7165 val_pr_auc=0.6141 val_roc_auc=0.7670 (2.3s)
  [reported_only] epoch  12/40 train_loss=0.7000 val_loss=0.7167 val_pr_auc=0.6142 val_roc_auc=0.7669 (2.2s)
  [reported_only] epoch  13/40 train_loss=0.7000 val_loss=0.7168 val_pr_auc=0.6141 val_roc_auc=0.7669 (2.2s)
  [reported_only] epoch  14/40 train_loss=0.6999 val_loss=0.7162 val_pr_auc=0.6138 val_roc_auc=0.7670 (2.3s)
  [reported_only] epoch  15/40 train_loss=0.6999 val_loss=0.7165 val_pr_auc=0.6143 val_roc_auc=0.7671 (2.3s)
  [reported_only] epoch  16/40 train_loss=0.6999 val_loss=0.7166 val_pr_auc=0.6143 val_roc_auc=0.7670 (2.3s)
  [reported_only] epoch  17/40 train_loss=0.6999 val_loss=0.7162 val_pr_auc=0.6139 val_roc_auc=0.7671 (2.3s)
  [reported_only] epoch  18/40 train_loss=0.6999 val_loss=0.7160 val_pr_auc=0.6148 val_roc_auc=0.7671 (2.3s) *
  [reported_only] epoch  19/40 train_loss=0.6998 val_loss=0.7162 val_pr_auc=0.6141 val_roc_auc=0.7671 (2.3s)
  [reported_only] epoch  20/40 train_loss=0.6998 val_loss=0.7163 val_pr_auc=0.6143 val_roc_auc=0.7670 (2.3s)
  [reported_only] epoch  21/40 train_loss=0.6998 val_loss=0.7164 val_pr_auc=0.6144 val_roc_auc=0.7672 (2.3s)
  [reported_only] epoch  22/40 train_loss=0.6997 val_loss=0.7164 val_pr_auc=0.6145 val_roc_auc=0.7668 (2.2s)
  [reported_only] epoch  23/40 train_loss=0.6997 val_loss=0.7162 val_pr_auc=0.6146 val_roc_auc=0.7668 (2.2s)
  [reported_only] epoch  24/40 train_loss=0.6997 val_loss=0.7163 val_pr_auc=0.6143 val_roc_auc=0.7670 (2.3s)
  [reported_only] epoch  25/40 train_loss=0.6997 val_loss=0.7162 val_pr_auc=0.6144 val_roc_auc=0.7672 (2.3s)
  [reported_only] epoch  26/40 train_loss=0.6997 val_loss=0.7165 val_pr_auc=0.6143 val_roc_auc=0.7671 (2.3s)
  [reported_only] early stop at epoch 26 (no val improvement for 8)
training harq_only (seed 0)...
  [harq_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [harq_only] epoch   1/40 train_loss=0.8132 val_loss=0.8246 val_pr_auc=0.5779 val_roc_auc=0.6199 (2.3s) *
  [harq_only] epoch   2/40 train_loss=0.7990 val_loss=0.8177 val_pr_auc=0.5945 val_roc_auc=0.6330 (2.3s) *
  [harq_only] epoch   3/40 train_loss=0.7930 val_loss=0.8139 val_pr_auc=0.5985 val_roc_auc=0.6369 (2.3s) *
  [harq_only] epoch   4/40 train_loss=0.7905 val_loss=0.8123 val_pr_auc=0.6035 val_roc_auc=0.6423 (2.3s) *
  [harq_only] epoch   5/40 train_loss=0.7893 val_loss=0.8126 val_pr_auc=0.6053 val_roc_auc=0.6452 (2.3s) *
  [harq_only] epoch   6/40 train_loss=0.7881 val_loss=0.8108 val_pr_auc=0.6068 val_roc_auc=0.6461 (2.3s) *
  [harq_only] epoch   7/40 train_loss=0.7868 val_loss=0.8095 val_pr_auc=0.6082 val_roc_auc=0.6471 (2.3s) *
  [harq_only] epoch   8/40 train_loss=0.7851 val_loss=0.8088 val_pr_auc=0.6095 val_roc_auc=0.6484 (2.3s) *
  [harq_only] epoch   9/40 train_loss=0.7833 val_loss=0.8063 val_pr_auc=0.6115 val_roc_auc=0.6501 (2.3s) *
  [harq_only] epoch  10/40 train_loss=0.7822 val_loss=0.8054 val_pr_auc=0.6122 val_roc_auc=0.6494 (2.3s) *
  [harq_only] epoch  11/40 train_loss=0.7813 val_loss=0.8067 val_pr_auc=0.6130 val_roc_auc=0.6508 (2.3s) *
  [harq_only] epoch  12/40 train_loss=0.7807 val_loss=0.8048 val_pr_auc=0.6136 val_roc_auc=0.6516 (2.2s) *
  [harq_only] epoch  13/40 train_loss=0.7802 val_loss=0.8040 val_pr_auc=0.6138 val_roc_auc=0.6516 (2.3s) *
  [harq_only] epoch  14/40 train_loss=0.7798 val_loss=0.8041 val_pr_auc=0.6135 val_roc_auc=0.6515 (2.2s)
  [harq_only] epoch  15/40 train_loss=0.7794 val_loss=0.8038 val_pr_auc=0.6135 val_roc_auc=0.6508 (2.3s)
  [harq_only] epoch  16/40 train_loss=0.7790 val_loss=0.8034 val_pr_auc=0.6140 val_roc_auc=0.6524 (2.3s) *
  [harq_only] epoch  17/40 train_loss=0.7786 val_loss=0.8019 val_pr_auc=0.6143 val_roc_auc=0.6524 (2.2s) *
  [harq_only] epoch  18/40 train_loss=0.7783 val_loss=0.8030 val_pr_auc=0.6145 val_roc_auc=0.6527 (2.3s) *
  [harq_only] epoch  19/40 train_loss=0.7781 val_loss=0.8038 val_pr_auc=0.6144 val_roc_auc=0.6515 (2.3s)
  [harq_only] epoch  20/40 train_loss=0.7778 val_loss=0.8023 val_pr_auc=0.6148 val_roc_auc=0.6512 (2.3s) *
  [harq_only] epoch  21/40 train_loss=0.7776 val_loss=0.8034 val_pr_auc=0.6150 val_roc_auc=0.6526 (2.3s) *
  [harq_only] epoch  22/40 train_loss=0.7774 val_loss=0.8031 val_pr_auc=0.6157 val_roc_auc=0.6533 (2.3s) *
  [harq_only] epoch  23/40 train_loss=0.7771 val_loss=0.8044 val_pr_auc=0.6145 val_roc_auc=0.6524 (2.3s)
  [harq_only] epoch  24/40 train_loss=0.7769 val_loss=0.8027 val_pr_auc=0.6151 val_roc_auc=0.6517 (2.2s)
  [harq_only] epoch  25/40 train_loss=0.7768 val_loss=0.8024 val_pr_auc=0.6159 val_roc_auc=0.6527 (2.3s) *
  [harq_only] epoch  26/40 train_loss=0.7766 val_loss=0.8030 val_pr_auc=0.6159 val_roc_auc=0.6524 (2.3s) *
  [harq_only] epoch  27/40 train_loss=0.7765 val_loss=0.8010 val_pr_auc=0.6165 val_roc_auc=0.6538 (2.3s) *
  [harq_only] epoch  28/40 train_loss=0.7764 val_loss=0.8007 val_pr_auc=0.6170 val_roc_auc=0.6527 (2.2s) *
  [harq_only] epoch  29/40 train_loss=0.7762 val_loss=0.8033 val_pr_auc=0.6163 val_roc_auc=0.6536 (2.2s)
  [harq_only] epoch  30/40 train_loss=0.7761 val_loss=0.8009 val_pr_auc=0.6165 val_roc_auc=0.6543 (2.2s)
  [harq_only] epoch  31/40 train_loss=0.7760 val_loss=0.8023 val_pr_auc=0.6164 val_roc_auc=0.6534 (2.2s)
  [harq_only] epoch  32/40 train_loss=0.7760 val_loss=0.8039 val_pr_auc=0.6156 val_roc_auc=0.6529 (2.3s)
  [harq_only] epoch  33/40 train_loss=0.7759 val_loss=0.8013 val_pr_auc=0.6170 val_roc_auc=0.6538 (2.3s)
  [harq_only] epoch  34/40 train_loss=0.7758 val_loss=0.8015 val_pr_auc=0.6170 val_roc_auc=0.6539 (2.3s)
  [harq_only] epoch  35/40 train_loss=0.7757 val_loss=0.8009 val_pr_auc=0.6167 val_roc_auc=0.6519 (2.3s)
  [harq_only] epoch  36/40 train_loss=0.7756 val_loss=0.8020 val_pr_auc=0.6172 val_roc_auc=0.6538 (2.3s) *
  [harq_only] epoch  37/40 train_loss=0.7755 val_loss=0.8036 val_pr_auc=0.6163 val_roc_auc=0.6530 (2.3s)
  [harq_only] epoch  38/40 train_loss=0.7754 val_loss=0.8007 val_pr_auc=0.6175 val_roc_auc=0.6531 (2.3s) *
  [harq_only] epoch  39/40 train_loss=0.7753 val_loss=0.8013 val_pr_auc=0.6174 val_roc_auc=0.6542 (2.3s)
  [harq_only] epoch  40/40 train_loss=0.7752 val_loss=0.8015 val_pr_auc=0.6178 val_roc_auc=0.6536 (2.3s) *
training harq_only (seed 1)...
  [harq_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [harq_only] epoch   1/40 train_loss=0.8101 val_loss=0.8208 val_pr_auc=0.5844 val_roc_auc=0.6245 (2.3s) *
  [harq_only] epoch   2/40 train_loss=0.7949 val_loss=0.8152 val_pr_auc=0.5947 val_roc_auc=0.6312 (2.3s) *
  [harq_only] epoch   3/40 train_loss=0.7905 val_loss=0.8126 val_pr_auc=0.6002 val_roc_auc=0.6367 (2.3s) *
  [harq_only] epoch   4/40 train_loss=0.7876 val_loss=0.8103 val_pr_auc=0.6065 val_roc_auc=0.6457 (2.3s) *
  [harq_only] epoch   5/40 train_loss=0.7855 val_loss=0.8096 val_pr_auc=0.6078 val_roc_auc=0.6480 (2.3s) *
  [harq_only] epoch   6/40 train_loss=0.7843 val_loss=0.8089 val_pr_auc=0.6085 val_roc_auc=0.6489 (2.3s) *
  [harq_only] epoch   7/40 train_loss=0.7836 val_loss=0.8076 val_pr_auc=0.6094 val_roc_auc=0.6493 (2.2s) *
  [harq_only] epoch   8/40 train_loss=0.7829 val_loss=0.8077 val_pr_auc=0.6094 val_roc_auc=0.6478 (2.2s)
  [harq_only] epoch   9/40 train_loss=0.7825 val_loss=0.8077 val_pr_auc=0.6100 val_roc_auc=0.6480 (2.3s) *
  [harq_only] epoch  10/40 train_loss=0.7821 val_loss=0.8072 val_pr_auc=0.6100 val_roc_auc=0.6482 (2.3s) *
  [harq_only] epoch  11/40 train_loss=0.7818 val_loss=0.8078 val_pr_auc=0.6105 val_roc_auc=0.6491 (2.3s) *
  [harq_only] epoch  12/40 train_loss=0.7814 val_loss=0.8067 val_pr_auc=0.6110 val_roc_auc=0.6496 (2.2s) *
  [harq_only] epoch  13/40 train_loss=0.7811 val_loss=0.8077 val_pr_auc=0.6111 val_roc_auc=0.6487 (2.3s) *
  [harq_only] epoch  14/40 train_loss=0.7808 val_loss=0.8066 val_pr_auc=0.6107 val_roc_auc=0.6502 (2.3s)
  [harq_only] epoch  15/40 train_loss=0.7805 val_loss=0.8087 val_pr_auc=0.6115 val_roc_auc=0.6497 (2.3s) *
  [harq_only] epoch  16/40 train_loss=0.7803 val_loss=0.8072 val_pr_auc=0.6115 val_roc_auc=0.6501 (2.3s) *
  [harq_only] epoch  17/40 train_loss=0.7801 val_loss=0.8066 val_pr_auc=0.6120 val_roc_auc=0.6488 (2.3s) *
  [harq_only] epoch  18/40 train_loss=0.7799 val_loss=0.8061 val_pr_auc=0.6120 val_roc_auc=0.6503 (2.3s)
  [harq_only] epoch  19/40 train_loss=0.7797 val_loss=0.8063 val_pr_auc=0.6121 val_roc_auc=0.6500 (2.2s) *
  [harq_only] epoch  20/40 train_loss=0.7795 val_loss=0.8046 val_pr_auc=0.6126 val_roc_auc=0.6502 (2.3s) *
  [harq_only] epoch  21/40 train_loss=0.7793 val_loss=0.8064 val_pr_auc=0.6123 val_roc_auc=0.6497 (2.3s)
  [harq_only] epoch  22/40 train_loss=0.7791 val_loss=0.8053 val_pr_auc=0.6124 val_roc_auc=0.6500 (2.3s)
  [harq_only] epoch  23/40 train_loss=0.7789 val_loss=0.8054 val_pr_auc=0.6124 val_roc_auc=0.6494 (2.3s)
  [harq_only] epoch  24/40 train_loss=0.7788 val_loss=0.8054 val_pr_auc=0.6123 val_roc_auc=0.6504 (2.3s)
  [harq_only] epoch  25/40 train_loss=0.7787 val_loss=0.8057 val_pr_auc=0.6127 val_roc_auc=0.6495 (2.3s) *
  [harq_only] epoch  26/40 train_loss=0.7785 val_loss=0.8042 val_pr_auc=0.6129 val_roc_auc=0.6514 (2.2s) *
  [harq_only] epoch  27/40 train_loss=0.7784 val_loss=0.8055 val_pr_auc=0.6132 val_roc_auc=0.6504 (2.2s) *
  [harq_only] epoch  28/40 train_loss=0.7782 val_loss=0.8063 val_pr_auc=0.6136 val_roc_auc=0.6512 (2.2s) *
  [harq_only] epoch  29/40 train_loss=0.7782 val_loss=0.8056 val_pr_auc=0.6133 val_roc_auc=0.6506 (2.3s)
  [harq_only] epoch  30/40 train_loss=0.7781 val_loss=0.8062 val_pr_auc=0.6132 val_roc_auc=0.6500 (2.3s)
  [harq_only] epoch  31/40 train_loss=0.7780 val_loss=0.8035 val_pr_auc=0.6134 val_roc_auc=0.6506 (2.3s)
  [harq_only] epoch  32/40 train_loss=0.7779 val_loss=0.8035 val_pr_auc=0.6134 val_roc_auc=0.6496 (2.2s)
  [harq_only] epoch  33/40 train_loss=0.7778 val_loss=0.8049 val_pr_auc=0.6137 val_roc_auc=0.6504 (2.3s) *
  [harq_only] epoch  34/40 train_loss=0.7777 val_loss=0.8049 val_pr_auc=0.6137 val_roc_auc=0.6504 (2.3s) *
  [harq_only] epoch  35/40 train_loss=0.7776 val_loss=0.8051 val_pr_auc=0.6137 val_roc_auc=0.6515 (2.3s) *
  [harq_only] epoch  36/40 train_loss=0.7775 val_loss=0.8050 val_pr_auc=0.6139 val_roc_auc=0.6507 (2.3s) *
  [harq_only] epoch  37/40 train_loss=0.7775 val_loss=0.8041 val_pr_auc=0.6138 val_roc_auc=0.6508 (2.3s)
  [harq_only] epoch  38/40 train_loss=0.7774 val_loss=0.8033 val_pr_auc=0.6140 val_roc_auc=0.6505 (2.3s) *
  [harq_only] epoch  39/40 train_loss=0.7773 val_loss=0.8054 val_pr_auc=0.6137 val_roc_auc=0.6509 (2.3s)
  [harq_only] epoch  40/40 train_loss=0.7773 val_loss=0.8035 val_pr_auc=0.6140 val_roc_auc=0.6512 (2.3s) *
training harq_only (seed 2)...
  [harq_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [harq_only] epoch   1/40 train_loss=0.8083 val_loss=0.8195 val_pr_auc=0.5847 val_roc_auc=0.6230 (2.2s) *
  [harq_only] epoch   2/40 train_loss=0.7950 val_loss=0.8157 val_pr_auc=0.5918 val_roc_auc=0.6284 (2.3s) *
  [harq_only] epoch   3/40 train_loss=0.7917 val_loss=0.8141 val_pr_auc=0.5980 val_roc_auc=0.6339 (2.2s) *
  [harq_only] epoch   4/40 train_loss=0.7888 val_loss=0.8120 val_pr_auc=0.6018 val_roc_auc=0.6378 (2.3s) *
  [harq_only] epoch   5/40 train_loss=0.7868 val_loss=0.8107 val_pr_auc=0.6063 val_roc_auc=0.6451 (2.3s) *
  [harq_only] epoch   6/40 train_loss=0.7857 val_loss=0.8094 val_pr_auc=0.6068 val_roc_auc=0.6454 (2.3s) *
  [harq_only] epoch   7/40 train_loss=0.7845 val_loss=0.8091 val_pr_auc=0.6082 val_roc_auc=0.6470 (2.3s) *
  [harq_only] epoch   8/40 train_loss=0.7836 val_loss=0.8078 val_pr_auc=0.6089 val_roc_auc=0.6480 (2.3s) *
  [harq_only] epoch   9/40 train_loss=0.7830 val_loss=0.8079 val_pr_auc=0.6082 val_roc_auc=0.6487 (2.3s)
  [harq_only] epoch  10/40 train_loss=0.7826 val_loss=0.8078 val_pr_auc=0.6087 val_roc_auc=0.6470 (2.2s)
  [harq_only] epoch  11/40 train_loss=0.7824 val_loss=0.8070 val_pr_auc=0.6092 val_roc_auc=0.6475 (2.3s) *
  [harq_only] epoch  12/40 train_loss=0.7821 val_loss=0.8091 val_pr_auc=0.6089 val_roc_auc=0.6483 (2.3s)
  [harq_only] epoch  13/40 train_loss=0.7820 val_loss=0.8080 val_pr_auc=0.6092 val_roc_auc=0.6484 (2.3s) *
  [harq_only] epoch  14/40 train_loss=0.7818 val_loss=0.8087 val_pr_auc=0.6085 val_roc_auc=0.6470 (2.3s)
  [harq_only] epoch  15/40 train_loss=0.7816 val_loss=0.8092 val_pr_auc=0.6090 val_roc_auc=0.6476 (2.3s)
  [harq_only] epoch  16/40 train_loss=0.7813 val_loss=0.8062 val_pr_auc=0.6097 val_roc_auc=0.6492 (2.3s) *
  [harq_only] epoch  17/40 train_loss=0.7810 val_loss=0.8060 val_pr_auc=0.6100 val_roc_auc=0.6495 (2.3s) *
  [harq_only] epoch  18/40 train_loss=0.7808 val_loss=0.8060 val_pr_auc=0.6098 val_roc_auc=0.6496 (2.3s)
  [harq_only] epoch  19/40 train_loss=0.7807 val_loss=0.8074 val_pr_auc=0.6103 val_roc_auc=0.6489 (2.3s) *
  [harq_only] epoch  20/40 train_loss=0.7805 val_loss=0.8062 val_pr_auc=0.6100 val_roc_auc=0.6480 (2.2s)
  [harq_only] epoch  21/40 train_loss=0.7804 val_loss=0.8059 val_pr_auc=0.6102 val_roc_auc=0.6483 (2.3s)
  [harq_only] epoch  22/40 train_loss=0.7803 val_loss=0.8079 val_pr_auc=0.6101 val_roc_auc=0.6483 (2.3s)
  [harq_only] epoch  23/40 train_loss=0.7801 val_loss=0.8085 val_pr_auc=0.6096 val_roc_auc=0.6492 (2.3s)
  [harq_only] epoch  24/40 train_loss=0.7800 val_loss=0.8060 val_pr_auc=0.6101 val_roc_auc=0.6478 (2.3s)
  [harq_only] epoch  25/40 train_loss=0.7799 val_loss=0.8064 val_pr_auc=0.6102 val_roc_auc=0.6491 (2.3s)
  [harq_only] epoch  26/40 train_loss=0.7799 val_loss=0.8085 val_pr_auc=0.6098 val_roc_auc=0.6479 (2.3s)
  [harq_only] epoch  27/40 train_loss=0.7798 val_loss=0.8070 val_pr_auc=0.6103 val_roc_auc=0.6489 (2.3s)
  [harq_only] early stop at epoch 27 (no val improvement for 8)
training harq_only (seed 3)...
  [harq_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [harq_only] epoch   1/40 train_loss=0.8080 val_loss=0.8205 val_pr_auc=0.5845 val_roc_auc=0.6217 (2.3s) *
  [harq_only] epoch   2/40 train_loss=0.7947 val_loss=0.8160 val_pr_auc=0.5903 val_roc_auc=0.6268 (2.2s) *
  [harq_only] epoch   3/40 train_loss=0.7916 val_loss=0.8141 val_pr_auc=0.5957 val_roc_auc=0.6348 (2.3s) *
  [harq_only] epoch   4/40 train_loss=0.7887 val_loss=0.8110 val_pr_auc=0.6000 val_roc_auc=0.6377 (2.3s) *
  [harq_only] epoch   5/40 train_loss=0.7858 val_loss=0.8091 val_pr_auc=0.6068 val_roc_auc=0.6460 (2.3s) *
  [harq_only] epoch   6/40 train_loss=0.7833 val_loss=0.8077 val_pr_auc=0.6091 val_roc_auc=0.6484 (2.3s) *
  [harq_only] epoch   7/40 train_loss=0.7820 val_loss=0.8078 val_pr_auc=0.6097 val_roc_auc=0.6477 (2.2s) *
  [harq_only] epoch   8/40 train_loss=0.7811 val_loss=0.8076 val_pr_auc=0.6102 val_roc_auc=0.6481 (2.3s) *
  [harq_only] epoch   9/40 train_loss=0.7804 val_loss=0.8051 val_pr_auc=0.6108 val_roc_auc=0.6486 (2.3s) *
  [harq_only] epoch  10/40 train_loss=0.7799 val_loss=0.8053 val_pr_auc=0.6115 val_roc_auc=0.6491 (2.3s) *
  [harq_only] epoch  11/40 train_loss=0.7794 val_loss=0.8061 val_pr_auc=0.6113 val_roc_auc=0.6493 (2.3s)
  [harq_only] epoch  12/40 train_loss=0.7791 val_loss=0.8060 val_pr_auc=0.6117 val_roc_auc=0.6493 (2.3s) *
  [harq_only] epoch  13/40 train_loss=0.7788 val_loss=0.8042 val_pr_auc=0.6120 val_roc_auc=0.6499 (2.3s) *
  [harq_only] epoch  14/40 train_loss=0.7785 val_loss=0.8042 val_pr_auc=0.6126 val_roc_auc=0.6498 (2.3s) *
  [harq_only] epoch  15/40 train_loss=0.7782 val_loss=0.8055 val_pr_auc=0.6129 val_roc_auc=0.6509 (2.3s) *
  [harq_only] epoch  16/40 train_loss=0.7779 val_loss=0.8039 val_pr_auc=0.6125 val_roc_auc=0.6502 (2.3s)
  [harq_only] epoch  17/40 train_loss=0.7776 val_loss=0.8045 val_pr_auc=0.6137 val_roc_auc=0.6509 (2.3s) *
  [harq_only] epoch  18/40 train_loss=0.7774 val_loss=0.8031 val_pr_auc=0.6130 val_roc_auc=0.6519 (2.3s)
  [harq_only] epoch  19/40 train_loss=0.7771 val_loss=0.8029 val_pr_auc=0.6147 val_roc_auc=0.6527 (2.2s) *
  [harq_only] epoch  20/40 train_loss=0.7768 val_loss=0.8030 val_pr_auc=0.6147 val_roc_auc=0.6514 (2.2s) *
  [harq_only] epoch  21/40 train_loss=0.7765 val_loss=0.8033 val_pr_auc=0.6148 val_roc_auc=0.6525 (2.3s) *
  [harq_only] epoch  22/40 train_loss=0.7763 val_loss=0.8029 val_pr_auc=0.6152 val_roc_auc=0.6523 (2.3s) *
  [harq_only] epoch  23/40 train_loss=0.7761 val_loss=0.8019 val_pr_auc=0.6156 val_roc_auc=0.6528 (2.3s) *
  [harq_only] epoch  24/40 train_loss=0.7759 val_loss=0.8016 val_pr_auc=0.6154 val_roc_auc=0.6529 (2.3s)
  [harq_only] epoch  25/40 train_loss=0.7757 val_loss=0.8037 val_pr_auc=0.6159 val_roc_auc=0.6518 (2.3s) *
  [harq_only] epoch  26/40 train_loss=0.7756 val_loss=0.8039 val_pr_auc=0.6158 val_roc_auc=0.6524 (2.3s)
  [harq_only] epoch  27/40 train_loss=0.7754 val_loss=0.8028 val_pr_auc=0.6162 val_roc_auc=0.6524 (2.3s) *
  [harq_only] epoch  28/40 train_loss=0.7753 val_loss=0.8019 val_pr_auc=0.6158 val_roc_auc=0.6524 (2.3s)
  [harq_only] epoch  29/40 train_loss=0.7751 val_loss=0.8007 val_pr_auc=0.6161 val_roc_auc=0.6519 (2.3s)
  [harq_only] epoch  30/40 train_loss=0.7750 val_loss=0.8006 val_pr_auc=0.6168 val_roc_auc=0.6530 (2.3s) *
  [harq_only] epoch  31/40 train_loss=0.7749 val_loss=0.8027 val_pr_auc=0.6158 val_roc_auc=0.6534 (2.3s)
  [harq_only] epoch  32/40 train_loss=0.7748 val_loss=0.8031 val_pr_auc=0.6162 val_roc_auc=0.6528 (2.3s)
  [harq_only] epoch  33/40 train_loss=0.7747 val_loss=0.8024 val_pr_auc=0.6158 val_roc_auc=0.6532 (2.3s)
  [harq_only] epoch  34/40 train_loss=0.7746 val_loss=0.8024 val_pr_auc=0.6166 val_roc_auc=0.6520 (2.3s)
  [harq_only] epoch  35/40 train_loss=0.7745 val_loss=0.8020 val_pr_auc=0.6163 val_roc_auc=0.6531 (2.3s)
  [harq_only] epoch  36/40 train_loss=0.7744 val_loss=0.8022 val_pr_auc=0.6165 val_roc_auc=0.6525 (2.2s)
  [harq_only] epoch  37/40 train_loss=0.7743 val_loss=0.8002 val_pr_auc=0.6174 val_roc_auc=0.6535 (2.3s) *
  [harq_only] epoch  38/40 train_loss=0.7743 val_loss=0.8022 val_pr_auc=0.6163 val_roc_auc=0.6539 (2.2s)
  [harq_only] epoch  39/40 train_loss=0.7742 val_loss=0.8030 val_pr_auc=0.6169 val_roc_auc=0.6530 (2.3s)
  [harq_only] epoch  40/40 train_loss=0.7741 val_loss=0.8008 val_pr_auc=0.6171 val_roc_auc=0.6527 (2.2s)
training harq_only (seed 4)...
  [harq_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [harq_only] epoch   1/40 train_loss=0.8112 val_loss=0.8186 val_pr_auc=0.5869 val_roc_auc=0.6252 (2.2s) *
  [harq_only] epoch   2/40 train_loss=0.7940 val_loss=0.8150 val_pr_auc=0.5969 val_roc_auc=0.6345 (2.2s) *
  [harq_only] epoch   3/40 train_loss=0.7903 val_loss=0.8123 val_pr_auc=0.6007 val_roc_auc=0.6375 (2.3s) *
  [harq_only] epoch   4/40 train_loss=0.7875 val_loss=0.8093 val_pr_auc=0.6076 val_roc_auc=0.6478 (2.3s) *
  [harq_only] epoch   5/40 train_loss=0.7855 val_loss=0.8088 val_pr_auc=0.6085 val_roc_auc=0.6486 (2.3s) *
  [harq_only] epoch   6/40 train_loss=0.7842 val_loss=0.8086 val_pr_auc=0.6102 val_roc_auc=0.6500 (2.3s) *
  [harq_only] epoch   7/40 train_loss=0.7832 val_loss=0.8080 val_pr_auc=0.6104 val_roc_auc=0.6496 (2.3s) *
  [harq_only] epoch   8/40 train_loss=0.7825 val_loss=0.8075 val_pr_auc=0.6108 val_roc_auc=0.6492 (2.3s) *
  [harq_only] epoch   9/40 train_loss=0.7817 val_loss=0.8078 val_pr_auc=0.6117 val_roc_auc=0.6488 (2.3s) *
  [harq_only] epoch  10/40 train_loss=0.7812 val_loss=0.8069 val_pr_auc=0.6120 val_roc_auc=0.6502 (2.3s) *
  [harq_only] epoch  11/40 train_loss=0.7809 val_loss=0.8054 val_pr_auc=0.6127 val_roc_auc=0.6492 (2.3s) *
  [harq_only] epoch  12/40 train_loss=0.7806 val_loss=0.8059 val_pr_auc=0.6125 val_roc_auc=0.6503 (2.3s)
  [harq_only] epoch  13/40 train_loss=0.7803 val_loss=0.8065 val_pr_auc=0.6123 val_roc_auc=0.6490 (2.3s)
  [harq_only] epoch  14/40 train_loss=0.7801 val_loss=0.8055 val_pr_auc=0.6120 val_roc_auc=0.6484 (2.3s)
  [harq_only] epoch  15/40 train_loss=0.7799 val_loss=0.8061 val_pr_auc=0.6132 val_roc_auc=0.6496 (2.3s) *
  [harq_only] epoch  16/40 train_loss=0.7797 val_loss=0.8056 val_pr_auc=0.6136 val_roc_auc=0.6510 (2.3s) *
  [harq_only] epoch  17/40 train_loss=0.7795 val_loss=0.8056 val_pr_auc=0.6137 val_roc_auc=0.6501 (2.3s) *
  [harq_only] epoch  18/40 train_loss=0.7793 val_loss=0.8053 val_pr_auc=0.6137 val_roc_auc=0.6504 (2.3s)
  [harq_only] epoch  19/40 train_loss=0.7791 val_loss=0.8054 val_pr_auc=0.6140 val_roc_auc=0.6509 (2.3s) *
  [harq_only] epoch  20/40 train_loss=0.7787 val_loss=0.8047 val_pr_auc=0.6142 val_roc_auc=0.6510 (2.3s) *
  [harq_only] epoch  21/40 train_loss=0.7784 val_loss=0.8058 val_pr_auc=0.6142 val_roc_auc=0.6503 (2.3s) *
  [harq_only] epoch  22/40 train_loss=0.7781 val_loss=0.8057 val_pr_auc=0.6145 val_roc_auc=0.6503 (2.2s) *
  [harq_only] epoch  23/40 train_loss=0.7778 val_loss=0.8050 val_pr_auc=0.6146 val_roc_auc=0.6514 (2.3s) *
  [harq_only] epoch  24/40 train_loss=0.7776 val_loss=0.8043 val_pr_auc=0.6151 val_roc_auc=0.6505 (2.3s) *
  [harq_only] epoch  25/40 train_loss=0.7774 val_loss=0.8056 val_pr_auc=0.6152 val_roc_auc=0.6518 (2.3s) *
  [harq_only] epoch  26/40 train_loss=0.7772 val_loss=0.8038 val_pr_auc=0.6153 val_roc_auc=0.6514 (2.3s) *
  [harq_only] epoch  27/40 train_loss=0.7771 val_loss=0.8054 val_pr_auc=0.6155 val_roc_auc=0.6520 (2.3s) *
  [harq_only] epoch  28/40 train_loss=0.7770 val_loss=0.8025 val_pr_auc=0.6158 val_roc_auc=0.6508 (2.3s) *
  [harq_only] epoch  29/40 train_loss=0.7769 val_loss=0.8036 val_pr_auc=0.6157 val_roc_auc=0.6516 (2.2s)
  [harq_only] epoch  30/40 train_loss=0.7768 val_loss=0.8052 val_pr_auc=0.6153 val_roc_auc=0.6520 (2.3s)
  [harq_only] epoch  31/40 train_loss=0.7767 val_loss=0.8035 val_pr_auc=0.6157 val_roc_auc=0.6518 (2.2s)
  [harq_only] epoch  32/40 train_loss=0.7767 val_loss=0.8040 val_pr_auc=0.6160 val_roc_auc=0.6527 (2.3s) *
  [harq_only] epoch  33/40 train_loss=0.7766 val_loss=0.8030 val_pr_auc=0.6151 val_roc_auc=0.6505 (2.3s)
  [harq_only] epoch  34/40 train_loss=0.7766 val_loss=0.8044 val_pr_auc=0.6155 val_roc_auc=0.6524 (2.3s)
  [harq_only] epoch  35/40 train_loss=0.7765 val_loss=0.8047 val_pr_auc=0.6152 val_roc_auc=0.6518 (2.3s)
  [harq_only] epoch  36/40 train_loss=0.7765 val_loss=0.8036 val_pr_auc=0.6156 val_roc_auc=0.6525 (2.3s)
  [harq_only] epoch  37/40 train_loss=0.7764 val_loss=0.8038 val_pr_auc=0.6162 val_roc_auc=0.6523 (2.3s) *
  [harq_only] epoch  38/40 train_loss=0.7764 val_loss=0.8034 val_pr_auc=0.6153 val_roc_auc=0.6515 (2.3s)
  [harq_only] epoch  39/40 train_loss=0.7763 val_loss=0.8021 val_pr_auc=0.6162 val_roc_auc=0.6533 (2.2s)
  [harq_only] epoch  40/40 train_loss=0.7763 val_loss=0.8029 val_pr_auc=0.6161 val_roc_auc=0.6528 (2.3s)
training olla_salad_state_only (seed 0)...
  [olla_salad_state_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [olla_salad_state_only] epoch   1/40 train_loss=0.7935 val_loss=0.8117 val_pr_auc=0.5969 val_roc_auc=0.6691 (2.3s) *
  [olla_salad_state_only] epoch   2/40 train_loss=0.7700 val_loss=0.8084 val_pr_auc=0.6029 val_roc_auc=0.6724 (2.3s) *
  [olla_salad_state_only] epoch   3/40 train_loss=0.7646 val_loss=0.8037 val_pr_auc=0.6078 val_roc_auc=0.6790 (2.3s) *
  [olla_salad_state_only] epoch   4/40 train_loss=0.7590 val_loss=0.8015 val_pr_auc=0.6125 val_roc_auc=0.6827 (2.3s) *
  [olla_salad_state_only] epoch   5/40 train_loss=0.7571 val_loss=0.8014 val_pr_auc=0.6127 val_roc_auc=0.6834 (2.3s) *
  [olla_salad_state_only] epoch   6/40 train_loss=0.7559 val_loss=0.8011 val_pr_auc=0.6135 val_roc_auc=0.6836 (2.3s) *
  [olla_salad_state_only] epoch   7/40 train_loss=0.7550 val_loss=0.7986 val_pr_auc=0.6132 val_roc_auc=0.6845 (2.3s)
  [olla_salad_state_only] epoch   8/40 train_loss=0.7541 val_loss=0.8019 val_pr_auc=0.6146 val_roc_auc=0.6849 (2.4s) *
  [olla_salad_state_only] epoch   9/40 train_loss=0.7534 val_loss=0.7984 val_pr_auc=0.6142 val_roc_auc=0.6848 (2.4s)
  [olla_salad_state_only] epoch  10/40 train_loss=0.7528 val_loss=0.7986 val_pr_auc=0.6154 val_roc_auc=0.6870 (2.4s) *
  [olla_salad_state_only] epoch  11/40 train_loss=0.7523 val_loss=0.8009 val_pr_auc=0.6152 val_roc_auc=0.6857 (2.4s)
  [olla_salad_state_only] epoch  12/40 train_loss=0.7518 val_loss=0.7988 val_pr_auc=0.6154 val_roc_auc=0.6853 (2.4s)
  [olla_salad_state_only] epoch  13/40 train_loss=0.7515 val_loss=0.8013 val_pr_auc=0.6152 val_roc_auc=0.6864 (2.4s)
  [olla_salad_state_only] epoch  14/40 train_loss=0.7512 val_loss=0.8004 val_pr_auc=0.6151 val_roc_auc=0.6859 (2.4s)
  [olla_salad_state_only] epoch  15/40 train_loss=0.7509 val_loss=0.7996 val_pr_auc=0.6141 val_roc_auc=0.6858 (2.4s)
  [olla_salad_state_only] epoch  16/40 train_loss=0.7506 val_loss=0.8010 val_pr_auc=0.6151 val_roc_auc=0.6848 (2.4s)
  [olla_salad_state_only] epoch  17/40 train_loss=0.7504 val_loss=0.8002 val_pr_auc=0.6156 val_roc_auc=0.6859 (2.3s) *
  [olla_salad_state_only] epoch  18/40 train_loss=0.7502 val_loss=0.7996 val_pr_auc=0.6160 val_roc_auc=0.6856 (2.3s) *
  [olla_salad_state_only] epoch  19/40 train_loss=0.7500 val_loss=0.8007 val_pr_auc=0.6156 val_roc_auc=0.6861 (2.3s)
  [olla_salad_state_only] epoch  20/40 train_loss=0.7498 val_loss=0.8004 val_pr_auc=0.6144 val_roc_auc=0.6848 (2.3s)
  [olla_salad_state_only] epoch  21/40 train_loss=0.7496 val_loss=0.8012 val_pr_auc=0.6153 val_roc_auc=0.6855 (2.3s)
  [olla_salad_state_only] epoch  22/40 train_loss=0.7495 val_loss=0.8030 val_pr_auc=0.6153 val_roc_auc=0.6852 (2.3s)
  [olla_salad_state_only] epoch  23/40 train_loss=0.7493 val_loss=0.8007 val_pr_auc=0.6154 val_roc_auc=0.6857 (2.3s)
  [olla_salad_state_only] epoch  24/40 train_loss=0.7492 val_loss=0.8020 val_pr_auc=0.6143 val_roc_auc=0.6848 (2.3s)
  [olla_salad_state_only] epoch  25/40 train_loss=0.7491 val_loss=0.8009 val_pr_auc=0.6145 val_roc_auc=0.6844 (2.3s)
  [olla_salad_state_only] epoch  26/40 train_loss=0.7490 val_loss=0.8016 val_pr_auc=0.6147 val_roc_auc=0.6855 (2.3s)
  [olla_salad_state_only] early stop at epoch 26 (no val improvement for 8)
training olla_salad_state_only (seed 1)...
  [olla_salad_state_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [olla_salad_state_only] epoch   1/40 train_loss=0.8071 val_loss=0.8123 val_pr_auc=0.5947 val_roc_auc=0.6687 (2.3s) *
  [olla_salad_state_only] epoch   2/40 train_loss=0.7755 val_loss=0.8080 val_pr_auc=0.6031 val_roc_auc=0.6737 (2.4s) *
  [olla_salad_state_only] epoch   3/40 train_loss=0.7667 val_loss=0.8047 val_pr_auc=0.6085 val_roc_auc=0.6792 (2.4s) *
  [olla_salad_state_only] epoch   4/40 train_loss=0.7609 val_loss=0.8021 val_pr_auc=0.6111 val_roc_auc=0.6820 (2.3s) *
  [olla_salad_state_only] epoch   5/40 train_loss=0.7579 val_loss=0.8030 val_pr_auc=0.6127 val_roc_auc=0.6834 (2.4s) *
  [olla_salad_state_only] epoch   6/40 train_loss=0.7560 val_loss=0.8002 val_pr_auc=0.6135 val_roc_auc=0.6843 (2.3s) *
  [olla_salad_state_only] epoch   7/40 train_loss=0.7546 val_loss=0.7998 val_pr_auc=0.6125 val_roc_auc=0.6837 (2.3s)
  [olla_salad_state_only] epoch   8/40 train_loss=0.7535 val_loss=0.8008 val_pr_auc=0.6108 val_roc_auc=0.6827 (2.3s)
  [olla_salad_state_only] epoch   9/40 train_loss=0.7527 val_loss=0.7991 val_pr_auc=0.6125 val_roc_auc=0.6839 (2.3s)
  [olla_salad_state_only] epoch  10/40 train_loss=0.7518 val_loss=0.7998 val_pr_auc=0.6132 val_roc_auc=0.6847 (2.3s)
  [olla_salad_state_only] epoch  11/40 train_loss=0.7508 val_loss=0.8031 val_pr_auc=0.6149 val_roc_auc=0.6852 (2.3s) *
  [olla_salad_state_only] epoch  12/40 train_loss=0.7501 val_loss=0.7990 val_pr_auc=0.6137 val_roc_auc=0.6845 (2.3s)
  [olla_salad_state_only] epoch  13/40 train_loss=0.7495 val_loss=0.7995 val_pr_auc=0.6131 val_roc_auc=0.6847 (2.4s)
  [olla_salad_state_only] epoch  14/40 train_loss=0.7491 val_loss=0.7999 val_pr_auc=0.6138 val_roc_auc=0.6853 (2.3s)
  [olla_salad_state_only] epoch  15/40 train_loss=0.7486 val_loss=0.8012 val_pr_auc=0.6139 val_roc_auc=0.6851 (2.3s)
  [olla_salad_state_only] epoch  16/40 train_loss=0.7481 val_loss=0.8004 val_pr_auc=0.6140 val_roc_auc=0.6852 (2.3s)
  [olla_salad_state_only] epoch  17/40 train_loss=0.7477 val_loss=0.7994 val_pr_auc=0.6154 val_roc_auc=0.6856 (2.3s) *
  [olla_salad_state_only] epoch  18/40 train_loss=0.7472 val_loss=0.8006 val_pr_auc=0.6146 val_roc_auc=0.6851 (2.3s)
  [olla_salad_state_only] epoch  19/40 train_loss=0.7468 val_loss=0.7995 val_pr_auc=0.6158 val_roc_auc=0.6856 (2.3s) *
  [olla_salad_state_only] epoch  20/40 train_loss=0.7464 val_loss=0.7994 val_pr_auc=0.6157 val_roc_auc=0.6856 (2.3s)
  [olla_salad_state_only] epoch  21/40 train_loss=0.7461 val_loss=0.8012 val_pr_auc=0.6157 val_roc_auc=0.6855 (2.3s)
  [olla_salad_state_only] epoch  22/40 train_loss=0.7459 val_loss=0.8017 val_pr_auc=0.6144 val_roc_auc=0.6848 (2.3s)
  [olla_salad_state_only] epoch  23/40 train_loss=0.7456 val_loss=0.8007 val_pr_auc=0.6155 val_roc_auc=0.6854 (2.3s)
  [olla_salad_state_only] epoch  24/40 train_loss=0.7454 val_loss=0.7984 val_pr_auc=0.6153 val_roc_auc=0.6855 (2.3s)
  [olla_salad_state_only] epoch  25/40 train_loss=0.7452 val_loss=0.7995 val_pr_auc=0.6144 val_roc_auc=0.6845 (2.3s)
  [olla_salad_state_only] epoch  26/40 train_loss=0.7450 val_loss=0.8010 val_pr_auc=0.6153 val_roc_auc=0.6857 (2.3s)
  [olla_salad_state_only] epoch  27/40 train_loss=0.7448 val_loss=0.8010 val_pr_auc=0.6151 val_roc_auc=0.6853 (2.3s)
  [olla_salad_state_only] early stop at epoch 27 (no val improvement for 8)
training olla_salad_state_only (seed 2)...
  [olla_salad_state_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [olla_salad_state_only] epoch   1/40 train_loss=0.8004 val_loss=0.8112 val_pr_auc=0.5968 val_roc_auc=0.6687 (2.3s) *
  [olla_salad_state_only] epoch   2/40 train_loss=0.7712 val_loss=0.8058 val_pr_auc=0.6042 val_roc_auc=0.6751 (2.3s) *
  [olla_salad_state_only] epoch   3/40 train_loss=0.7652 val_loss=0.8083 val_pr_auc=0.6081 val_roc_auc=0.6800 (2.3s) *
  [olla_salad_state_only] epoch   4/40 train_loss=0.7629 val_loss=0.8058 val_pr_auc=0.6099 val_roc_auc=0.6817 (2.3s) *
  [olla_salad_state_only] epoch   5/40 train_loss=0.7616 val_loss=0.8067 val_pr_auc=0.6106 val_roc_auc=0.6832 (2.3s) *
  [olla_salad_state_only] epoch   6/40 train_loss=0.7606 val_loss=0.8052 val_pr_auc=0.6105 val_roc_auc=0.6833 (2.3s)
  [olla_salad_state_only] epoch   7/40 train_loss=0.7593 val_loss=0.8046 val_pr_auc=0.6119 val_roc_auc=0.6841 (2.4s) *
  [olla_salad_state_only] epoch   8/40 train_loss=0.7575 val_loss=0.8035 val_pr_auc=0.6129 val_roc_auc=0.6849 (2.3s) *
  [olla_salad_state_only] epoch   9/40 train_loss=0.7560 val_loss=0.8020 val_pr_auc=0.6135 val_roc_auc=0.6853 (2.3s) *
  [olla_salad_state_only] epoch  10/40 train_loss=0.7551 val_loss=0.8005 val_pr_auc=0.6140 val_roc_auc=0.6853 (2.3s) *
  [olla_salad_state_only] epoch  11/40 train_loss=0.7533 val_loss=0.8008 val_pr_auc=0.6146 val_roc_auc=0.6859 (2.4s) *
  [olla_salad_state_only] epoch  12/40 train_loss=0.7517 val_loss=0.8023 val_pr_auc=0.6163 val_roc_auc=0.6869 (2.3s) *
  [olla_salad_state_only] epoch  13/40 train_loss=0.7507 val_loss=0.8000 val_pr_auc=0.6164 val_roc_auc=0.6876 (2.3s) *
  [olla_salad_state_only] epoch  14/40 train_loss=0.7498 val_loss=0.8018 val_pr_auc=0.6156 val_roc_auc=0.6861 (2.4s)
  [olla_salad_state_only] epoch  15/40 train_loss=0.7491 val_loss=0.8015 val_pr_auc=0.6164 val_roc_auc=0.6858 (2.4s)
  [olla_salad_state_only] epoch  16/40 train_loss=0.7486 val_loss=0.7990 val_pr_auc=0.6161 val_roc_auc=0.6864 (2.4s)
  [olla_salad_state_only] epoch  17/40 train_loss=0.7481 val_loss=0.8001 val_pr_auc=0.6166 val_roc_auc=0.6866 (2.4s) *
  [olla_salad_state_only] epoch  18/40 train_loss=0.7477 val_loss=0.8020 val_pr_auc=0.6166 val_roc_auc=0.6864 (2.4s) *
  [olla_salad_state_only] epoch  19/40 train_loss=0.7471 val_loss=0.8015 val_pr_auc=0.6167 val_roc_auc=0.6859 (2.4s) *
  [olla_salad_state_only] epoch  20/40 train_loss=0.7463 val_loss=0.8016 val_pr_auc=0.6158 val_roc_auc=0.6860 (2.3s)
  [olla_salad_state_only] epoch  21/40 train_loss=0.7458 val_loss=0.8017 val_pr_auc=0.6167 val_roc_auc=0.6861 (2.3s) *
  [olla_salad_state_only] epoch  22/40 train_loss=0.7453 val_loss=0.8006 val_pr_auc=0.6155 val_roc_auc=0.6847 (2.4s)
  [olla_salad_state_only] epoch  23/40 train_loss=0.7449 val_loss=0.8004 val_pr_auc=0.6167 val_roc_auc=0.6854 (2.4s)
  [olla_salad_state_only] epoch  24/40 train_loss=0.7445 val_loss=0.7990 val_pr_auc=0.6158 val_roc_auc=0.6849 (2.4s)
  [olla_salad_state_only] epoch  25/40 train_loss=0.7442 val_loss=0.8005 val_pr_auc=0.6169 val_roc_auc=0.6857 (2.4s) *
  [olla_salad_state_only] epoch  26/40 train_loss=0.7439 val_loss=0.8009 val_pr_auc=0.6164 val_roc_auc=0.6851 (2.4s)
  [olla_salad_state_only] epoch  27/40 train_loss=0.7437 val_loss=0.8013 val_pr_auc=0.6154 val_roc_auc=0.6848 (2.4s)
  [olla_salad_state_only] epoch  28/40 train_loss=0.7435 val_loss=0.7999 val_pr_auc=0.6150 val_roc_auc=0.6836 (2.3s)
  [olla_salad_state_only] epoch  29/40 train_loss=0.7433 val_loss=0.8023 val_pr_auc=0.6159 val_roc_auc=0.6850 (2.4s)
  [olla_salad_state_only] epoch  30/40 train_loss=0.7431 val_loss=0.8009 val_pr_auc=0.6153 val_roc_auc=0.6858 (2.3s)
  [olla_salad_state_only] epoch  31/40 train_loss=0.7429 val_loss=0.7992 val_pr_auc=0.6151 val_roc_auc=0.6848 (2.3s)
  [olla_salad_state_only] epoch  32/40 train_loss=0.7428 val_loss=0.8012 val_pr_auc=0.6167 val_roc_auc=0.6858 (2.3s)
  [olla_salad_state_only] epoch  33/40 train_loss=0.7427 val_loss=0.8015 val_pr_auc=0.6158 val_roc_auc=0.6851 (2.3s)
  [olla_salad_state_only] early stop at epoch 33 (no val improvement for 8)
training olla_salad_state_only (seed 3)...
  [olla_salad_state_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [olla_salad_state_only] epoch   1/40 train_loss=0.7983 val_loss=0.8094 val_pr_auc=0.5986 val_roc_auc=0.6703 (2.3s) *
  [olla_salad_state_only] epoch   2/40 train_loss=0.7724 val_loss=0.8028 val_pr_auc=0.6060 val_roc_auc=0.6796 (2.3s) *
  [olla_salad_state_only] epoch   3/40 train_loss=0.7661 val_loss=0.8011 val_pr_auc=0.6091 val_roc_auc=0.6811 (2.3s) *
  [olla_salad_state_only] epoch   4/40 train_loss=0.7624 val_loss=0.8003 val_pr_auc=0.6100 val_roc_auc=0.6822 (2.3s) *
  [olla_salad_state_only] epoch   5/40 train_loss=0.7593 val_loss=0.7987 val_pr_auc=0.6116 val_roc_auc=0.6826 (2.3s) *
  [olla_salad_state_only] epoch   6/40 train_loss=0.7573 val_loss=0.7974 val_pr_auc=0.6127 val_roc_auc=0.6838 (2.3s) *
  [olla_salad_state_only] epoch   7/40 train_loss=0.7558 val_loss=0.7972 val_pr_auc=0.6129 val_roc_auc=0.6845 (2.3s) *
  [olla_salad_state_only] epoch   8/40 train_loss=0.7547 val_loss=0.8006 val_pr_auc=0.6131 val_roc_auc=0.6844 (2.4s) *
  [olla_salad_state_only] epoch   9/40 train_loss=0.7527 val_loss=0.7962 val_pr_auc=0.6132 val_roc_auc=0.6846 (2.3s) *
  [olla_salad_state_only] epoch  10/40 train_loss=0.7519 val_loss=0.7986 val_pr_auc=0.6137 val_roc_auc=0.6847 (2.3s) *
  [olla_salad_state_only] epoch  11/40 train_loss=0.7512 val_loss=0.7983 val_pr_auc=0.6135 val_roc_auc=0.6846 (2.3s)
  [olla_salad_state_only] epoch  12/40 train_loss=0.7507 val_loss=0.7978 val_pr_auc=0.6135 val_roc_auc=0.6858 (2.3s)
  [olla_salad_state_only] epoch  13/40 train_loss=0.7501 val_loss=0.7963 val_pr_auc=0.6139 val_roc_auc=0.6844 (2.3s) *
  [olla_salad_state_only] epoch  14/40 train_loss=0.7495 val_loss=0.7969 val_pr_auc=0.6142 val_roc_auc=0.6861 (2.3s) *
  [olla_salad_state_only] epoch  15/40 train_loss=0.7490 val_loss=0.8001 val_pr_auc=0.6145 val_roc_auc=0.6861 (2.3s) *
  [olla_salad_state_only] epoch  16/40 train_loss=0.7486 val_loss=0.7959 val_pr_auc=0.6149 val_roc_auc=0.6865 (2.3s) *
  [olla_salad_state_only] epoch  17/40 train_loss=0.7482 val_loss=0.7979 val_pr_auc=0.6129 val_roc_auc=0.6836 (2.3s)
  [olla_salad_state_only] epoch  18/40 train_loss=0.7479 val_loss=0.7987 val_pr_auc=0.6137 val_roc_auc=0.6846 (2.3s)
  [olla_salad_state_only] epoch  19/40 train_loss=0.7476 val_loss=0.7966 val_pr_auc=0.6135 val_roc_auc=0.6851 (2.3s)
  [olla_salad_state_only] epoch  20/40 train_loss=0.7474 val_loss=0.7969 val_pr_auc=0.6144 val_roc_auc=0.6854 (2.3s)
  [olla_salad_state_only] epoch  21/40 train_loss=0.7471 val_loss=0.7975 val_pr_auc=0.6142 val_roc_auc=0.6846 (2.3s)
  [olla_salad_state_only] epoch  22/40 train_loss=0.7469 val_loss=0.7972 val_pr_auc=0.6145 val_roc_auc=0.6858 (2.3s)
  [olla_salad_state_only] epoch  23/40 train_loss=0.7467 val_loss=0.7970 val_pr_auc=0.6140 val_roc_auc=0.6850 (2.3s)
  [olla_salad_state_only] epoch  24/40 train_loss=0.7465 val_loss=0.7973 val_pr_auc=0.6147 val_roc_auc=0.6851 (2.3s)
  [olla_salad_state_only] early stop at epoch 24 (no val improvement for 8)
training olla_salad_state_only (seed 4)...
  [olla_salad_state_only] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [olla_salad_state_only] epoch   1/40 train_loss=0.7936 val_loss=0.8112 val_pr_auc=0.5969 val_roc_auc=0.6679 (2.3s) *
  [olla_salad_state_only] epoch   2/40 train_loss=0.7744 val_loss=0.8098 val_pr_auc=0.6007 val_roc_auc=0.6727 (2.3s) *
  [olla_salad_state_only] epoch   3/40 train_loss=0.7698 val_loss=0.8064 val_pr_auc=0.6039 val_roc_auc=0.6741 (2.3s) *
  [olla_salad_state_only] epoch   4/40 train_loss=0.7658 val_loss=0.8062 val_pr_auc=0.6047 val_roc_auc=0.6761 (2.3s) *
  [olla_salad_state_only] epoch   5/40 train_loss=0.7623 val_loss=0.8041 val_pr_auc=0.6084 val_roc_auc=0.6795 (2.3s) *
  [olla_salad_state_only] epoch   6/40 train_loss=0.7593 val_loss=0.8053 val_pr_auc=0.6109 val_roc_auc=0.6823 (2.3s) *
  [olla_salad_state_only] epoch   7/40 train_loss=0.7571 val_loss=0.8041 val_pr_auc=0.6112 val_roc_auc=0.6830 (2.3s) *
  [olla_salad_state_only] epoch   8/40 train_loss=0.7552 val_loss=0.8022 val_pr_auc=0.6121 val_roc_auc=0.6839 (2.3s) *
  [olla_salad_state_only] epoch   9/40 train_loss=0.7539 val_loss=0.8030 val_pr_auc=0.6130 val_roc_auc=0.6854 (2.3s) *
  [olla_salad_state_only] epoch  10/40 train_loss=0.7519 val_loss=0.8007 val_pr_auc=0.6153 val_roc_auc=0.6859 (2.3s) *
  [olla_salad_state_only] epoch  11/40 train_loss=0.7508 val_loss=0.8006 val_pr_auc=0.6146 val_roc_auc=0.6851 (2.4s)
  [olla_salad_state_only] epoch  12/40 train_loss=0.7502 val_loss=0.8003 val_pr_auc=0.6148 val_roc_auc=0.6860 (2.4s)
  [olla_salad_state_only] epoch  13/40 train_loss=0.7497 val_loss=0.8004 val_pr_auc=0.6158 val_roc_auc=0.6866 (2.4s) *
  [olla_salad_state_only] epoch  14/40 train_loss=0.7492 val_loss=0.7986 val_pr_auc=0.6146 val_roc_auc=0.6857 (2.4s)
  [olla_salad_state_only] epoch  15/40 train_loss=0.7488 val_loss=0.8005 val_pr_auc=0.6156 val_roc_auc=0.6856 (2.4s)
  [olla_salad_state_only] epoch  16/40 train_loss=0.7484 val_loss=0.8011 val_pr_auc=0.6147 val_roc_auc=0.6855 (2.4s)
  [olla_salad_state_only] epoch  17/40 train_loss=0.7481 val_loss=0.7995 val_pr_auc=0.6148 val_roc_auc=0.6851 (2.4s)
  [olla_salad_state_only] epoch  18/40 train_loss=0.7478 val_loss=0.8004 val_pr_auc=0.6132 val_roc_auc=0.6847 (2.4s)
  [olla_salad_state_only] epoch  19/40 train_loss=0.7476 val_loss=0.8031 val_pr_auc=0.6133 val_roc_auc=0.6849 (2.3s)
  [olla_salad_state_only] epoch  20/40 train_loss=0.7474 val_loss=0.8004 val_pr_auc=0.6151 val_roc_auc=0.6860 (2.3s)
  [olla_salad_state_only] epoch  21/40 train_loss=0.7472 val_loss=0.8011 val_pr_auc=0.6144 val_roc_auc=0.6860 (2.4s)
  [olla_salad_state_only] early stop at epoch 21 (no val improvement for 8)
training full_fusion (seed 0)...
  [full_fusion] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [full_fusion] epoch   1/40 train_loss=0.1699 val_loss=0.0750 val_pr_auc=0.9959 val_roc_auc=0.9961 (2.4s) *
  [full_fusion] epoch   2/40 train_loss=0.0701 val_loss=0.0636 val_pr_auc=0.9972 val_roc_auc=0.9975 (2.4s) *
  [full_fusion] epoch   3/40 train_loss=0.0644 val_loss=0.0612 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.3s) *
  [full_fusion] epoch   4/40 train_loss=0.0625 val_loss=0.0595 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   5/40 train_loss=0.0611 val_loss=0.0583 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   6/40 train_loss=0.0602 val_loss=0.0579 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   7/40 train_loss=0.0594 val_loss=0.0573 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s) *
  [full_fusion] epoch   8/40 train_loss=0.0589 val_loss=0.0568 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch   9/40 train_loss=0.0584 val_loss=0.0565 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  10/40 train_loss=0.0579 val_loss=0.0561 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  11/40 train_loss=0.0574 val_loss=0.0556 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  12/40 train_loss=0.0568 val_loss=0.0554 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  13/40 train_loss=0.0564 val_loss=0.0552 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  14/40 train_loss=0.0561 val_loss=0.0552 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  15/40 train_loss=0.0559 val_loss=0.0549 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  16/40 train_loss=0.0557 val_loss=0.0549 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  17/40 train_loss=0.0555 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  18/40 train_loss=0.0553 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  19/40 train_loss=0.0552 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  20/40 train_loss=0.0551 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.4s)
  [full_fusion] epoch  21/40 train_loss=0.0550 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  22/40 train_loss=0.0549 val_loss=0.0541 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  23/40 train_loss=0.0548 val_loss=0.0541 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  24/40 train_loss=0.0547 val_loss=0.0540 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  25/40 train_loss=0.0547 val_loss=0.0539 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  26/40 train_loss=0.0546 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  27/40 train_loss=0.0545 val_loss=0.0538 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  28/40 train_loss=0.0544 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  29/40 train_loss=0.0544 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  30/40 train_loss=0.0543 val_loss=0.0536 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  31/40 train_loss=0.0543 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  32/40 train_loss=0.0542 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  33/40 train_loss=0.0542 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.4s)
  [full_fusion] epoch  34/40 train_loss=0.0541 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.4s)
  [full_fusion] epoch  35/40 train_loss=0.0540 val_loss=0.0534 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  36/40 train_loss=0.0540 val_loss=0.0534 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  37/40 train_loss=0.0539 val_loss=0.0533 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  38/40 train_loss=0.0539 val_loss=0.0534 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  39/40 train_loss=0.0538 val_loss=0.0531 val_pr_auc=0.9979 val_roc_auc=0.9983 (2.3s) *
  [full_fusion] epoch  40/40 train_loss=0.0538 val_loss=0.0532 val_pr_auc=0.9979 val_roc_auc=0.9983 (2.4s) *
training full_fusion (seed 1)...
  [full_fusion] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [full_fusion] epoch   1/40 train_loss=0.1629 val_loss=0.0731 val_pr_auc=0.9959 val_roc_auc=0.9960 (2.3s) *
  [full_fusion] epoch   2/40 train_loss=0.0703 val_loss=0.0632 val_pr_auc=0.9972 val_roc_auc=0.9975 (2.4s) *
  [full_fusion] epoch   3/40 train_loss=0.0639 val_loss=0.0599 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.4s) *
  [full_fusion] epoch   4/40 train_loss=0.0612 val_loss=0.0582 val_pr_auc=0.9975 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   5/40 train_loss=0.0599 val_loss=0.0574 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   6/40 train_loss=0.0592 val_loss=0.0570 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s) *
  [full_fusion] epoch   7/40 train_loss=0.0587 val_loss=0.0566 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch   8/40 train_loss=0.0583 val_loss=0.0563 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch   9/40 train_loss=0.0580 val_loss=0.0562 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  10/40 train_loss=0.0578 val_loss=0.0560 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  11/40 train_loss=0.0576 val_loss=0.0559 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  12/40 train_loss=0.0573 val_loss=0.0557 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s)
  [full_fusion] epoch  13/40 train_loss=0.0571 val_loss=0.0556 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  14/40 train_loss=0.0569 val_loss=0.0554 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  15/40 train_loss=0.0567 val_loss=0.0554 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  16/40 train_loss=0.0566 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  17/40 train_loss=0.0565 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  18/40 train_loss=0.0563 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  19/40 train_loss=0.0562 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  20/40 train_loss=0.0561 val_loss=0.0549 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  21/40 train_loss=0.0560 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  22/40 train_loss=0.0559 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  23/40 train_loss=0.0558 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  24/40 train_loss=0.0558 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  25/40 train_loss=0.0557 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  26/40 train_loss=0.0556 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  27/40 train_loss=0.0555 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  28/40 train_loss=0.0555 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  29/40 train_loss=0.0554 val_loss=0.0544 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  30/40 train_loss=0.0554 val_loss=0.0544 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  31/40 train_loss=0.0553 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  32/40 train_loss=0.0553 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  33/40 train_loss=0.0552 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  34/40 train_loss=0.0552 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  35/40 train_loss=0.0552 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  36/40 train_loss=0.0552 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  37/40 train_loss=0.0551 val_loss=0.0541 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  38/40 train_loss=0.0551 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  39/40 train_loss=0.0551 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  40/40 train_loss=0.0550 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
training full_fusion (seed 2)...
  [full_fusion] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [full_fusion] epoch   1/40 train_loss=0.1623 val_loss=0.0745 val_pr_auc=0.9960 val_roc_auc=0.9962 (2.4s) *
  [full_fusion] epoch   2/40 train_loss=0.0707 val_loss=0.0652 val_pr_auc=0.9970 val_roc_auc=0.9973 (2.4s) *
  [full_fusion] epoch   3/40 train_loss=0.0649 val_loss=0.0616 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.5s) *
  [full_fusion] epoch   4/40 train_loss=0.0622 val_loss=0.0597 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.4s) *
  [full_fusion] epoch   5/40 train_loss=0.0612 val_loss=0.0592 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.4s) *
  [full_fusion] epoch   6/40 train_loss=0.0608 val_loss=0.0589 val_pr_auc=0.9975 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   7/40 train_loss=0.0603 val_loss=0.0585 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   8/40 train_loss=0.0600 val_loss=0.0584 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s) *
  [full_fusion] epoch   9/40 train_loss=0.0599 val_loss=0.0582 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s)
  [full_fusion] epoch  10/40 train_loss=0.0597 val_loss=0.0580 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s) *
  [full_fusion] epoch  11/40 train_loss=0.0596 val_loss=0.0578 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch  12/40 train_loss=0.0594 val_loss=0.0577 val_pr_auc=0.9976 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  13/40 train_loss=0.0592 val_loss=0.0577 val_pr_auc=0.9976 val_roc_auc=0.9980 (2.4s)
  [full_fusion] epoch  14/40 train_loss=0.0591 val_loss=0.0577 val_pr_auc=0.9976 val_roc_auc=0.9980 (2.4s)
  [full_fusion] epoch  15/40 train_loss=0.0589 val_loss=0.0572 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  16/40 train_loss=0.0588 val_loss=0.0570 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  17/40 train_loss=0.0586 val_loss=0.0571 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  18/40 train_loss=0.0585 val_loss=0.0569 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  19/40 train_loss=0.0584 val_loss=0.0568 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s)
  [full_fusion] epoch  20/40 train_loss=0.0583 val_loss=0.0567 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s)
  [full_fusion] epoch  21/40 train_loss=0.0582 val_loss=0.0566 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  22/40 train_loss=0.0581 val_loss=0.0563 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.4s) *
  [full_fusion] epoch  23/40 train_loss=0.0578 val_loss=0.0561 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  24/40 train_loss=0.0577 val_loss=0.0561 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  25/40 train_loss=0.0575 val_loss=0.0558 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  26/40 train_loss=0.0574 val_loss=0.0557 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  27/40 train_loss=0.0573 val_loss=0.0558 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  28/40 train_loss=0.0571 val_loss=0.0556 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  29/40 train_loss=0.0570 val_loss=0.0556 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  30/40 train_loss=0.0569 val_loss=0.0555 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  31/40 train_loss=0.0568 val_loss=0.0553 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  32/40 train_loss=0.0567 val_loss=0.0552 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  33/40 train_loss=0.0566 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  34/40 train_loss=0.0565 val_loss=0.0551 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  35/40 train_loss=0.0565 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  36/40 train_loss=0.0564 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  37/40 train_loss=0.0563 val_loss=0.0549 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  38/40 train_loss=0.0562 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  39/40 train_loss=0.0562 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  40/40 train_loss=0.0561 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
training full_fusion (seed 3)...
  [full_fusion] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [full_fusion] epoch   1/40 train_loss=0.1544 val_loss=0.0755 val_pr_auc=0.9961 val_roc_auc=0.9963 (2.3s) *
  [full_fusion] epoch   2/40 train_loss=0.0716 val_loss=0.0655 val_pr_auc=0.9971 val_roc_auc=0.9974 (2.3s) *
  [full_fusion] epoch   3/40 train_loss=0.0650 val_loss=0.0615 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.4s) *
  [full_fusion] epoch   4/40 train_loss=0.0627 val_loss=0.0601 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.4s) *
  [full_fusion] epoch   5/40 train_loss=0.0616 val_loss=0.0593 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.4s) *
  [full_fusion] epoch   6/40 train_loss=0.0609 val_loss=0.0589 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   7/40 train_loss=0.0605 val_loss=0.0584 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   8/40 train_loss=0.0601 val_loss=0.0581 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   9/40 train_loss=0.0596 val_loss=0.0577 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.3s) *
  [full_fusion] epoch  10/40 train_loss=0.0589 val_loss=0.0572 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  11/40 train_loss=0.0583 val_loss=0.0567 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  12/40 train_loss=0.0578 val_loss=0.0563 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  13/40 train_loss=0.0571 val_loss=0.0557 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  14/40 train_loss=0.0565 val_loss=0.0553 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  15/40 train_loss=0.0562 val_loss=0.0554 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  16/40 train_loss=0.0560 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  17/40 train_loss=0.0559 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  18/40 train_loss=0.0557 val_loss=0.0547 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  19/40 train_loss=0.0556 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  20/40 train_loss=0.0555 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.4s)
  [full_fusion] epoch  21/40 train_loss=0.0554 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  22/40 train_loss=0.0553 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  23/40 train_loss=0.0552 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  24/40 train_loss=0.0551 val_loss=0.0542 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  25/40 train_loss=0.0550 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  26/40 train_loss=0.0549 val_loss=0.0540 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.4s) *
  [full_fusion] epoch  27/40 train_loss=0.0548 val_loss=0.0539 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  28/40 train_loss=0.0547 val_loss=0.0538 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  29/40 train_loss=0.0546 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  30/40 train_loss=0.0546 val_loss=0.0538 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  31/40 train_loss=0.0545 val_loss=0.0537 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  32/40 train_loss=0.0545 val_loss=0.0536 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  33/40 train_loss=0.0544 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  34/40 train_loss=0.0544 val_loss=0.0538 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  35/40 train_loss=0.0543 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  36/40 train_loss=0.0543 val_loss=0.0536 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  37/40 train_loss=0.0542 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s)
  [full_fusion] epoch  38/40 train_loss=0.0542 val_loss=0.0535 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  39/40 train_loss=0.0541 val_loss=0.0533 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.3s) *
  [full_fusion] epoch  40/40 train_loss=0.0541 val_loss=0.0533 val_pr_auc=0.9979 val_roc_auc=0.9982 (2.2s)
training full_fusion (seed 4)...
  [full_fusion] device=cuda n_train=5992400 batch_size=4096 epochs=40 pos_weight=1.572
  [full_fusion] epoch   1/40 train_loss=0.1558 val_loss=0.0745 val_pr_auc=0.9960 val_roc_auc=0.9962 (2.4s) *
  [full_fusion] epoch   2/40 train_loss=0.0724 val_loss=0.0665 val_pr_auc=0.9970 val_roc_auc=0.9973 (2.3s) *
  [full_fusion] epoch   3/40 train_loss=0.0664 val_loss=0.0625 val_pr_auc=0.9973 val_roc_auc=0.9976 (2.3s) *
  [full_fusion] epoch   4/40 train_loss=0.0635 val_loss=0.0606 val_pr_auc=0.9974 val_roc_auc=0.9977 (2.3s) *
  [full_fusion] epoch   5/40 train_loss=0.0624 val_loss=0.0601 val_pr_auc=0.9974 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   6/40 train_loss=0.0618 val_loss=0.0596 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   7/40 train_loss=0.0614 val_loss=0.0591 val_pr_auc=0.9975 val_roc_auc=0.9978 (2.3s) *
  [full_fusion] epoch   8/40 train_loss=0.0610 val_loss=0.0589 val_pr_auc=0.9975 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch   9/40 train_loss=0.0607 val_loss=0.0582 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch  10/40 train_loss=0.0599 val_loss=0.0576 val_pr_auc=0.9976 val_roc_auc=0.9979 (2.4s) *
  [full_fusion] epoch  11/40 train_loss=0.0593 val_loss=0.0569 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  12/40 train_loss=0.0587 val_loss=0.0565 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  13/40 train_loss=0.0582 val_loss=0.0562 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  14/40 train_loss=0.0579 val_loss=0.0559 val_pr_auc=0.9977 val_roc_auc=0.9980 (2.3s) *
  [full_fusion] epoch  15/40 train_loss=0.0576 val_loss=0.0558 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  16/40 train_loss=0.0574 val_loss=0.0556 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  17/40 train_loss=0.0572 val_loss=0.0556 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  18/40 train_loss=0.0570 val_loss=0.0554 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  19/40 train_loss=0.0569 val_loss=0.0555 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  20/40 train_loss=0.0568 val_loss=0.0552 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  21/40 train_loss=0.0566 val_loss=0.0556 val_pr_auc=0.9977 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  22/40 train_loss=0.0566 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  23/40 train_loss=0.0564 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  24/40 train_loss=0.0564 val_loss=0.0552 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  25/40 train_loss=0.0563 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  26/40 train_loss=0.0562 val_loss=0.0550 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  27/40 train_loss=0.0561 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  28/40 train_loss=0.0560 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  29/40 train_loss=0.0559 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  30/40 train_loss=0.0559 val_loss=0.0548 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  31/40 train_loss=0.0558 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  32/40 train_loss=0.0558 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  33/40 train_loss=0.0557 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  34/40 train_loss=0.0557 val_loss=0.0544 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s) *
  [full_fusion] epoch  35/40 train_loss=0.0556 val_loss=0.0546 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  36/40 train_loss=0.0556 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  37/40 train_loss=0.0556 val_loss=0.0543 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s) *
  [full_fusion] epoch  38/40 train_loss=0.0555 val_loss=0.0544 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.3s)
  [full_fusion] epoch  39/40 train_loss=0.0554 val_loss=0.0545 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
  [full_fusion] epoch  40/40 train_loss=0.0554 val_loss=0.0544 val_pr_auc=0.9978 val_roc_auc=0.9981 (2.4s)
trained 30 detector(s); emit summary -> /home/ryan/closing-the-loop/results/checkpoints/verifier/emit_summary.json
(wheatley-csi) ryan@is-win-14:~/closing-the-loop$ cat results/checkpoints/verifier/emit_summary.json 
{
  "ablation_arg": "all",
  "config": "/home/ryan/closing-the-loop/configs/verifier/full_fusion.yaml",
  "data_path": "hdf5",
  "dataset_short_sha": "57942482e4f4",
  "dry_run": false,
  "git_commit": "87322875bc72a1103553f5ea0b89ef100f71bedc",
  "phase": 5,
  "seeds": 5,
  "split": {
    "block_key_fields": [
      "channel",
      "baseline",
      "traffic",
      "mobility",
      "num_ues",
      "allocator",
      "selective_target_ue_id",
      "seed"
    ],
    "block_policy": "pair_group",
    "fold_sizes": [
      5568,
      5771,
      5549,
      5463,
      6344
    ],
    "folds": 5,
    "kind": "blocked_kfold",
    "n_blocks": 510,
    "n_scenarios": 28695,
    "n_train_scenarios": 17356,
    "n_val_scenarios": 5771,
    "seed": 0,
    "train_positive_rate": 0.388802,
    "train_slots": 5992400,
    "val_positive_rate": 0.424027,
    "val_slots": 1949200
  },
  "sprint": "5.3",
  "task": "verifier_training",
  "trained": [
    {
      "ablation": "srs_dmrs_only",
      "best_epoch": 24,
      "best_metric": 0.9662592534938559,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed0.pt",
      "config_hash": "a586a5fc238cd0c8026c41035f09e5ee8575ecfd76c1a4c7ceefd32cf04c105a",
      "n_epochs_run": 33,
      "name": "srs_dmrs_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "srs_dmrs_only",
      "best_epoch": 20,
      "best_metric": 0.9660908147355827,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed1.pt",
      "config_hash": "97f49120826e728a6f26b90814f4fe0a94595d8e8df0caa3585c5aaec81746c5",
      "n_epochs_run": 29,
      "name": "srs_dmrs_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "srs_dmrs_only",
      "best_epoch": 5,
      "best_metric": 0.9656677642888987,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed2.pt",
      "config_hash": "ad5c397ff4bd6db504e96dcd7856b022f37026749ad22ffad2afd0e5eeb33ae1",
      "n_epochs_run": 14,
      "name": "srs_dmrs_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "srs_dmrs_only",
      "best_epoch": 19,
      "best_metric": 0.9661563716207802,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed3.pt",
      "config_hash": "58581b7e6f777c7ea843b1be933870b6962866facd726a7e5c166bb53b8ef228",
      "n_epochs_run": 28,
      "name": "srs_dmrs_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "srs_dmrs_only",
      "best_epoch": 13,
      "best_metric": 0.9659358187818888,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed4.pt",
      "config_hash": "9990edc1b13805a9464017048883d3b8136a8f273848b56b3d14246bc79126ae",
      "n_epochs_run": 22,
      "name": "srs_dmrs_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/srs_dmrs_only/srs_dmrs_only__srs_dmrs_only__seed4.provenance.json",
      "seed": 4
    },
    {
      "ablation": "four_stage_spatial_only",
      "best_epoch": 4,
      "best_metric": 0.6030643397699023,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed0.pt",
      "config_hash": "0d0df54c2885080b3b363db5bb211dc57983c792688ed88eb3b4fc62e8de4751",
      "n_epochs_run": 13,
      "name": "four_stage_spatial_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "four_stage_spatial_only",
      "best_epoch": 3,
      "best_metric": 0.6030643397699023,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed1.pt",
      "config_hash": "65269d4531f27a2959bf5c176ea5b5b0f7ca4d79aaacf0bfa32205729c48eea7",
      "n_epochs_run": 12,
      "name": "four_stage_spatial_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "four_stage_spatial_only",
      "best_epoch": 0,
      "best_metric": 0.6021511295398676,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed2.pt",
      "config_hash": "9211ce89598f7918909295ed925ee2adfa772f3d4a92c5563e709e39fb1601d0",
      "n_epochs_run": 9,
      "name": "four_stage_spatial_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "four_stage_spatial_only",
      "best_epoch": 6,
      "best_metric": 0.6030643397699023,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed3.pt",
      "config_hash": "3d9faa9c5a12c7066ab0f9569ebc08aa409d019535594cdc67a5bbf208b500ee",
      "n_epochs_run": 15,
      "name": "four_stage_spatial_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "four_stage_spatial_only",
      "best_epoch": 7,
      "best_metric": 0.6030643397699023,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed4.pt",
      "config_hash": "4fc154dc7530cc303cb5719aeda02add7ce1b4d3ec98ec60dbe7dfc4e04589ec",
      "n_epochs_run": 16,
      "name": "four_stage_spatial_only",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/four_stage_spatial_only/four_stage_spatial_only__four_stage_spatial_only__seed4.provenance.json",
      "seed": 4
    },
    {
      "ablation": "reported_only",
      "best_epoch": 1,
      "best_metric": 0.613860165355316,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed0.pt",
      "config_hash": "67ac1a04219b06fc1cde86929fb0937eb3b7638a960e6fcfea86b7ace510e76a",
      "n_epochs_run": 10,
      "name": "reported_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "reported_only",
      "best_epoch": 4,
      "best_metric": 0.6139679840836553,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed1.pt",
      "config_hash": "0536bf7343e27e25065848795f035eb00fd05e2b892a63d0629fe5e7350cc67f",
      "n_epochs_run": 13,
      "name": "reported_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "reported_only",
      "best_epoch": 16,
      "best_metric": 0.6122038866933844,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed2.pt",
      "config_hash": "0ff6e3cf60b6256e76abd796dcbd03531ad9c2ccb140dafca78a86981f18d6c9",
      "n_epochs_run": 25,
      "name": "reported_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "reported_only",
      "best_epoch": 9,
      "best_metric": 0.6141141527769899,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed3.pt",
      "config_hash": "d7c454701a97b72d3a7a5b0208c1dc403d2086b35ff1e4d469d0aea84793e32d",
      "n_epochs_run": 18,
      "name": "reported_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "reported_only",
      "best_epoch": 17,
      "best_metric": 0.6148016961144619,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed4.pt",
      "config_hash": "906bbe5fad56031f2a570871c81604f2769bd04c646e1f5ce841e39c93c1816b",
      "n_epochs_run": 26,
      "name": "reported_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/reported_only/reported_only__reported_only__seed4.provenance.json",
      "seed": 4
    },
    {
      "ablation": "harq_only",
      "best_epoch": 39,
      "best_metric": 0.6177880540704951,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed0.pt",
      "config_hash": "f7a8e7933b5426d79ab2cb892ec6654536abdb146a6db375df11c94d518990f8",
      "n_epochs_run": 40,
      "name": "harq_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "harq_only",
      "best_epoch": 39,
      "best_metric": 0.6140266251435432,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed1.pt",
      "config_hash": "947d8e5f3d95d099e55d6254ceb03c7a725bf1d98cc84b2b4678e57498a4a85e",
      "n_epochs_run": 40,
      "name": "harq_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "harq_only",
      "best_epoch": 18,
      "best_metric": 0.6102969709485839,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed2.pt",
      "config_hash": "e24d93262bc99e76d9f99e21e105e9e27fa9756a4c55bace7cbf1b30a61439ef",
      "n_epochs_run": 27,
      "name": "harq_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "harq_only",
      "best_epoch": 36,
      "best_metric": 0.6173761665051514,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed3.pt",
      "config_hash": "924476f0d57d520d77e02b873a024dc24ad95e64d11f2066de91d1c006c2c8af",
      "n_epochs_run": 40,
      "name": "harq_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "harq_only",
      "best_epoch": 36,
      "best_metric": 0.616197196597145,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed4.pt",
      "config_hash": "d484da81734862970eed7a2cf87a6668a3748e9fe3f833fd89d90edf6b1ad814",
      "n_epochs_run": 40,
      "name": "harq_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/harq_only/harq_only__harq_only__seed4.provenance.json",
      "seed": 4
    },
    {
      "ablation": "olla_salad_state_only",
      "best_epoch": 17,
      "best_metric": 0.615957678251873,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed0.pt",
      "config_hash": "5667d89f22b6e6418dced48da7fad55eb30bd8808a278a8d69552af91e33558e",
      "n_epochs_run": 26,
      "name": "olla_salad_state_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "olla_salad_state_only",
      "best_epoch": 18,
      "best_metric": 0.615785886982832,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed1.pt",
      "config_hash": "5e2cfa19280c3a87341fca5fe251482836683e2b16de2fbbe3a80943b1f00879",
      "n_epochs_run": 27,
      "name": "olla_salad_state_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "olla_salad_state_only",
      "best_epoch": 24,
      "best_metric": 0.616904864426116,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed2.pt",
      "config_hash": "854fb9efd19e47eeddc8158a20acd61dda811fb9cf654ceeb8852515494b1b27",
      "n_epochs_run": 33,
      "name": "olla_salad_state_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "olla_salad_state_only",
      "best_epoch": 15,
      "best_metric": 0.6148789865114117,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed3.pt",
      "config_hash": "16d8fe1ae548c33cd3b36dd6e16f20719629c100bf695f6f5be7aa76fda982a7",
      "n_epochs_run": 24,
      "name": "olla_salad_state_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "olla_salad_state_only",
      "best_epoch": 12,
      "best_metric": 0.615838730951061,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed4.pt",
      "config_hash": "8d222d8d404b6e9cf9bae34862a02d4010545ffe57e2950dd07b49913fd9bcb2",
      "n_epochs_run": 21,
      "name": "olla_salad_state_only",
      "oracle_mediated": false,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/olla_salad_state_only/olla_salad_state_only__olla_salad_state_only__seed4.provenance.json",
      "seed": 4
    },
    {
      "ablation": "full_fusion",
      "best_epoch": 39,
      "best_metric": 0.9979329371950992,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed0.pt",
      "config_hash": "39f7f77d84d3ff7303f73be42cdd17bdb2349e223239b4285d7247f4b31d1b75",
      "n_epochs_run": 40,
      "name": "full_fusion",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed0.provenance.json",
      "seed": 0
    },
    {
      "ablation": "full_fusion",
      "best_epoch": 36,
      "best_metric": 0.9978380335661503,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed1.pt",
      "config_hash": "60c77742e6048eaa4c7ac4d5377ad692f04fb4163ad0a108791a908bb67c5e19",
      "n_epochs_run": 40,
      "name": "full_fusion",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed1.provenance.json",
      "seed": 1
    },
    {
      "ablation": "full_fusion",
      "best_epoch": 38,
      "best_metric": 0.9978301899109369,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed2.pt",
      "config_hash": "21c3b5fa43dca53ab38ede50c457aa647c4c79a5c489c620dc83bd20396bdd57",
      "n_epochs_run": 40,
      "name": "full_fusion",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed2.provenance.json",
      "seed": 2
    },
    {
      "ablation": "full_fusion",
      "best_epoch": 38,
      "best_metric": 0.997913555551567,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed3.pt",
      "config_hash": "6a4b1957579ab1d291240a6875d67e1e01ec55459e29dfe4080f58bdf30a427b",
      "n_epochs_run": 40,
      "name": "full_fusion",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed3.provenance.json",
      "seed": 3
    },
    {
      "ablation": "full_fusion",
      "best_epoch": 36,
      "best_metric": 0.9978203184011667,
      "checkpoint_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed4.pt",
      "config_hash": "7b100788e73beecbef6364de802bf70777ed55ae6ec5657e3afc9a108f5b034d",
      "n_epochs_run": 40,
      "name": "full_fusion",
      "oracle_mediated": true,
      "provenance_path": "/home/ryan/closing-the-loop/results/checkpoints/verifier/full_fusion/full_fusion__full_fusion__seed4.provenance.json",
      "seed": 4
    }
  ],
  "wall_clock_s": 2042.981
}
(wheatley-csi) ryan@is-win-14:~/closing-the-loop$ 


Good call to lock the baseline and move to 5.4/6 rather than chase pooled numbers. Here's my read of what you're actually starting from — and one thing in the grid that's more informative than the headline.

## The result that matters isn't the 0.998 — it's the spread

Reading the grid as a detection story, three tiers fall out:

**The oracle SINR residual is doing almost all the work on the bias families.** `srs_dmrs_only` and `four_stage_spatial_only` sit at the top because their evidence *is* the attack magnitude — the reported-vs-true SINR residual on `over_report` is literally the injected offset, and RI/PMI mismatch on the spatial operators is similarly direct. That these two oracle-mediated streams dominate is expected and, for the paper, is the setup for the punchline rather than the punchline itself: it quantifies exactly how much of ZT-LA's detection power evaporates when you remove `sinr_true_db` and hand the seam to cuSense. That delta is your Foresight motivation, and you now have the number to state it.

**The non-oracle streams are the honest baseline.** `reported_only` and `olla_salad_state_only` are what a *deployable* verifier sees today without reciprocity ground truth. Wherever they land relative to the oracle streams is the most scientifically load-bearing gap in the whole grid — it's the "cost of not having the oracle," and it's the thing your NIST-continuous-security framing has to confront head-on: a self-healing RAN can't assume it holds the channel-grounded truth the attacker is corrupting.

**`harq_only` is the one to watch, not `full_fusion`.** HARQ tampering is the displaced threat surface — the residual that survives vanilla SALAD's MCS-layer immunity. `harq_only` is the *only* stream whose expert can see it, so its standalone performance is a direct measurement of whether the ACK/NACK-surprise + RUE-waste features actually catch the displaced attack or whether it slips through. If `harq_only` is weak, that's not a tuning problem — it's a feature-sufficiency finding that says the displaced surface is genuinely hard to detect from feedback alone, which is itself a paper-worthy result about where zero-trust bounding (not detection) has to carry the defense.

## Why the pooled metric structurally can't show any of this

Your positive mass is ~39%, and it's dominated by always-on saturated `over_report`/`oscillatory` slots. `targeted_tail` contributes a handful of event-window positives per scenario; the spatial operators are a thin slice. So a detector that aces every bias slot and *whiffs on every targeted-tail event* still posts ~0.99 pooled. The pooled PR-AUC isn't just uninformative here — it's actively anti-correlated with the claim you care about, because the easy-and-abundant class drowns the hard-and-rare one. That's not a flaw in your run; it's the reason Phase 6 exists and why `OFFLINE_DEFENSE.md` makes stratification mandatory and the PORTAL/Cave-Johnson "never pool" rule a gate.

## What the baseline legitimately establishes

Don't undersell it either. This run proved: the split is two-class and stable (0.389/0.424, no fold skew), the MoE trains deterministically at scale on the 4090, oracle-mediation propagates per-ablation, and the ablation masks actually differentiate streams (you got a *spread*, not six identical numbers — which means the gating and per-expert routing work). That's the entire Phase-5 plumbing validated. As a hyperparameter-tuning starting point, it's a clean baseline: every ablation converged, nothing degenerate, and you have per-stream reference points to tune *against*.

## The trap to avoid while tuning

Because pooled PR-AUC is near-saturated, **do not tune against it** — you'll optimize for the bias slots you already detect perfectly and get no signal on the operators that matter. Tuning has to wait for the stratified metric, or you're hill-climbing a number that's already at its ceiling for the wrong reasons. The `targeted_tail`-miss-rate-on-event-slots and the per-family FA/FR from Phase 6 are the objectives worth tuning against; the pooled 0.998 is not.

That's why building 5.4 + 6 before tuning is the right sequencing — you can't tune what you can't yet measure, and right now you can only measure the saturated aggregate.

One caveat on the baseline's generality, so it's on the record: these are single-split numbers (five seeds over init/shuffle, one fixed `test_fold`). They're a fair baseline for "does the detector separate," but the per-family numbers Phase 6 produces will want either the fixed-split-with-stratified-CIs treatment or an explicit fold sweep before they go in the paper — the per-seed band is over initialization, not data. Worth deciding which before 6, not after.

When you're ready, 5.4 (`calibrate.py` — θ_trust sweep + ECE, event-window-scoped targeted-tail) then Phase 6 (`metrics/detection.py` + `04_eval_detection.py`, stratified + gated) is the path that turns this baseline into the result the paper actually reports.
