python3 selftest_diagnostic.py

python3 phase4_rca_diagnostic.py \
    --manifest /home/ryan/closing-the-loop/dataset/wheatley_csi/manifests/v1/manifest.json \
    --results-dir /home/ryan/closing-the-loop/results/rq1 \
    --out phase4_rca_report.json

python3 phase4_fix_preview.py \
    --manifest /home/ryan/closing-the-loop/dataset/wheatley_csi/manifests/v1/manifest.json \
    --out phase4_fix_preview.json
