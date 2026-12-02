"""P6. PAPER 1 (domain adaptation) — CORAL alignment of each unlabeled probe session

Stage P6 of the ORACLE authentication pipeline (stage 25 of 82 in run order).
Source: notebook cell(s) 35. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P6. PAPER 1 (domain adaptation) — CORAL alignment of each unlabeled probe session =====================
# TRANSDUCTIVE: all recordings captured at one place (one distance, both runs, all radios, labels NOT used) are aligned to the
# enrollment distribution (mean and covariance, CORAL; Sun et al. 2016) before the same LDA. The 38 ft validation session is
# aligned the same way, so thresholds are set consistently. Requires traffic from several devices at the new place ->
# report as a separate scenario. (Our earlier R2 "session re-centering" aligned only the mean.) S3 / S3b only.
run_method(dict(name="P6 CORAL session alignment (transductive)", adapt="coral"), scens=("S3", "S3b"))
run_method(dict(name="P6b CORAL + aPAC (transductive)", adapt="coral", fit_transform=fit_apac), scens=("S3", "S3b"))
print("\n=== P6 vs BASELINE at the SAME validation GAR ===")
print(compare([BASE["name"], "P6 CORAL session alignment (transductive)", "P6b CORAL + aPAC (transductive)"]).to_string())
