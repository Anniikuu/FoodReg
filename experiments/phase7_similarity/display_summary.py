import json

with open("experiments/phase7_similarity/independent_validation_report.json", "r", encoding="utf-8") as f:
    rep = json.load(f)

print("=" * 115)
print(f"{'Class':22s} | {'N':3s} | {'GenMean':7s} | {'GenMatch%':9s} | {'GenUnc%':7s} | {'GenMis%':7s} | {'ImpMean':7s} | {'FAR%':6s} | {'ImpUnc%':7s} | {'ImpMis%':7s}")
print("=" * 115)
for c, d in rep["per_class_breakdown"].items():
    print(
        f"{c:22s} | {d['query_count']:3d} | {d['genuine_mean']:7.4f} | "
        f"{d['genuine_match_pct']:8.2f}% | {d['genuine_uncertain_pct']:6.2f}% | {d['genuine_mismatch_pct']:6.2f}% | "
        f"{d['impostor_mean']:7.4f} | {d['impostor_match_pct']:5.2f}% | {d['impostor_uncertain_pct']:6.2f}% | {d['impostor_mismatch_pct']:6.2f}%"
    )
print("=" * 115)

print("\n--- TOP CONFUSED PAIRS ABOVE TAU_MISMATCH (0.47) ---")
for p in rep["ambiguity_analysis"]["top_confused_pairs_above_mismatch"]:
    print(f"True: {p['true_class']:20s} -> Claimed: {p['claimed_class']:20s} (Count: {p['count']})")

print("\n--- FALSE REJECTION DETAILS (Genuine < 0.47) ---")
print(f"Total false rejections: {rep['ambiguity_analysis']['total_false_rejections']} / {rep['metadata']['genuine_pair_evaluations']} ({rep['frozen_threshold_evaluation']['summary_metrics']['effective_frr_percent']}%)")
fr_by_class = {}
for fr in rep["ambiguity_analysis"]["all_false_rejections"]:
    fr_by_class[fr["true_class"]] = fr_by_class.get(fr["true_class"], 0) + 1
for c, cnt in sorted(fr_by_class.items(), key=lambda x: x[1], reverse=True):
    print(f"  {c:20s}: {cnt} images")

print("\n--- TOP FALSE ACCEPTS (Impostor >= 0.62) ---")
print(f"Total false accepts: {rep['ambiguity_analysis']['total_false_accepts']} / {rep['metadata']['impostor_pair_evaluations']} ({rep['frozen_threshold_evaluation']['summary_metrics']['effective_far_percent']}%)")
fa_by_pair = {}
for fa in rep["ambiguity_analysis"]["top_false_accept_examples"]:
    print(f"  True: {fa['true_class']:20s} Claimed: {fa['claimed_class']:20s} Sim: {fa['similarity']:.4f} Img: {fa['image_path']}")

print("\n--- THRESHOLD SENSITIVITY SWEEP (Evaluation Subset) ---")
for sw in rep["sensitivity_sweep"]:
    if round(sw["threshold"] * 100) % 2 == 0:
        print(f"  Tau={sw['threshold']:.2f} -> FAR: {sw['far_percent']:5.2f}% | FRR: {sw['frr_percent']:5.2f}%")

