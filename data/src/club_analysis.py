"""
================================================================================
CASE STUDY ANALYSIS — Student Participation in Three Campus Clubs
Course : Computational Thinking and Problem Solving (26CSE102)
Author : K. Navya Sree (264G133100)
Repo   : https://github.com/navyabhanu100-art/club-participation-case-study
================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # headless-safe for CI / GitHub Actions
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, pearsonr

# ------------------------------------------------------------------ #
# 0. Paths & style
# ------------------------------------------------------------------ #
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "club_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CLUB_COLORS = {
    "Toastmasters":     "#E07B39",
    "Coding Club":      "#2E5EAA",
    "Photography Club": "#4C9F70",
}

# ------------------------------------------------------------------ #
# 1. Load data
# ------------------------------------------------------------------ #
df = pd.read_csv(DATA_PATH)

df["Other_Motivation_pct"] = (
    100 - df["Certificate_Motivation_pct"] - df["Skill_Interest_pct"]
)

# ------------------------------------------------------------------ #
# 2. Derived metrics + EQI
# ------------------------------------------------------------------ #
df["Retention_pct"] = (df["Members_Sem2"] / df["Members_Sem1"] * 100).round(1)
df["Attrition"]     = df["Members_Sem1"] - df["Members_Sem2"]

df["EQI_raw"] = (
      0.30 * df["Skill_Interest_pct"]
    + 0.25 * df["Skill_Improvement_pct"]
    + 0.25 * (df["Satisfaction_10"] * 10)
    + 0.20 * df["Retention_pct"]
    - 0.30 * df["Certificate_Motivation_pct"]
)
df["EQI"] = (
    (df["EQI_raw"] - df["EQI_raw"].min())
    / (df["EQI_raw"].max() - df["EQI_raw"].min()) * 100
).round(1)

df["Engagement_Rank"] = df["EQI"].rank(ascending=False).astype(int)
df["Headcount_Rank"]  = df["Members_Sem1"].rank(ascending=False).astype(int)
df = df.sort_values("Engagement_Rank").reset_index(drop=True)

print("=" * 70)
print("DERIVED METRICS")
print("=" * 70)
print(df[["Club", "Retention_pct", "EQI",
          "Headcount_Rank", "Engagement_Rank"]].to_string(index=False))

# ------------------------------------------------------------------ #
# 3. Statistical tests
# ------------------------------------------------------------------ #
motivation_groups = []
for _, row in df.iterrows():
    retained = round(row["Members_Sem2"] * row["Certificate_Motivation_pct"] / 100)
    dropped  = round((row["Members_Sem1"] - row["Members_Sem2"])
                     * row["Certificate_Motivation_pct"] / 100)
    motivation_groups.append([retained, dropped])

chi2, p, dof, _ = chi2_contingency(np.array(motivation_groups).T)
print("\n" + "=" * 70)
print("CHI-SQUARE TEST — Certificate-motivated retention vs club")
print("=" * 70)
print(f"chi2 = {chi2:.3f}, dof = {dof}, p = {p:.4f}")
print("Result:", "SIGNIFICANT" if p < 0.05 else "NOT significant (small n)")

r, p_r = pearsonr(df["Certificate_Motivation_pct"], df["Skill_Improvement_pct"])
print(f"\nPearson r (Certificate % vs Skill Growth %) = {r:.3f}  (p = {p_r:.4f})")

# ------------------------------------------------------------------ #
# 4. Figures
# ------------------------------------------------------------------ #

# Figure 1 — Retention
fig1, ax1 = plt.subplots(figsize=(7, 4.2))
bars = ax1.bar(df["Club"], df["Retention_pct"],
               color=[CLUB_COLORS[c] for c in df["Club"]], width=0.55)
for b, v in zip(bars, df["Retention_pct"]):
    ax1.text(b.get_x() + b.get_width()/2, v + 1, f"{v}%",
             ha="center", fontsize=10, fontweight="bold")
ax1.set_ylabel("Retention (%)")
ax1.set_title("Figure 1 — Semester 1 → Semester 2 Retention by Club")
ax1.set_ylim(0, 105)
ax1.axhline(df["Retention_pct"].mean(), ls="--", lw=1, color="gray",
            label=f"Mean = {df['Retention_pct'].mean():.1f}%")
ax1.legend(frameon=False)
fig1.tight_layout()
fig1.savefig(f"{OUTPUT_DIR}/fig1_retention.png", bbox_inches="tight")
plt.close(fig1)

# Figure 2 — Motivation split
fig2, ax2 = plt.subplots(figsize=(7, 4.2))
bottom = np.zeros(len(df))
for col, label, color in [
    ("Skill_Interest_pct",         "Genuine skill interest", "#2E5EAA"),
    ("Certificate_Motivation_pct", "Certificate / credit",   "#E07B39"),
    ("Other_Motivation_pct",       "Peer pressure / resume", "#B0B0B0"),
]:
    ax2.bar(df["Club"], df[col], bottom=bottom, label=label,
            color=color, width=0.55)
    for i, v in enumerate(df[col]):
        if v >= 8:
            ax2.text(i, bottom[i] + v/2, f"{v}%", ha="center",
                     va="center", color="white",
                     fontsize=9, fontweight="bold")
    bottom += df[col].values
ax2.set_ylabel("Share of members (%)")
ax2.set_title("Figure 2 — Primary Motivation for Joining (n = 120)")
ax2.set_ylim(0, 105)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
           ncol=3, frameon=False, fontsize=8)
fig2.tight_layout()
fig2.savefig(f"{OUTPUT_DIR}/fig2_motivation.png", bbox_inches="tight")
plt.close(fig2)

# Figure 3 — Rank shift
fig3, ax3 = plt.subplots(figsize=(7, 4.2))
x, w = np.arange(len(df)), 0.35
ax3.bar(x - w/2, df["Headcount_Rank"], w,
        label="Headcount rank", color="#9AA5B1")
ax3.bar(x + w/2, df["Engagement_Rank"], w,
        label="Engagement rank",
        color=[CLUB_COLORS[c] for c in df["Club"]])
ax3.set_xticks(x)
ax3.set_xticklabels(df["Club"])
ax3.set_yticks([1, 2, 3])
ax3.invert_yaxis()
ax3.set_ylabel("Rank (1 = best)")
ax3.set_title("Figure 3 — Headcount Rank vs Engagement Quality Rank")
ax3.legend(frameon=False, loc="lower right")
fig3.tight_layout()
fig3.savefig(f"{OUTPUT_DIR}/fig3_rank_shift.png", bbox_inches="tight")
plt.close(fig3)

# Figure 4 — Skill vs satisfaction
fig4, ax4 = plt.subplots(figsize=(6, 4.2))
for _, row in df.iterrows():
    ax4.scatter(row["Skill_Improvement_pct"], row["Satisfaction_10"],
                s=180, color=CLUB_COLORS[row["Club"]],
                edgecolor="black", zorder=3)
    ax4.annotate(row["Club"],
                 (row["Skill_Improvement_pct"], row["Satisfaction_10"]),
                 textcoords="offset points", xytext=(8, 6), fontsize=9)
ax4.set_xlabel("Skill self-rating improvement (%)")
ax4.set_ylabel("Student satisfaction (/10)")
ax4.set_title("Figure 4 — Skill Growth vs Satisfaction")
ax4.grid(alpha=0.3)
fig4.tight_layout()
fig4.savefig(f"{OUTPUT_DIR}/fig4_skill_vs_satisfaction.png", bbox_inches="tight")
plt.close(fig4)

# ------------------------------------------------------------------ #
# 5. Export report tables
# ------------------------------------------------------------------ #
report_table = df[[
    "Club", "Members_Sem1", "Members_Sem2", "Retention_pct",
    "Certificate_Motivation_pct", "Skill_Interest_pct",
    "Skill_Improvement_pct", "Satisfaction_10", "EQI",
    "Headcount_Rank", "Engagement_Rank"
]].rename(columns={
    "Members_Sem1": "Active (Sem 1)",
    "Members_Sem2": "Active (Sem 2)",
    "Retention_pct": "Retention %",
    "Certificate_Motivation_pct": "Certificate-driven %",
    "Skill_Interest_pct": "Genuine interest %",
    "Skill_Improvement_pct": "Skill growth %",
    "Satisfaction_10": "Satisfaction /10",
    "EQI": "Engagement Quality Index",
    "Headcount_Rank": "Headcount rank",
    "Engagement_Rank": "Engagement rank",
})

report_table.to_csv(f"{OUTPUT_DIR}/summary_table.csv", index=False)

with pd.ExcelWriter(f"{OUTPUT_DIR}/club_analysis.xlsx") as xl:
    df.to_excel(xl, sheet_name="Full Data", index=False)
    report_table.to_excel(xl, sheet_name="Report Table", index=False)

# ------------------------------------------------------------------ #
# 6. Console summary
# ------------------------------------------------------------------ #
print("\n" + "=" * 70)
print("FINAL RANKING BY ENGAGEMENT QUALITY")
print("=" * 70)
for _, row in df.iterrows():
    print(f"  #{row['Engagement_Rank']}  {row['Club']:<18} "
          f"EQI = {row['EQI']:5.1f}  |  Retention = {row['Retention_pct']:4.1f}%"
          f"  |  Headcount rank = {row['Headcount_Rank']}")
print("\nKey insight: Toastmasters leads on headcount but Coding Club leads")
print("on engagement quality — confirming the report's central thesis.")
print(f"\nAll outputs saved in {OUTPUT_DIR}/")
