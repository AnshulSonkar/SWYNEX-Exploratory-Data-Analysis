"""Exploratory Data Analysis on the cleaned Titanic dataset (output of Task 1)."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "axes.titleweight": "bold", "axes.titlesize": 12})
df = pd.read_csv("data/titanic_cleaned.csv")
out = []
def say(msg=""): out.append(str(msg)); print(msg)
def pct(ax, fmt="{:.0f}%"):
    for p in ax.patches:
        h = p.get_height()
        if h > 0: ax.annotate(fmt.format(h), (p.get_x()+p.get_width()/2, h), ha="center", va="bottom", fontsize=9)

# ---------- 1. OVERVIEW ----------
say(f"Shape: {df.shape} | Overall survival rate: {df.Survived.mean():.1%}")
say("\nSummary statistics:\n" + df[["Age","Fare","SibSp","Parch","Family_Size"]].describe().round(2).to_string())
say(f"\nSkewness -> Fare: {df.Fare.skew():.2f}, Age: {df.Age.skew():.2f}")

# Age analysis uses OBSERVED ages only (imputed ages would distort results)
obs = df[~df.Age_was_missing].copy()
obs["AgeBand"] = pd.cut(obs.Age, [0,12,18,35,60,100], labels=["0-12","13-18","19-35","36-60","60+"])
df["FamilyGroup"] = pd.cut(df.Family_Size, [0,1,4,20], labels=["Alone","2-4 members","5+ members"])

# ---------- 2. SURVIVAL BY GROUP ----------
tables = {}
for name, frame, col in [("Sex", df, "Sex"), ("Class", df, "Pclass"), ("AgeBand", obs, "AgeBand"),
                         ("Family", df, "FamilyGroup"), ("Port", df, "Embarked"), ("Title", df, "Title")]:
    t = frame.groupby(col, observed=True).Survived.agg(rate="mean", n="count"); tables[name] = t
    say(f"\nSurvival by {name}:\n" + (t.assign(rate=(t.rate*100).round(1))).to_string())
cs = df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean")
say("\nSurvival by Class x Sex:\n" + (cs*100).round(1).to_string())
df["CabinKnown"] = df.Cabin != "Unknown"
say("\nSurvival by cabin recorded:\n" + (df.groupby("CabinKnown").Survived.mean()*100).round(1).to_string())
say("\nClass mix by port (%):\n" + (pd.crosstab(df.Embarked, df.Pclass, normalize="index")*100).round(1).to_string())
say("\nMedian fare by class:\n" + df.groupby("Pclass").Fare.median().round(2).to_string())
say("\nMean observed age by class:\n" + obs.groupby("Pclass").Age.mean().round(1).to_string())

# ---------- 3. ANOMALIES ----------
q1, q3 = df.Fare.quantile([.25, .75]); upper = q3 + 1.5*(q3-q1)
say(f"\nFare outliers (IQR rule, > {upper:.2f}): {(df.Fare > upper).sum()} passengers ({(df.Fare > upper).mean():.1%})")
say("Top fares:\n" + df.nlargest(4, "Fare")[["Name","Pclass","Fare","Survived"]].to_string(index=False))
big = df[df.Family_Size >= 8]
say(f"\nLargest families (size >= 8): survival = {big.Survived.mean():.0%} (n={len(big)})")
say(f"Survival where age was missing: {df[df.Age_was_missing].Survived.mean():.1%} vs observed: {obs.Survived.mean():.1%}")

# ---------- 4. CHARTS ----------
# 01 Sex & class
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
s = (tables["Sex"].rate*100).reset_index(); sns.barplot(data=s, x="Sex", y="rate", ax=ax[0]); pct(ax[0])
ax[0].set(title="Survival rate by sex", ylabel="Survival rate (%)", ylim=(0, 90))
c = (tables["Class"].rate*100).reset_index(); sns.barplot(data=c, x="Pclass", y="rate", ax=ax[1]); pct(ax[1])
ax[1].set(title="Survival rate by passenger class", xlabel="Class", ylabel="", ylim=(0, 90))
plt.tight_layout(); plt.savefig("charts/01_survival_by_sex_and_class.png"); plt.close()

# 02 Class x Sex heatmap
plt.figure(figsize=(5.5, 4)); sns.heatmap(cs*100, annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100, cbar_kws={"label": "Survival %"})
plt.title("Survival % by class and sex"); plt.xlabel(""); plt.ylabel("Class")
plt.tight_layout(); plt.savefig("charts/02_class_sex_heatmap.png"); plt.close()

# 03 Age
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.histplot(data=obs, x="Age", hue=obs.Survived.map({0: "Died", 1: "Survived"}), bins=25, multiple="stack", ax=ax[0])
ax[0].set(title="Age distribution (observed ages only)", ylabel="Passengers")
a = (tables["AgeBand"].rate*100).reset_index(); sns.barplot(data=a, x="AgeBand", y="rate", ax=ax[1], color="#4c72b0"); pct(ax[1])
ax[1].set(title="Survival rate by age band", xlabel="Age band (years)", ylabel="", ylim=(0, 80))
plt.tight_layout(); plt.savefig("charts/03_age_analysis.png"); plt.close()

# 04 Family
plt.figure(figsize=(6, 4)); f = (tables["Family"].rate*100).reset_index()
ax = sns.barplot(data=f, x="FamilyGroup", y="rate", color="#55a868"); pct(ax)
ax.set(title="Survival rate by family size", xlabel="", ylabel="Survival rate (%)", ylim=(0, 80))
plt.tight_layout(); plt.savefig("charts/04_family_size.png"); plt.close()

# 05 Fare
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.histplot(df.Fare, bins=40, ax=ax[0])
ax[0].axvline(df.Fare.median(), color="red", ls="--", label=f"Median {df.Fare.median():.1f}")
ax[0].axvline(df.Fare.mean(), color="orange", ls="--", label=f"Mean {df.Fare.mean():.1f}"); ax[0].legend()
ax[0].set(title="Fare distribution (right-skewed)", xlabel="Fare")
sns.boxplot(data=df, x="Pclass", y="Fare", ax=ax[1]); ax[1].set_yscale("log")
ax[1].set(title="Fare by class (log scale), outliers visible", xlabel="Class", ylabel="Fare (log)")
plt.tight_layout(); plt.savefig("charts/05_fare_distribution.png"); plt.close()

# 06 Port & class mix
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
p = (tables["Port"].rate*100).reset_index(); sns.barplot(data=p, x="Embarked", y="rate", ax=ax[0]); pct(ax[0])
ax[0].set(title="Survival rate by port of embarkation", xlabel="", ylabel="Survival rate (%)", ylim=(0, 80))
(pd.crosstab(df.Embarked, df.Pclass, normalize="index")*100).plot(kind="bar", stacked=True, ax=ax[1], rot=0)
ax[1].set(title="Class mix by port (helps explain the gap)", xlabel="", ylabel="% of passengers"); ax[1].legend(title="Class")
plt.tight_layout(); plt.savefig("charts/06_port_vs_class.png"); plt.close()

# 07 Correlation
num = df[["Survived", "Pclass", "Age", "Fare", "SibSp", "Parch", "Family_Size"]]
plt.figure(figsize=(6.5, 5)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig("charts/07_correlation_heatmap.png"); plt.close()
say("\nCorrelation with Survived:\n" + num.corr().Survived.round(3).to_string())

open("eda_summary.txt", "w").write("\n".join(out)); say("\nCharts saved to charts/")
