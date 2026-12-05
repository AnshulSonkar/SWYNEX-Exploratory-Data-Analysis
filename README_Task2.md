# SWYNEX-Exploratory-Data-Analysis

### Task 2: Exploratory Data Analysis (EDA) on the Titanic Passenger Dataset

Exploratory analysis of the cleaned Titanic dataset from Task 1. It computes key statistics, finds trends, patterns and anomalies, and explains seven insights with charts.

**Related repository:** [SWYNEX-Data-Cleaning-Preparation (Task 1)](https://github.com/AnshulSonkar/SWYNEX-Data-Cleaning-Preparation)

---

## 1. Objective
Use the cleaned dataset from Task 1 to:
- calculate important descriptive statistics
- identify trends, patterns and anomalies
- present findings in charts and explain at least five useful insights

## 2. Dataset
| Item | Detail |
|---|---|
| Source | Public Titanic passenger list ([datasciencedojo/datasets](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)), cleaned in Task 1 |
| Size | 891 passengers, 20 columns |
| Target variable | `Survived` (0 = died, 1 = survived) |
| Cleaning flags reused | `Age_was_missing`, `Fare_was_missing`, `Age_is_estimated` |

Columns: `PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked, Survived_label, Title, Deck, Multiple_Cabins, Age_is_estimated, Family_Size, Age_was_missing, Fare_was_missing`

## 3. Tools Used
| Tool | Version tested | Purpose |
|---|---|---|
| Python | 3.12 | Main language |
| pandas | 3.0.6 | Loading, grouping, summary statistics |
| NumPy | 2.5.4 | Numerical operations |
| matplotlib | 3.11.2 | Chart creation and saving |
| seaborn | 0.13.2 | Statistical charts (bar plots, heatmaps, box plots) |
| Git / GitHub | n/a | Version control and hosting |

Other versions of these libraries should also work.

## 4. Repository Structure
```
SWYNEX-Exploratory-Data-Analysis/
├── README.md                              Project documentation (this file)
├── requirements.txt                       Python libraries needed
├── eda_summary.txt                        Every statistic printed by the script
├── data/
│   └── titanic_cleaned.csv                Cleaned dataset from Task 1 (891 rows, 20 columns)
├── src/
│   └── eda_titanic.py                     Analysis and chart-generation script
└── charts/
    ├── 01_survival_by_sex_and_class.png   Survival by sex and by class
    ├── 02_class_sex_heatmap.png           Survival % for class x sex
    ├── 03_age_analysis.png                Age distribution and survival by age band
    ├── 04_family_size.png                 Survival by family size
    ├── 05_fare_distribution.png           Fare histogram and fare by class
    ├── 06_port_vs_class.png               Survival by port and class mix per port
    └── 07_correlation_heatmap.png         Correlation matrix
```

## 5. How to Run
```bash
pip install -r requirements.txt
python src/eda_titanic.py
```
Run it from the repository root. The script prints all statistics, saves them to `eda_summary.txt`, and regenerates the seven charts in `charts/`.

## 6. Methodology
1. **Overview:** shape, summary statistics (mean, median, std, quartiles) and skewness.
2. **Group analysis:** survival rate by sex, class, age band, family size, port, title and cabin status.
3. **Combined analysis:** class x sex cross-tabulation and class mix by port, to separate overlapping effects.
4. **Anomaly detection:** IQR outlier rule for fares, plus checks on small groups and missing-data patterns.
5. **Correlation:** correlation matrix of numeric variables with survival.

**Important choice:** age analysis uses only the **714 observed ages**. The 177 values imputed in Task 1 are excluded, so estimates don't distort the age findings.

## 7. Key Statistics
| Metric | Value |
|---|---|
| Passengers | 891 |
| Overall survival rate | 38.4% |
| Age: mean / median / range | 29.1 / 26 / 0.4 to 80 |
| Fare: mean / median / max | 32.69 / 14.50 / 512.33 |
| Fare skewness | 4.79 (strongly right-skewed) |
| Average family size | 1.9 (about 60% travelled alone) |

Correlation with survival: Pclass **-0.34**, Fare **+0.25**, Age -0.06, Family size +0.02.

## 8. Insights

### Insight 1: Sex was the strongest survival factor
Women survived at **74.2%** versus **18.9%** for men, a 55-point gap. Titles agree: Mrs 79.7%, Miss 70.3%, Mr 15.8%.

![Survival by sex and class](charts/01_survival_by_sex_and_class.png)

### Insight 2: Class mattered, and combined with sex it was decisive
Survival fell from **63.0%** (1st class) to **47.3%** (2nd) to **24.2%** (3rd). Combined: **96.8%** of 1st-class women survived, against **13.5%** of 3rd-class men. Even 3rd-class women (50.0%) beat 1st-class men (36.9%), so sex outweighed class.

![Class and sex heatmap](charts/02_class_sex_heatmap.png)

### Insight 3: Children had the best odds, older passengers the worst
Children aged 0 to 12 survived at **58%**; those over 60 at **23%** (small group, n=22). Ages 19 to 60 sit close to the average, at 38 to 40%.

![Age analysis](charts/03_age_analysis.png)

### Insight 4: Small groups helped; solo and very large families did not
Groups of 2 to 4 survived at **57.9%**, solo travellers at **30.4%**, groups of 5 or more at **16.1%**.

![Family size](charts/04_family_size.png)

### Insight 5: Fares are heavily skewed, and fare mostly reflects class
The mean fare (32.69) is more than double the median (14.50). Median fares by class are 61.98, 15.02 and 8.05. Fare correlates with survival (+0.25), but much of that is the class effect.

![Fare distribution](charts/05_fare_distribution.png)

### Insight 6: The port gap is largely a class-mix effect
Cherbourg passengers survived at **55.4%** versus **33.9%** at Southampton, but 50.6% of Cherbourg passengers were 1st class (Southampton: 20.0%). Queenstown was 93.5% 3rd class.

![Port vs class](charts/06_port_vs_class.png)

### Insight 7: A recorded cabin goes with higher survival, but this is partly a data artefact
Passengers with a known cabin survived at **66.7%** versus **30.0%** without. Cabins were mostly recorded for 1st-class passengers, so this should not be read as cabins saving lives.

### Correlation overview
![Correlation heatmap](charts/07_correlation_heatmap.png)

## 9. Anomalies and Data-Quality Observations
- **Fare outliers:** 116 passengers (13.0%) are above the IQR upper fence of 66.32. Three 1st-class passengers share an identical top fare of **512.33**, far above the next highest (263.00).
- **Missingness is not random:** passengers with missing ages survived at **29.4%** versus **40.6%** for those with known ages.
- **Very large families** (8 or more members, n=13) all died, but the sample is small.
- **Tiny categories** (Deck T n=1, Deck G n=4) should not be over-interpreted.

## 10. Conclusions
Survival depended mostly on **sex, passenger class and age**, with family size adding a secondary effect. Several variables (class, fare, port, cabin) overlap, so a feature that looks important alone may simply be standing in for class.

## 11. Limitations
- Descriptive analysis only; correlation does not imply causation.
- Imputed ages and fares come from Task 1 and are estimates (flagged in the data).
- Some groups are small, so their percentages are unstable.

## Author
**Anshul Sonkar** · Task 2 of the SWYNEX program
