import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Do private schools inflate grades?", layout="wide")
st.markdown("Deniz Tutar - 0515240049")

DATA_PATH = "data/udir_karakterer_vgs_2022_2026.csv"
SOURCE_URL = "https://www.udir.no/tall-og-forskning/statistikk/statistikk-videregaende-skole/karakterer-vgs/"
RANDOM_STATE = 1903
THRESHOLD = 0.5

TARGET = "grading"
CAT_FEATURES = ["ownership", "county", "subject", "school_year"]
NUM_FEATURES = ["n_standpunkt", "n_exam", "exam_share", "school_size"]
FEATURES = CAT_FEATURES + NUM_FEATURES

DESCRIPTIONS = {
    "ownership": "Public or private school",
    "county": "County (fylke) of the school",
    "subject": "One of 12 core subjects (maths, Norwegian, English)",
    "school_year": "School year, 2022-23 to 2025-26",
    "n_standpunkt": "Number of students with a teacher grade",
    "n_exam": "Number of students who took the written exam",
    "exam_share": "n_exam / n_standpunkt",
    "school_size": "Number of students graded in all 12 subjects at the school that year",
}

SUBJECTS = {
    "MAT1019": "Maths 1P", "MAT1021": "Maths 1T", "MAT1023": "Maths 2P", "MAT1151": "Maths 2P-Y",
    "NOR1267": "Norwegian main vg3 (SF)", "NOR1268": "Norwegian second vg3 (SF)",
    "NOR1270": "Norwegian main vg3 (PB)", "NOR1271": "Norwegian second vg3 (PB)",
    "NOR1262": "Norwegian vg2 (YF)", "ENG1007": "English vg1 (SF)", "ENG1009": "English vg1 (YF)",
}

BLUE, ORANGE = "#257de0", "#f47230"
CLASS_COLORS = {"Not lenient": BLUE, "Lenient": ORANGE}
CLASSES = ["Not lenient", "Lenient"]
sns.set_theme(style="whitegrid")


@st.cache_data
def load_raw():
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def to_number(column):
    column = column.str.replace(",", ".").str.replace(r"\s", "", regex=True)
    return pd.to_numeric(column, errors="coerce")


@st.cache_data
def clean_data(raw):
    df = raw.copy()
    for c in ["standpunkt_snitt", "standpunkt_antall", "skriftlig_snitt", "skriftlig_antall"]:
        df[c] = to_number(df[c])

    old = df["fylke"].str.contains("2020")
    df["fylke"] = df["fylke"].str.split(" - ").str[0]
    new_county = df[~old].groupby("skole")["fylke"].first()
    df.loc[old, "fylke"] = df.loc[old, "skole"].map(new_county)
    df = df[df["fylke"].notna() & (df["fylke"] != "Utlandet")]

    df["subject"] = df["fag_kode"].map(SUBJECTS)
    df.loc[df["fag_navn"].str.startswith("Matematikk 1P-Y"), "subject"] = "Maths 1P-Y"
    df = df[df["subject"].notna()]

    df = df.rename(columns={"fylke": "county", "skole": "school", "skoleaar": "school_year",
                            "standpunkt_snitt": "standpunkt_avg", "standpunkt_antall": "n_standpunkt",
                            "skriftlig_snitt": "exam_avg", "skriftlig_antall": "n_exam"})
    df["ownership"] = df["eierform"].map({"Offentlig": "Public", "Privat": "Private"})
    df["school_size"] = df.groupby(["skole_id", "school_year"])["n_standpunkt"].transform("sum")

    df = df.dropna(subset=["standpunkt_avg", "exam_avg"]).copy()
    df["gap"] = (df["standpunkt_avg"] - df["exam_avg"]).round(1)
    df[TARGET] = np.where(df["gap"] >= THRESHOLD, "Lenient", "Not lenient")
    df["exam_share"] = (df["n_exam"] / df["n_standpunkt"]).round(3)
    for c in ["n_standpunkt", "n_exam", "school_size"]:
        df[c] = df[c].astype(int)

    columns = ["school"] + FEATURES + ["standpunkt_avg", "exam_avg", "gap", TARGET]
    return df[columns].reset_index(drop=True)


def make_pipeline(cat_cols, num_cols):
    preprocess = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=RANDOM_STATE)
    return Pipeline([("preprocess", preprocess), ("classifier", forest)])


@st.cache_resource
def train_model(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.3, random_state=RANDOM_STATE, stratify=data[TARGET])
    model = make_pipeline(CAT_FEATURES, NUM_FEATURES)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


@st.cache_resource
def accuracy_with(features):
    features = list(features)
    m = make_pipeline([f for f in CAT_FEATURES if f in features], [f for f in NUM_FEATURES if f in features])
    m.fit(X_train[features], y_train)
    return accuracy_score(y_test, m.predict(X_test[features]))


raw = load_raw()
data = clean_data(raw)
model, X_train, X_test, y_train, y_test, y_pred = train_model(data)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy

st.sidebar.header("Model performance")
st.sidebar.caption("Random Forest, measured on the test set (30 %)")
st.sidebar.metric("Accuracy", f"{accuracy:.1%}")
st.sidebar.metric("Error rate (1 - accuracy)", f"{error_rate:.1%}")
st.sidebar.caption("Data: Udir. Contains data under NLOD, made available at data.udir.no.")

st.title("Do private schools inflate grades?")
st.write("A classification app on grades from Norwegian upper secondary schools (2022-2026).")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["1 Data overview", "2 Visualization", "3 Pre-processing",
                                              "4 Feature importance", "5 Model", "6 Prediction"])

with tab1:
    st.header("Data overview")
    st.markdown(f"""
**Dataset:** Karakterer i videregående skole (grades in upper secondary school),
Utdanningsdirektoratet (Udir) – [{SOURCE_URL}]({SOURCE_URL}) – license NLOD.

**The problem.** In Norway, students get two grades in many subjects: a **standpunkt** grade from their
own teacher and a **written exam** grade from external examiners. If a school gives teacher grades that are
much higher than its exam results, its students get an unfair advantage when they apply to university.
Many people say that **private schools** do this.

**Why it matters today:** grades decide university admission, so grading must be fair.
**Who can use the classifier:** Udir and counties (to choose which schools to check), school leaders and parents.
""")
    st.info(f"**One row** = one school × one subject × one school year, with both a teacher-grade average "
            f"and a written-exam average.\n\n**Target `{TARGET}`:** *Lenient* if teacher average − exam "
            f"average ≥ {THRESHOLD}, otherwise *Not lenient*.\n\n**Predictive variables:** the 8 variables in "
            f"the table below. The two averages are **not** predictors, because the target is calculated from them.")
    st.dataframe(pd.DataFrame({"type": ["categorical"] * 4 + ["numeric"] * 4,
                               "meaning": [DESCRIPTIONS[f] for f in FEATURES]}, index=FEATURES))

    st.subheader("Data preview")
    st.dataframe(data.head(100), height=250)
    st.write(f"**Shape:** {data.shape[0]:,} rows × {data.shape[1]} columns")
    c1, c2 = st.columns([1, 2])
    c1.write("**Data types**")
    c1.dataframe(data.dtypes.astype(str).rename("type"))
    c2.write("**Summary (describe)**")
    c2.dataframe(data.describe().T.round(2))

    st.subheader("Class distribution of the target")
    c1, c2 = st.columns([1, 1])
    counts = data[TARGET].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE], width=0.5)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values])
    ax.set(title="Rows per class", ylabel="Rows", ylim=(0, counts.max() * 1.15))
    c1.pyplot(fig)
    c2.write(f"The two classes are almost the same size ({counts['Lenient'] / counts.sum():.0%} Lenient), "
             f"so the data is balanced and accuracy is a fair measure.")

with tab2:
    st.header("Data visualization")

    st.subheader("1. Histogram of the gap")
    c1, c2 = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(data["gap"], bins=np.arange(-1.65, 3.35, 0.1), color=BLUE, edgecolor="white")
    ax.axvline(THRESHOLD, color=ORANGE, lw=2, ls="--", label=f"threshold {THRESHOLD}")
    ax.set(title="Gap = teacher grade average − exam average", xlabel="Gap (grade points)", ylabel="Rows")
    ax.legend()
    c1.pyplot(fig)
    c2.write(f"The chart shows how big the gap between the teacher grade and the exam grade is. "
             f"The mean gap is {data['gap'].mean():+.2f}, and in {(data['gap'] > 0).mean():.0%} of the rows the "
             f"teacher grade is higher than the exam. The distribution is roughly symmetric with a small tail to the "
             f"right. Our threshold (dashed line) is close to the middle, so the two classes are balanced.")

    st.subheader("2. Box plot of the gap by subject and ownership")
    c1, c2 = st.columns([3, 2])
    order = data.groupby("subject")["gap"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=data, y="subject", x="gap", hue="ownership", order=order, hue_order=["Public", "Private"],
                palette=[BLUE, ORANGE], fliersize=2, ax=ax)
    ax.axvline(THRESHOLD, color="gray", ls="--")
    ax.set(title="Gap by subject", xlabel="Gap (grade points)", ylabel="")
    c1.pyplot(fig)
    gap_by_owner = data.groupby("ownership")["gap"].mean()
    c2.write(f"Each box shows the gap in one subject for public (blue) and private (orange) schools. "
             f"The gap is bigger in most maths subjects (median 0.6-0.9) than in English (0.2-0.4); "
             f"Maths 1P-Y is an exception (median 0.4). Inside a subject, private schools are not always "
             f"the same as public ones: their mean gap is higher in Norwegian main vg3 (PB) (+0.28) and "
             f"lower in Maths 1T (-0.25). These differences go in both directions, so the overall means are "
             f"almost equal (public {gap_by_owner['Public']:+.2f}, private {gap_by_owner['Private']:+.2f}). "
             f"Some private groups are small (e.g. 19 rows in Maths 1P-Y). "
             f"So we expect *subject* to be a strong predictor and *ownership* alone a weak one.")

    st.subheader("3. Box plot of a numeric predictor by class")
    c1, c2 = st.columns([3, 2])
    var = c1.selectbox("Choose a variable", NUM_FEATURES, index=3)
    fig, ax = plt.subplots(figsize=(7, 3))
    sns.boxplot(data=data, x=var, y=TARGET, order=CLASSES, hue=TARGET, palette=CLASS_COLORS,
                legend=False, fliersize=2, ax=ax)
    ax.set(title=f"{var} by class", ylabel="")
    c1.pyplot(fig)
    med = data.groupby(TARGET)[var].median()
    shape = ("right-skewed with some large outliers" if data[var].skew() > 1
             else "not strongly skewed, with a few outliers")
    c2.write(f"The chart compares *{var}* ({DESCRIPTIONS[var]}) in the two classes. "
             f"The medians are {med['Lenient']:.3g} (Lenient) and {med['Not lenient']:.3g} (Not lenient). "
             f"The boxes overlap a lot, so this variable alone cannot separate the classes well. "
             f"The values are {shape}; this is no problem for a Random Forest.")

with tab3:
    st.header("Data pre-processing")
    st.write("Our data needs two techniques: **(a) handling missing values** and **(b) encoding the categorical "
             "variables**. We also do **(c) a correlation analysis** and **(d) a scale check**.")

    st.subheader("a) Missing values")
    c1, c2 = st.columns(2)
    raw_cols = ["standpunkt_snitt", "standpunkt_antall", "skriftlig_snitt", "skriftlig_antall"]
    c1.write("**Before** – missing values in the raw file")
    c1.dataframe(pd.DataFrame({"hidden (*)": [(raw[c] == "*").sum() for c in raw_cols],
                               "empty": [(raw[c] == "").sum() for c in raw_cols]}, index=raw_cols))
    c1.write(f"**After** – rows: {len(raw):,} → {len(data):,}, missing values: {int(data.isna().sum().sum())}")
    c2.write("""
**Why:** Udir hides an average when the group is small (`*`), and many rows have no exam because only some
students are drawn for the exam each year.

**Method:** we **remove** rows without a teacher average or an exam average. We do **not** impute them,
because the target is calculated from these two averages – imputing would mean inventing the answer.
Removing rows learns nothing from the data, so it causes no data leakage.
""")

    st.subheader("b) One-hot encoding of the categorical variables")
    c1, c2 = st.columns(2)
    example = X_train[CAT_FEATURES].head(3)
    encoder = model.named_steps["preprocess"].named_transformers_["onehot"]
    encoded = pd.DataFrame(encoder.transform(example).toarray().astype(int),
                           columns=encoder.get_feature_names_out(), index=example.index)
    c1.write("**Before**")
    c1.dataframe(example)
    c1.write(f"**After** – {encoded.shape[1]} columns of 0/1 (first 8 shown)")
    c1.dataframe(encoded.iloc[:, :8])
    c2.write("""
**Why:** the model only accepts numbers, but ownership, county, subject and school year are text.
One-hot encoding makes one 0/1 column for each category. We do not use numbers like 1, 2, 3, because the
categories have no order.

**No leakage:** the encoder is inside the Pipeline, so it learns the categories from the **training set
only**. `handle_unknown="ignore"` handles new categories.
""")

    st.subheader("c) Correlation analysis")
    c1, c2 = st.columns(2)
    corr = data[NUM_FEATURES + ["gap"]].corr()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of the numeric variables")
    c1.pyplot(fig)
    c2.write(f"""
**Why:** to find numeric variables that are strongly related (redundant).

- The strongest pair is school_size and n_standpunkt (r = {corr.loc['school_size', 'n_standpunkt']:.2f}),
  then n_standpunkt and n_exam (r = {corr.loc['n_standpunkt', 'n_exam']:.2f}). These are only **moderate**
  correlations, so no variable is removed.
- All predictors have a **very weak** correlation with the gap (|r| ≤ {corr.loc[NUM_FEATURES, 'gap'].abs().max():.2f}).
  The size of a school does not explain lenient grading.

The heatmap uses the whole data. This is allowed because it is only exploration and does not change the data.
""")

    st.subheader("d) Scale check")
    c1, c2 = st.columns(2)
    c1.dataframe(data[NUM_FEATURES].describe().T[["min", "max", "mean"]].round(2))
    c2.write(f"""
The ranges are very different: exam_share is between 0 and about 1, school_size goes up to
{data['school_size'].max():,}.

**Decision: no normalization.** We use a **Random Forest**. It splits one variable at a time
("is school_size > 900?"), so the scale does not matter. kNN would need scaling, because it uses distances.
""")

with tab4:
    st.header("Feature importance & selection")
    st.write(f"Both techniques use the **training set only** ({len(X_train):,} rows).")

    st.subheader("a) Random Forest feature importance")
    names = model.named_steps["preprocess"].get_feature_names_out()
    values = model.named_steps["classifier"].feature_importances_
    importance = {f: values[[n.startswith(f"onehot__{f}_") or n == f"num__{f}" for n in names]].sum()
                  for f in FEATURES}
    imp = pd.Series(importance).sort_values(ascending=False).rename("importance")
    c1, c2 = st.columns(2)
    c1.dataframe(imp.round(3))
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    imp.sort_values().plot.barh(color=[ORANGE if f == "ownership" else BLUE for f in imp.sort_values().index], ax=ax)
    ax.set(title="Random Forest importance", xlabel="Importance")
    c2.pyplot(fig)
    st.write("**Why:** it works for numeric **and** categorical variables, and it comes from our own model.")

    st.subheader("b) Chi-squared test (categorical variables)")
    rows = []
    for f in CAT_FEATURES:
        chi2, p, dof, _ = chi2_contingency(pd.crosstab(X_train[f], y_train))
        rows.append({"feature": f, "chi2": chi2, "p_value": p})
    chi = pd.DataFrame(rows).sort_values("chi2", ascending=False).set_index("feature")
    c1, c2 = st.columns(2)
    c1.dataframe(chi.style.format({"chi2": "{:.1f}", "p_value": "{:.3g}"}))
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    chi["chi2"].sort_values().plot.barh(color=[ORANGE if f == "ownership" else BLUE
                                               for f in chi["chi2"].sort_values().index], ax=ax)
    ax.set(title="Chi-squared score", xlabel="chi2", ylabel="")
    c2.pyplot(fig)
    st.write("**Why:** the chi-squared test measures the relation between a categorical variable and the "
             "target. A small p-value (< 0.05) means a real relation.")

    st.subheader("Interpretation")
    st.write(f"""
Both techniques agree: **subject** is the most important variable and **ownership** is the least important.
Ownership has a very small chi-squared score and p = {chi.loc['ownership', 'p_value']:.2f} > 0.05, so there is
**no significant relation** between ownership and lenient grading. This matches the box plot in Tab 2:
the gap depends on the subject (much bigger in maths), not on who owns the school.
The Random Forest ranks the numeric size variables in the middle, but their correlation with the gap is weak (Tab 3).""")

    
    st.subheader("Answer to our question: in 2022-2026, private schools do **not** grade more leniently than public schools.")

    st.subheader("c) Feature selection (top-k features)")
    k = st.slider("Number of top features", 1, len(FEATURES), 3)
    top = list(imp.index[:k])
    acc_k = accuracy_with(tuple(top))
    c1, c2 = st.columns(2)
    c1.metric(f"Accuracy with top {k}", f"{acc_k:.1%}")
    c2.metric(f"Accuracy with all {len(FEATURES)}", f"{accuracy:.1%}")
    if acc_k < accuracy - 0.01:
        result = "With fewer features the accuracy is lower, so removing features does not help."
    else:
        result = f"The difference is small ({(acc_k - accuracy) * 100:+.1f} percentage points)."
    st.write(f"Features used: {', '.join(top)}. The model is trained again with only these features "
             f"(same training and test set). {result} The final model keeps **all 8 features**: we need "
             f"*ownership* in the model to answer our question, and choosing k by looking at the test accuracy "
             f"would make the result look better than it really is.")

    st.subheader("d) PCA")
    st.write("PCA is not used: we have only 4 numeric variables and they are not highly correlated (Tab 3).")

with tab5:
    st.header("Classification model")
    c1, c2 = st.columns([3, 2])
    c1.write(f"""
**Train / test split:** 70 % training ({len(X_train):,} rows), 30 % test ({len(X_test):,} rows),
`random_state={RANDOM_STATE}`, `stratify=y`.

**Normalization:** not needed (see the scale check in Tab 3).

**Algorithm: Random Forest**, because
- it works well with categorical variables after one-hot encoding,
- it does not need scaling,
- it shows which variables are important (Tab 4).

Settings: 200 trees, `min_samples_leaf=10` (so a tree does not learn single noisy rows).
""")
    c1.code("""model = Pipeline([
  ("preprocess", ColumnTransformer([
    ("onehot", OneHotEncoder(handle_unknown="ignore"),
     CAT_FEATURES),
    ("num", "passthrough", NUM_FEATURES)])),
  ("classifier", RandomForestClassifier(
    n_estimators=200, min_samples_leaf=10,
    random_state=1903))])
model.fit(X_train, y_train)   # training set only
y_pred = model.predict(X_test)""", language="python")
    c1.write("**No data leakage:** the encoder is inside the Pipeline, so it is fitted on the training set only. "
             "The same fitted pipeline is used for the test set and for the input in Tab 6.")

    c2.metric("Accuracy (test set)", f"{accuracy:.1%}")
    c2.metric("Error rate (1 - accuracy)", f"{error_rate:.1%}")
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(4, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set(title="Confusion matrix (test set)", xlabel="Predicted", ylabel="Actual")
    c2.pyplot(fig)

    majority = y_test.value_counts(normalize=True).max()
    st.write(f"""
**Result:** the model is right in {accuracy:.1%} of the test rows. Always guessing the biggest class would give
{majority:.1%}, so the model learns something, but it is not perfect. The reason: the exam is taken by a small
random group of students, so the gap of one school contains a lot of chance.
""")

with tab6:
    st.header("Make a prediction")
    c1, c2 = st.columns([3, 2])
    with c1.form("prediction"):
        ownership = st.selectbox("Ownership", ["Public", "Private"])
        county = st.selectbox("County", sorted(data["county"].unique()))
        subject = st.selectbox("Subject", sorted(data["subject"].unique()))
        school_year = st.selectbox("School year", sorted(data["school_year"].unique()))
        n_standpunkt = st.number_input("Students with a teacher grade", 1, 2000, 60)
        n_exam = st.number_input("Students who took the written exam", 1, 2000, 15)
        school_size = st.number_input("Students graded in all 12 subjects at the school", 1, 10000, 600)
        clicked = st.form_submit_button("Predict")

    c2.metric("Model accuracy", f"{accuracy:.1%}")
    c2.metric("Error rate", f"{error_rate:.1%}")
    c2.caption("About 1 in 3 predictions is wrong, so use the result as an indication only.")

    if clicked:
        user_input = pd.DataFrame([{
            "ownership": ownership, "county": county, "subject": subject, "school_year": school_year,
            "n_standpunkt": n_standpunkt, "n_exam": n_exam,
            "exam_share": round(n_exam / n_standpunkt, 3), "school_size": school_size}])
        prediction = model.predict(user_input)[0]
        proba = model.predict_proba(user_input)[0]

        c2.success(f"Prediction: **{prediction}**")
        fig, ax = plt.subplots(figsize=(4, 1.8))
        ax.barh(model.classes_, proba, color=[CLASS_COLORS[c] for c in model.classes_])
        ax.set(xlim=(0, 1), title="Class probabilities")
        for i, p in enumerate(proba):
            ax.text(p + 0.02, i, f"{p:.0%}", va="center")
        c2.pyplot(fig)

plt.close("all")
