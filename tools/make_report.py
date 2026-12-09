"""Final project report (.docx), sections I-VI of the course guideline + demo + conclusion.

python tools/make_report.py  ->  report/Final_Report.docx   (then tools/export_office.ps1 -> PDF)
All numbers are read from results/ (written by notebooks 01-10).
"""
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from team import TEAM, COURSE, INSTRUCTOR, DATE

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report" / "Final_Report.docx"
INK = RGBColor(0x1B, 0x2F, 0x45)
MODELS = {"KNN": "03_knn", "Decision Tree": "04_decision_tree", "Random Forest": "05_random_forest",
          "XGBoost": "06_xgboost", "LightGBM": "07_lightgbm", "MLP Neural Net": "08_mlp"}
FOUR = ["Decision Tree", "KNN", "Random Forest", "LightGBM"]

# ------------------------------------------------------------------ data
dim = pd.read_csv(R / "01_data_exploration/dataset_dimensionality.csv")
fdict = pd.read_csv(R / "01_data_exploration/feature_dictionary.csv")
dnum = pd.read_csv(R / "01_data_exploration/descriptive_statistics_numerical.csv", index_col=0)
dcat = pd.read_csv(R / "01_data_exploration/descriptive_statistics_categorical.csv", index_col=0)
facts = pd.read_csv(R / "01_data_exploration/eda_key_facts.csv", index_col=0)["value"]
tcorr = pd.read_csv(R / "01_data_exploration/correlation_with_target.csv", index_col=0).iloc[:, 0]
mv = pd.read_csv(R / "02_data_preprocessing/missing_values_all_attributes.csv", index_col=0)
outl = pd.read_csv(R / "02_data_preprocessing/outlier_detection_iqr_zscore.csv", index_col=0)
ocmp = pd.read_csv(R / "02_data_preprocessing/outlier_methods_comparison.csv")
enc = pd.read_csv(R / "02_data_preprocessing/one_hot_encoding_summary.csv")
prep = pd.read_csv(R / "02_data_preprocessing/preprocessing_summary.csv").set_index("Metric")["Value"]
both = pd.read_csv(R / "10_model_comparison/default_vs_tuned_all_models.csv")
lb = pd.read_csv(R / "10_model_comparison/master_model_leaderboard.csv")
cms = pd.read_csv(R / "10_model_comparison/confusion_matrices_all.csv").set_index("Model")
gain = pd.read_csv(R / "10_model_comparison/best_model_feature_importance_gain.csv", index_col=0).iloc[:, 0]
fst = pd.read_csv(R / "09_feature_selection_and_pca/feature_selection_techniques.csv")
fsr = pd.read_csv(R / "09_feature_selection_and_pca/feature_selection_results.csv")
pcr = pd.read_csv(R / "09_feature_selection_and_pca/pca_results.csv")
pcn = pd.read_csv(R / "09_feature_selection_and_pca/pca_components_needed.csv", index_col=0).iloc[:, 0]


def nb_search(folder, pattern, in_source):
    nb = json.load(open(ROOT / "notebooks" / f"{folder}.ipynb", encoding="utf-8"))
    for c in nb["cells"]:
        texts = ["".join(c["source"])] if in_source else ["".join(o.get("text", "")) for o in c.get("outputs", [])]
        for t in texts:
            m = re.search(pattern, t, re.S)
            if m:
                return " ".join(m.group(1).split())
    return "?"


PARAMS = {m: nb_search(f, r"Best Parameters: (\{.*?\})", False) for m, f in MODELS.items()}
GRIDS = {m: nb_search(f, r"param_grid = (\{.*?\n\})", True) for m, f in MODELS.items()}
tuned = both[both.Variant == "Tuned"].set_index("Model")
default = both[both.Variant == "Default"].set_index("Model")
lbi = lb.set_index("Model")
BEST, SECOND = lb.iloc[0]["Model"], lb.iloc[1]["Model"]
F1 = fsr.pivot_table(index="Setting", columns="Model", values="F1-Score", sort=False)
AUC = fsr.pivot_table(index="Setting", columns="Model", values="ROC-AUC", sort=False)
TT = fsr.pivot_table(index="Setting", columns="Model", values="Train time (s)", sort=False)
PF = pcr.pivot_table(index="Setting", columns="Model", values="F1-Score", sort=False)
PA = pcr.pivot_table(index="Setting", columns="Model", values="ROC-AUC", sort=False)


def p(x, d=1):
    return f"{x * 100:.{d}f}%"


def f4(x):
    return f"{x:.4f}"


# ------------------------------------------------------------------ docx helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = sec.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.1
for lvl, size in ((1, 15), (2, 12.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.color.rgb = INK
    h.font.bold = True
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "")
    h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True

FIG_NO, TAB_NO = [0], [0]


def runs(par, text, size=None):
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)
    return par


def P(text, align="j", size=None, italic=False, after=None):
    par = runs(doc.add_paragraph(), text, size)
    par.alignment = {"j": WD_ALIGN_PARAGRAPH.JUSTIFY, "c": WD_ALIGN_PARAGRAPH.CENTER}[align]
    if italic:
        for r in par.runs:
            r.italic = True
    if after is not None:
        par.paragraph_format.space_after = Pt(after)
    return par


def B(items, style="List Bullet"):
    for it in items:
        par = runs(doc.add_paragraph(style=style), it)
        par.paragraph_format.space_after = Pt(2)
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def H(text, lvl=1):
    return doc.add_heading(text, lvl)


def shade(cell, hexcolor):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(sh)


def T(df, caption, size=8.5, widths=None, bold_row=None, index=False):
    if index:
        df = df.reset_index()
    TAB_NO[0] += 1
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {TAB_NO[0]}. ")
    r.bold = True
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True
    cap.paragraph_format.space_after = Pt(3)
    for r in cap.runs:
        r.font.size = Pt(9.5)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        rr = cell.paragraphs[0].add_run(str(c))
        rr.bold = True
        rr.font.size = Pt(size)
        rr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, "1B2F45")
    for i, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            rr = cells[j].paragraphs[0].add_run(str(v))
            rr.font.size = Pt(size)
            if bold_row is not None and i == bold_row:
                rr.bold = True
            if i % 2 == 1:
                shade(cells[j], "EEF2F6")
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def F(path, caption, width=15):
    FIG_NO[0] += 1
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_after = Pt(2)
    par.add_run().add_picture(str(R / path), width=Cm(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Figure {FIG_NO[0]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    r2 = cap.add_run(caption)
    r2.font.size = Pt(9.5)
    r2.italic = True


def pagebreak():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def field(par, instr):
    r = par.add_run()
    for tag, txt in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText" if txt == instr else "w:t")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)


fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE")

# ------------------------------------------------------------------ cover
for _ in range(3):
    doc.add_paragraph()
P("FATIH SULTAN MEHMET VAKIF UNIVERSITY", "c", 14).runs[0].bold = True
P("Faculty of Engineering", "c", 12)
P(COURSE, "c", 12)
for _ in range(2):
    doc.add_paragraph()
t = P("Hotel Booking Cancellation Prediction", "c", 24)
t.runs[0].bold = True
t.runs[0].font.color.rgb = INK
P("Final Project Report", "c", 14)
for _ in range(3):
    doc.add_paragraph()
P("Team members", "c", 11).runs[0].bold = True
for m in TEAM:
    P(m, "c", 11, after=1)
doc.add_paragraph()
P(f"Instructor: {INSTRUCTOR}", "c", 11)
P(DATE, "c", 11)
pagebreak()

H("Contents", 1)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')

# ------------------------------------------------------------------ I
H("I. Introduction", 1)
H("1.1 Why we chose this problem", 2)
P(f"In the dataset we used, {facts['cancel_rate_%']}% of all hotel bookings were cancelled. For a hotel this means empty rooms "
  "that could have been sold to someone else. Hotels usually deal with this by overbooking or by asking for deposits, but "
  "without knowing which booking is risky these measures are applied to everyone. If the cancellation risk of each booking "
  "can be predicted when the booking is made, the hotel can overbook more safely and contact the risky customers early.")
P("We chose this topic because it is a real business problem, there is a large public dataset for it, and the target is a "
  "simple yes/no value, so it is a clear **binary classification** problem. The data also has the typical problems we saw in "
  "the course (missing values, outliers, wrong records, many categories and leakage columns), so it was a good fit for an "
  "end-to-end project. The target column is `is_canceled` (1 = cancelled, 0 = the guest arrived).")
H("1.2 Algorithms and techniques used", 2)
B(["EDA with pandas, Matplotlib and Seaborn.",
   "Preprocessing: missing-value imputation, outlier detection (IQR, Z-score, Isolation Forest), removal of leakage columns, "
   "feature engineering, stratified train/test split, `StandardScaler` and `OneHotEncoder`.",
   "Six classifiers: K-Nearest Neighbours (KNN), Decision Tree, Random Forest, XGBoost, LightGBM and a Multilayer Perceptron (MLP).",
   "Hyper-parameter optimisation with `GridSearchCV` (3-fold cross-validation).",
   "Feature selection with six techniques (filter, wrapper and embedded) and dimensionality reduction with PCA.",
   "A small desktop demo application (Tkinter) that predicts the cancellation probability of a new booking."])
P("The code consists of ten notebooks that are run in order (01 EDA, 02 preprocessing, 03-08 one notebook per model, "
  "09 feature selection and PCA, 10 final comparison). Each notebook saves its tables and charts to `results/`; the numbers "
  "in this report come from these files.")

# ------------------------------------------------------------------ II
H("II. Description of the Dataset", 1)
H("2.1 Source", 2)
P("We used the **Hotel Booking Demand** dataset (Antonio, de Almeida & Nunes, 2019, *Data in Brief*), which is also shared "
  "on Kaggle as `hotel_bookings.csv`. It was exported from the booking systems of two real hotels in Portugal, a City Hotel "
  "in Lisbon and a Resort Hotel in the Algarve, and covers arrivals between July 2015 and August 2017. Personal information "
  "is removed; agents and companies are given only as ID numbers.")
H("2.2 Attributes", 2)
P(f"The dataset has {len(fdict)} columns. The main groups are:")
B(["Booking time: `lead_time` (0-737 days), arrival year, month, week number and day of month.",
   "Stay and guests: weekend nights (0-19), week nights (0-50), `adults`, `children`, `babies`, `meal` (BB, HB, FB, SC, Undefined).",
   "Customer and channel: `country` (177 values), `market_segment` (e.g. Online TA, Groups, Direct), `distribution_channel`, "
   "`customer_type`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `agent`, `company`.",
   "Room and price: `reserved_room_type`, `assigned_room_type`, `adr` (average daily rate in EUR), `deposit_type` (No Deposit, Non Refund, Refundable).",
   "Requests: `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, `total_of_special_requests`.",
   "Outcome: `is_canceled` (target), `reservation_status` and `reservation_status_date`."])
H("2.3 Why the dataset is suitable", 2)
P(f"Every booking has a label, so supervised learning is possible. Almost all attributes are known at the time of booking, "
  f"so the model could really be used for new bookings. The dataset is large ({prep['Initial Raw Rows']:,} rows), the 20% test "
  f"set still has more than 23,000 bookings, and the classes are only moderately imbalanced ({facts['cancel_rate_%']}% cancelled), "
  "so no resampling was needed.")

# ------------------------------------------------------------------ III
H("III. Exploratory Data Analysis", 1)
H("3.1 Dimensionality", 2)
T(dim, "Dimensionality of the raw dataset.", 9, [7, 5])
P(f"The raw data has 119,390 rows and 32 columns. After one-hot encoding the model input has {prep['Total Predictors']} columns, "
  "which is why we also tried dimensionality reduction in Section VI. 31,994 rows are exact duplicates; we kept them (see Section VIII).")
H("3.2 Features and data types", 2)
fd = fdict.copy()
fd["Example values"] = fd["Example values"].astype(str).str.slice(0, 30)
fd["Data type"] = fd["Data type"].replace({"str": "object"})
T(fd[["Feature", "Meaning", "Data type", "Distinct values", "Example values"]], "Meaning and data type of every feature.", 7.5,
  [3.4, 6.6, 1.6, 1.4, 3.4])
H("3.3 Descriptive statistics", 2)
dn = dnum.drop(columns=["count"]).copy()
dn.columns = ["missing", "mean", "std", "min", "Q1", "median", "Q3", "max", "skew", "kurt"]
dn = dn.round(2)
dn["missing"] = dn["missing"].astype(int)
T(dn, "Descriptive statistics of the numerical attributes.", 7.5,
  [4.0, 1.3, 1.3, 1.3, 1.2, 1.2, 1.3, 1.2, 1.3, 1.2, 1.4], index=True)
dc = dcat.rename(columns={"freq": "top freq", "top_share_%": "top share %"})
T(dc[["count", "missing", "unique", "top", "top freq", "top share %"]], "Descriptive statistics of the categorical attributes.", 8,
  [4, 1.8, 1.5, 1.6, 3, 2, 2], index=True)
P("Most numerical attributes are right-skewed, e.g. `lead_time` (skew 1.35), `adr` (10.5) and `previous_cancellations` (24.5), "
  "and their maximum values are far above Q3, so outliers are expected. Some values are clearly wrong: `adr` has a negative "
  "minimum and a maximum of 5,400 EUR, and some bookings have 0 adults. `agent` and `company` are IDs, so their mean has no "
  "meaning. `country` has 177 categories and Portugal alone is 40.7% of the bookings.")
H("3.4 Charts", 2)
F("01_data_exploration/target_distribution.png", "Distribution of the target variable.", 7)
P(f"{facts['cancel_rate_%']}% of the bookings were cancelled. A model that always says 'not cancelled' would already get 63% "
  "accuracy, so we also look at precision, recall, F1 and ROC-AUC, and we use a stratified split.")
F("01_data_exploration/cancellation_by_categories.png", "Cancellation rate by hotel type, deposit type and market segment.")
P(f"The City Hotel cancels more ({facts['city_cancel_%']}%) than the Resort Hotel ({facts['resort_cancel_%']}%). An unexpected "
  f"result is that **Non Refund** bookings are cancelled {facts['non_refund_cancel_%']}% of the time (No Deposit: "
  f"{facts['no_deposit_cancel_%']}%). When we looked closer, most of these are group bookings from Portugal made long in "
  f"advance, probably blocks of tour operators. The Groups segment has the highest rate ({facts['groups_cancel_%']}%).")
F("01_data_exploration/lead_time_and_adr_boxplots.png", "Lead time and average daily rate for cancelled and kept bookings.")
P(f"Cancelled bookings are made much earlier (median lead time {facts['median_lead_cancel']:.0f} days vs "
  f"{facts['median_lead_kept']:.0f} days). The price is almost the same in both groups, so ADR alone is a weak signal.")
F("01_data_exploration/monthly_seasonality.png", "Bookings and cancellation rate per arrival month.", 13)
P("Both hotels get most bookings in the summer (peak in August). The cancellation rate also changes by month, so the arrival "
  "month is a useful feature.")
F("01_data_exploration/correlation_heatmap.png", "Correlation matrix of the numerical attributes.", 11)
top_c = ", ".join(f"`{k}` ({v:+.2f})" for k, v in tcorr.head(4).items())
P(f"The numerical attributes most correlated with the target are {top_c}. All correlations are below 0.3, so the relation "
  "is not linear and depends on combinations of features. This suggested to us that tree-based models would work better. "
  "Correlations between the predictors are moderate, so multicollinearity is not a big problem.")
F("01_data_exploration/behavioural_features.png", "Cancellation rate by special requests, parking, previous cancellations and booking changes.", 13)
P(f"Bookings without any special request are cancelled {facts['cancel_%_0_requests']}% of the time, with at least one request "
  "only about 17-22%. None of the bookings that asked for a parking space was cancelled. Customers who cancelled once "
  "before cancelled again in more than 90% of the cases.")
P("**Summary of the EDA:** the most useful signals are deposit type, lead time, country, market segment, special requests "
  "and parking. Many numerical features are skewed and have outliers, and the relations with the target are non-linear.")

# ------------------------------------------------------------------ IV
H("IV. Data Preprocessing", 1)
H("4.1 Missing values", 2)
mvt = mv[mv["Missing rows"] > 0].copy()
mvt["Missing %"] = mvt["Missing %"].map(lambda x: f"{x:.3f}%")
mvt["How we filled it"] = ["0 (no company)", "0 (no agent, direct booking)", "'Unknown'", "0 (mode)"]
T(mvt, "Attributes with missing values (the other 28 attributes have 0% missing).", 9, [3, 2.3, 2.5, 2.5, 5.5], index=True)
P("We computed the missing percentage for all 32 attributes in notebook 02; only four have missing values. In this data "
  "a missing value usually has a meaning: an empty `company` means the booking was not paid by a company and an empty "
  "`agent` means it was booked directly, so we filled both with 0. Missing `country` became a new category 'Unknown', "
  "and the four missing `children` values were filled with 0, the most common value.")
P("If we had not handled them, most scikit-learn models (and the scaler and PCA) would give an error on NaN values. "
  "Dropping the rows instead would remove 94% of the data because of `company`, and filling the IDs with the mean would "
  "create agents and companies that do not exist.")
H("4.2 Wrong records and leakage", 2)
P(f"We removed {prep['Ghost bookings removed']} bookings with 0 adults, 0 children and 0 babies, and 2 bookings with an "
  f"impossible price (ADR -6.38 and 5,400 EUR). {prep['Cleaned Records']:,} bookings remained. We also dropped "
  "`reservation_status` and `reservation_status_date`: they are only known after the guest cancels or arrives, so they "
  "directly reveal the target (leakage). Five features were added: `total_stay_nights`, `total_guests`, "
  "`has_special_requests`, `has_booking_changes` and `room_type_changed`.")
H("4.3 Outliers", 2)
P("An outlier is a value that is very far from the other values of the same attribute. It can be an error (like a negative "
  "price) or a real but rare case (a booking made two years ahead, a guest with 26 previous cancellations). We used two "
  "rules on every numerical attribute and Isolation Forest as an extra multivariate method:")
B(["**IQR rule:** outlier if x < Q1 - 1.5·IQR or x > Q3 + 1.5·IQR.",
   "**Z-score rule:** outlier if |x - mean| / std > 3.",
   "**Isolation Forest:** flags the 1% of bookings with the most unusual combination of values."])
F("02_data_preprocessing/outlier_detection.png", "Number of outliers per feature for both rules, and box plots of four features.", 13)
oc = ocmp.copy()
oc["% of data"] = oc["% of data"].map(lambda x: f"{x:.1f}%")
oc["Cancellation rate of flagged rows"] = oc["Cancellation rate of flagged rows"].map(lambda x: f"{x * 100:.1f}%")
oc["Rows flagged"] = oc["Rows flagged"].map("{:,}".format)
T(oc, "Comparison of the outlier detection methods.", 9, [5.5, 2.5, 2.5, 5])
P(f"The IQR rule flags {ocmp.iloc[0]['% of data']:.1f}% of the bookings. This is because many attributes are 0 for most "
  "bookings (Q1 = Q3 = 0), so any non-zero value becomes an outlier. The Z-score rule flags "
  f"{ocmp.iloc[1]['% of data']:.1f}%.")
P(f"**How we handled them:** only the impossible records in 4.2 were removed; the other outliers were kept. Deleting all IQR "
  f"outliers would remove more than half of the data, and these values carry information: very long lead times are cancelled "
  f"{outl.loc['lead_time', 'cancel rate of IQR outliers'] * 100:.1f}% of the time and guests with previous cancellations "
  f"{outl.loc['previous_cancellations', 'cancel rate of IQR outliers'] * 100:.1f}% of the time. Tree-based models are not "
  "affected much by extreme values, and for KNN and the MLP the effect is reduced by standardisation.")
H("4.4 Scaling", 2)
P(f"The data was split 80/20 with stratification (`random_state = 42`): {prep['Training Rows (80%)']:,} training and "
  f"{prep['Testing Rows (20%)']:,} test bookings. The {prep['Numerical features (scaled)']} numerical features were "
  "standardised with `StandardScaler` (z = (x - mean) / std), fitted only on the training set. Scaling is needed because "
  "the ranges are very different (lead time up to 737, ADR up to 510, most counts 0-10): KNN uses distances and the MLP uses "
  "gradient descent, so both depend on the scale. Trees do not need it, but we used the same matrix for all models. We "
  "preferred standardisation to min-max scaling because with the outliers we kept, min-max would push most values close to 0.")
H("4.5 Encoding", 2)
P(f"The {prep['Categorical features (one-hot)']} categorical attributes were one-hot encoded (`OneHotEncoder`, "
  "`handle_unknown='ignore'`), fitted on the training set. We did not use label encoding because the categories have no "
  "order (for example countries). `agent` and `company` stayed numeric, otherwise they would add more than 600 columns.")

# ------------------------------------------------------------------ V
H("V. Machine Learning Algorithms", 1)
H("5.1 Chosen algorithms, strengths and weaknesses", 2)
P("We chose six algorithms from different families so we could compare simple and complex models. Table 7 gives a short "
  "description of each one and its strong and weak sides on our data.")
algo = [
    ("KNN", "Majority vote of the k most similar bookings; simple baseline", "No training; simple", "Slow prediction; suffers from 255 dimensions; needs scaling"),
    ("Decision Tree", "Learns if-then rules; handles non-linear effects", "Interpretable; fast; robust to outliers", "Overfits if not pruned; unstable"),
    ("Random Forest", "Many trees on bootstrap samples, majority vote", "Stable; highest precision", "Large model; slower than boosting"),
    ("XGBoost", "Boosting: each new tree corrects the previous errors", "Accurate; regularised", "Many hyper-parameters; slower than LightGBM"),
    ("LightGBM", "Fast boosting with histogram, leaf-wise trees", "Most accurate and fast on our data; good with sparse one-hot columns", "Many hyper-parameters"),
    ("MLP", "Neural network (ReLU, Adam, early stopping)", "Flexible non-linear model", "Needs scaling and tuning; black box; slowest"),
]
T(pd.DataFrame(algo, columns=["Algorithm", "How it works", "Strengths", "Weaknesses"]), "The six algorithms on our dataset.", 8, [2.6, 5, 4, 4.8])
H("5.2 Evaluation", 2)
P(f"All models were trained on the same training set and tested once on the same {prep['Testing Rows (20%)']:,} test bookings, "
  "which were not used for training or tuning. A booking is predicted as cancelled if the probability is at least 0.5. "
  "From the confusion matrix (TP, TN, FP, FN) we computed the metrics with `sklearn.metrics`:")
B(["Accuracy = (TP + TN) / total.",
   "Precision = TP / (TP + FP): how often a 'will cancel' prediction is correct. A false alarm could cause overbooking.",
   "Recall = TP / (TP + FN): how many of the real cancellations are found. A missed one means an empty room.",
   "Specificity = TN / (TN + FP).",
   "F1-score = 2·P·R / (P + R): our main metric, because it balances precision and recall and is not inflated by the majority class.",
   "ROC-AUC: how well the model ranks risky bookings above safe ones, independent of the threshold. Used as the score in cross-validation."])
H("5.3 Hyper-parameter optimisation", 2)
P("Each model was first trained with default parameters (for the MLP the team's baseline was two hidden layers (64, 32) "
  "with early stopping). Then we used `GridSearchCV` with 3-fold cross-validation on the training set and ROC-AUC as the "
  "score. For KNN, Random Forest and MLP the search was done on a random subsample (15,000 / 30,000 / 25,000 rows) to save "
  "time, and the best parameters were then trained on the full training set.")
hp = pd.DataFrame({"Algorithm": list(MODELS), "Best parameters (full grids are in notebooks 03-08)": [PARAMS[m] for m in MODELS]})
T(hp, "Best parameters found by grid search.", 8, [3, 13.4])
H("5.4 Results before and after optimisation", 2)
rows = []
for m in MODELS:
    for v, src in (("Default", default), ("Tuned", tuned)):
        r = src.loc[m]
        rows.append([m, v, p(r["Accuracy"], 2), p(r["Precision"], 2), p(r["Recall"], 2), p(r["Specificity"], 2),
                     f4(r["F1-Score"]), f4(r["ROC-AUC"])])
T(pd.DataFrame(rows, columns=["Model", "Variant", "Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC"]),
  "Test results before (default) and after (tuned) hyper-parameter optimisation.", 8.5)
D = tuned[["F1-Score", "ROC-AUC"]] - default[["F1-Score", "ROC-AUC"]]
P(f"Tuning improved the ROC-AUC of all six models. The biggest change was the Decision Tree (ROC-AUC "
  f"{default.loc['Decision Tree', 'ROC-AUC']:.3f} -> {tuned.loc['Decision Tree', 'ROC-AUC']:.3f}): the default tree grows "
  "until it memorises the training data, and limiting the depth and leaf size fixed that. Its F1 dropped slightly "
  f"({D.loc['Decision Tree', 'F1-Score']:+.4f}) because the pruned tree predicts 'cancel' less often and we tuned for ROC-AUC, "
  f"not F1. KNN improved on every metric (F1 {D.loc['KNN', 'F1-Score']:+.4f}) with 15 neighbours and distance weighting. "
  f"LightGBM gained the most among the ensembles (F1 {D.loc['LightGBM', 'F1-Score']:+.4f}) with more leaves. Random Forest, "
  "XGBoost and the MLP were already close to their best with default settings (changes below 0.003).")
H("5.5 Best performing algorithm", 2)
lbt = lb.copy()
for c in ["Accuracy", "Precision", "Recall", "Specificity"]:
    lbt[c] = lbt[c].map(lambda x: p(x, 2))
for c in ["F1-Score", "ROC-AUC"]:
    lbt[c] = lbt[c].map(f4)
lbt = lbt[["Rank", "Model", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC"]]
T(lbt, "Final ranking of the tuned models on the test set (by F1-score).", 8.5, bold_row=0)
F("10_model_comparison/confusion_matrices_all.png", f"Confusion matrices of the tuned models (test set, {prep['Testing Rows (20%)']:,} bookings).", 11.5)
lg, rf, c = lbi.loc["LightGBM"], lbi.loc["Random Forest"], cms
P(f"The tuned **{BEST}** is our best model with F1 {f4(lg['F1-Score'])}, ROC-AUC {f4(lg['ROC-AUC'])} and accuracy "
  f"{p(lg['Accuracy'], 2)}. Of the {int(c.loc['LightGBM', 'TP'] + c.loc['LightGBM', 'FN']):,} cancellations in the test set "
  f"it finds {int(c.loc['LightGBM', 'TP']):,}. {SECOND} has almost the same accuracy ({p(rf['Accuracy'], 2)}) and the highest "
  f"precision ({p(rf['Precision'], 2)}), so it gives the fewest false alarms ({int(c.loc['Random Forest', 'FP']):,}), but it "
  f"misses {int(c.loc['Random Forest', 'FN'] - c.loc['LightGBM', 'FN']):,} more cancellations. XGBoost is third, and the "
  "single tree, MLP and KNN are weaker. This matches what we expected from the EDA: the problem depends on combinations of "
  "categorical features, which tree ensembles handle best, while KNN has problems with the 255 mostly binary columns.")
F("10_model_comparison/best_model_feature_importance.png", f"Top 15 features of the tuned {BEST} model (share of total gain).", 9)
P(f"The most important feature for LightGBM is deposit type = Non Refund ({gain.iloc[0]:.1f}% of the gain), followed by lead "
  "time, agent, country = Portugal, Online TA and special requests. These are the same features we found in the EDA.")

# ------------------------------------------------------------------ VI
H("VI. Feature Selection and Dimensionality Reduction", 1)
H("6.1 Feature selection techniques", 2)
P(f"After encoding we had {prep['Total Predictors']} columns and many of them are almost always 0 (rare countries, rare "
  "room types). We tried six techniques, all fitted on the training set only:")
B(["Filter - variance threshold: removes columns with variance below 0.001.",
   "Filter - ANOVA F-test (k = 50).",
   "Filter - mutual information (k = 50), which can also capture non-linear relations.",
   "Wrapper - recursive feature elimination (RFE) with a Decision Tree (k = 50).",
   "Embedded - L1 (Lasso) logistic regression (C = 0.01): keeps features with non-zero weights.",
   "Embedded - LightGBM feature importance (k = 50)."])
T(fst, "Feature selection techniques and number of selected features.", 9, [6, 2.5, 3.5, 3.5])
P("All methods agree on lead time, country = PRT, special requests, parking and previous cancellations. ANOVA and L1 look "
  "only at linear relations, so they prefer binary columns, while LightGBM importance prefers numerical features like "
  "lead time, agent and ADR.")
H("6.2 Before and after feature selection", 2)
P("To compare, we retrained four tuned models (Decision Tree, KNN, Random Forest, LightGBM) on each subset and tested them "
  "on the same test set.")
order = ["All features"] + [s for s in fsr.Setting.unique() if s != "All features"]
pv = F1.loc[order][FOUR].map(f4)
pv.insert(0, "Features", fsr.groupby("Setting")["Features"].first().loc[order])
T(pv, "F1-score before (All features) and after each feature selection technique.", 8.5, [5.4, 1.8, 2.3, 2.3, 2.3, 2.3], index=True)
F("09_feature_selection_and_pca/feature_selection_comparison.png", "F1 before/after feature selection (left) and the change (right).", 13)
rfe = "RFE - Decision Tree (k=50)"
mi = "Mutual information (k=50)"
P(f"**Which selection boosted performance?** RFE gave the best result for Random Forest: F1 "
  f"{f4(F1.loc['All features', 'Random Forest'])} -> **{f4(F1.loc[rfe, 'Random Forest'])}** and ROC-AUC "
  f"{f4(AUC.loc['All features', 'Random Forest'])} -> {f4(AUC.loc[rfe, 'Random Forest'])}, with only 50 of 255 features and "
  f"less training time ({TT.loc['All features', 'Random Forest']:.1f} s -> {TT.loc[rfe, 'Random Forest']:.1f} s). This is the "
  "highest F1 in the whole project. LightGBM importance and mutual information gave Random Forest a similar improvement. "
  "Random Forest picks random features at every split, so when many columns are useless dummies, removing them helps. "
  f"KNN improved most with mutual information (F1 {f4(F1.loc['All features', 'KNN'])} -> {f4(F1.loc[mi, 'KNN'])}) because "
  "fewer irrelevant dimensions give better distances.")
P(f"LightGBM did not improve (best change {(F1['LightGBM'] - F1.loc['All features', 'LightGBM']).drop('All features').max():+.4f}); "
  "boosting already ignores useless features. ANOVA and L1 made the tree models worse (Random Forest "
  f"{F1.loc['ANOVA F-test (k=50)', 'Random Forest'] - F1.loc['All features', 'Random Forest']:+.4f} with ANOVA), because they "
  "drop features with non-linear effects.")
H("6.3 Dimensionality reduction with PCA", 2)
P(f"We applied PCA to the standardised training data. Because of the many one-hot columns, {pcn.loc[90]} components are "
  f"needed for 90% and {pcn.loc[95]} for 95% of the variance. We tested 10, 25, 30 and 35 components.")
pcv = PF[FOUR].map(f4)
pcv.insert(0, "Features", pcr.groupby("Setting", sort=False)["Features"].first())
T(pcv, "F1-score before PCA (All features) and after PCA.", 8.5, [5.6, 1.8, 2.2, 2.2, 2.2, 2.2], index=True)
pca95 = [s for s in PF.index if s.startswith(f"PCA {pcn.loc[95]} ")][0]
P(f"**Before and after PCA:** PCA lowered the performance of every model. With {pcn.loc[95]} components (95% variance) "
  f"LightGBM went from F1 {f4(PF.loc['All features', 'LightGBM'])} to {f4(PF.loc[pca95, 'LightGBM'])} and ROC-AUC from "
  f"{f4(PA.loc['All features', 'LightGBM'])} to {f4(PA.loc[pca95, 'LightGBM'])}; the Decision Tree lost the most. Only KNN "
  "stayed close to its original result, so PCA would only make sense to speed up KNN. The reason is that PCA does not use "
  "the target: it keeps directions with high variance, not the ones that separate cancelled and kept bookings, and it mixes "
  "clear features like 'Non Refund' into combinations that trees cannot split easily. For this dataset feature selection "
  "is the better way to reduce the dimension.")

# ------------------------------------------------------------------ VII demo
H("VII. Demo Application", 1)
P("To show how the model can be used, we built a small desktop application (`demo/app.py`, Tkinter). It loads the "
  "preprocessing pipeline saved in notebook 02 (`models/preprocessor.joblib`) and the tuned models from notebooks 03-08. "
  "The user enters a booking (hotel, lead time, month, nights, guests, country, segment, deposit type, customer type, price, "
  "previous cancellations, changes, parking, special requests), selects a model and presses **Predict**. The app applies the "
  "same feature engineering, scaling and encoding as in training and shows the cancellation probability. Fields that are not "
  "in the form get typical values. Three example bookings can be loaded with one click. It is started with `python demo/app.py`."
  )
F("demo/demo_1.png", "Demo - high-risk example (City Hotel, Groups, Non Refund, lead time 250 days, one previous cancellation): LightGBM predicts 100.0% (cancel).", 9.5)
F("demo/demo_3.png", "Demo - low-risk example (Resort Hotel, direct booking, lead time 5 days, parking and two special requests): 0.0% (stay).", 9.5)
P("For the third example ('typical online booking', City Hotel, Online TA, 90 days, France, one special request) the "
  "tuned models gave 20.2% (LightGBM), 21.4% (KNN), 28.7% (Random Forest), 33.2% (MLP), 35.1% (XGBoost) and 46.5% "
  "(Decision Tree), so all of them predict that the guest will stay. The results follow the EDA: long lead time, non-"
  "refundable group bookings and earlier cancellations increase the risk, while parking and special requests lower it.")

# ------------------------------------------------------------------ VIII
H("VIII. Conclusion", 1)
P(f"We built a full pipeline to predict hotel booking cancellations from information available at booking time. The EDA "
  "showed that deposit type, lead time, country, market segment and special requests are the main factors. After cleaning, "
  "imputing missing values, analysing outliers, removing leakage, scaling and encoding, we trained six models before and "
  f"after hyper-parameter optimisation. The tuned LightGBM was the best model (F1 {f4(lg['F1-Score'])}, ROC-AUC "
  f"{f4(lg['ROC-AUC'])}), with Random Forest very close. Feature selection reduced the features from 255 to 50 without loss, "
  f"and RFE increased the Random Forest F1 to {f4(F1.loc[rfe, 'Random Forest'])}. PCA reduced the performance of all models.")
P("**Limitations:** the 31,994 duplicate rows were kept, so the same booking can appear in both training and test data and "
  "the scores may be a bit optimistic. `assigned_room_type` is only final at check-in. We used one train/test split and a "
  "fixed 0.5 threshold; cross-validated results, a time-based split (train on 2015-2016, test on 2017) and a threshold "
  "chosen by the hotel's costs could be done as future work.")

H("References", 1)
for ref in [
    "Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41-49.",
    "Mostipak, J. (2020). Hotel booking demand [Dataset]. Kaggle. https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825-2830.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD '16, 785-794.",
    "Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS 30.",
]:
    par = doc.add_paragraph(ref)
    par.paragraph_format.left_indent = Cm(0.8)
    par.paragraph_format.first_line_indent = Cm(-0.8)
    for r in par.runs:
        r.font.size = Pt(9.5)
H("Appendix - How to run the code", 1)
B(["`pip install -r requirements.txt`",
   "Run the notebooks in order: 01 -> 02 -> 03 ... 08 -> 09 -> 10.",
   "Notebook 02 writes the processed data to `data/processed/`, notebooks 03-08 save the models to `models/`, every notebook "
   "saves its tables and charts to `results/`. The demo is started with `python demo/app.py`."])

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print("saved", OUT, "figures:", FIG_NO[0], "tables:", TAB_NO[0])
