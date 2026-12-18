# Do private schools inflate grades?

**Programming for Data Science – Term Project: Build & Deploy a Classification App with Streamlit**

- **Name:** Deniz Tutar
- **Student number:** 0515240049
- **App link:** TODO – https://....streamlit.app
- **Repository:** TODO – https://github.com/<username>/pds-streamlit-<studentnumber>

## Project

In Norway, every upper secondary student gets a **standpunkt** grade (set by their own teacher)
and, in many subjects, a **written exam** grade (set centrally and marked by external examiners).
A common claim is that some schools, especially **private schools**, give teacher grades that are
much higher than what their students achieve at the external exam.

This app predicts whether a school grades a subject **leniently** and checks whether
**ownership (private vs public)** is an important predictor.

- **One row** = one school × one subject × one school year (2022-23 to 2025-26) with both a
  standpunkt average and a written-exam average.
- **Target (`grading`)**: `Lenient` if *standpunkt average − exam average ≥ 0.5*, else `Not lenient`.
- **Predictors (8)**: ownership, county, subject, school year (categorical);
  n_standpunkt, n_exam, exam_share, school_size (numeric).
  The two grade averages that define the target are **not** used as predictors.
- **Model**: Random Forest in a scikit-learn `Pipeline` (one-hot encoding fitted on the training set
  only), 70/30 stratified split, `random_state=1903`.

The app has six tabs: Data overview · Visualization · Pre-processing · Feature importance ·
Model · Make a prediction.

## Dataset

- **Name:** Karakterer i videregående skole (grades in upper secondary school)
- **Owner:** Utdanningsdirektoratet (Udir, Norwegian Directorate for Education and Training), statistikkbanken
- **Link:** https://www.udir.no/tall-og-forskning/statistikk/statistikk-videregaende-skole/karakterer-vgs/
- **License:** Norwegian Licence for Open Government Data (NLOD).
  *Contains data under NLOD, made available at data.udir.no.*
- **File:** `data/udir_karakterer_vgs_2022_2026.csv` (19,122 rows, downloaded on 15 December 2026)
- **Selection:** school level, all counties, ownership split (*Offentlig skole* / *Privat eiet*),
  all genders, karaktertype *Standpunkt* and *Skriftlig eksamen*, school years 2022-23 to 2025-26,
  core subjects in mathematics (1P, 1T, 2P, 2P-Y, 1P-Y variants, 1T-Y variants), Norwegian
  (vg2 vocational, vg3 main and second language, general studies and supplementary year)
  and English (vg1 general studies and vocational).
- The file was downloaded from the CSV export behind the public Udir report page
  (`statistikkportalen.udir.no/api/rapportering/rest/v1/Statistikk/VGO/ResultatFagV/2/5/data`).
  The data contains only averages per school and subject; Udir hides small groups (`*`),
  so no student can be identified.

## Run the app locally

```bash
git clone https://github.com/<username>/pds-streamlit-<studentnumber>.git
cd pds-streamlit-<studentnumber>
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure

```
app.py                                   Streamlit application
requirements.txt                         Python packages
data/udir_karakterer_vgs_2022_2026.csv   Dataset (Udir, NLOD)
README.md                                This file
```

## References

1. Utdanningsdirektoratet (Udir). *Karakterer i videregående skole* – statistikkbanken.
   https://www.udir.no/tall-og-forskning/statistikk/statistikk-videregaende-skole/karakterer-vgs/
2. Udir. *Vilkår for bruk av data* – Norwegian Licence for Open Government Data (NLOD).
   https://data.norge.no/nlod/en
3. Hovdhaugen, E., Seland, I., Lødding, B., Prøitz, T. S. & Vibe, N. (2014).
   *Karakterer i offentlige og private videregående skoler.* NIFU Rapport 24/2014.
   https://kudos.dfo.no/documents/10177/files/10142.pdf
4. Kartal, E. *Programming for Data Science* course materials: Data Preprocessing, Data Leakage,
   Feature Selection, Building Interactive Web Apps with Python (Streamlit).
5. scikit-learn documentation – `Pipeline`, `ColumnTransformer`, `OneHotEncoder`,
   `RandomForestClassifier`. https://scikit-learn.org/stable/
6. SciPy documentation – `scipy.stats.chi2_contingency`. https://docs.scipy.org/
7. Streamlit documentation – `st.tabs`, `st.sidebar`, `st.columns`, `st.form`, caching.
   https://docs.streamlit.io
8. The research idea continues my own earlier course project on Oslo schools which compared the standpunkt–exam gap of public and
   private schools in Oslo mathematics.

## AI Use Statement

I used Claude to brainstorm outline ideas / check clarity and flow. All arguments, sources, and final edits are my own, and I verified any suggested details independently.

I used **Claude (Anthropic)** in this project for the following parts:

- **Data download:** Claude found the CSV export behind the Udir report page and downloaded the
  school-level data with the filters listed above.
- **README:** Claude wrote this README, based on my research question and the project
  instructions.
- **Control:** Claude checked and corrected mistakes in the code.
- **How I checked the output:** I can explain every function,
  ran the app locally with `streamlit run app.py`, compared the cleaned row counts with the raw
  file, checked that the one-hot encoder is fitted only on the training set, checked the
  accuracy on the test set, and changed.

All results in the app are the real results of the model; the data and the test set were not
manipulated.
