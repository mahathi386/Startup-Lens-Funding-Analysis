# StartupLens: Funding Characteristics and Recorded Startup Status

An exploratory student research project examining whether recorded funding information helps distinguish startups labelled **closed** from those labelled **operating**. A Streamlit dashboard presents the reported findings, comparisons and limitations.

> **Research only:** The recorded status date and company matches have not been independently verified. This project does not establish that future closure can be predicted, and its results should not be used to make investment decisions.

## Research question

Do funding characteristics improve classification of recorded startup status compared with basic company characteristics alone?

The reported analysis compares three sets of inputs using logistic regression:

1. **Basic company information:** country, selected industry categories and company age.
2. **Basic information and funding amount:** the basic inputs plus recorded total funding.
3. **Basic information and funding history:** those inputs plus recorded round counts and timing features.

## Data and methods

The reported analysis used a selected cohort of 21,920 companies, of which 4,133 were labelled closed. The outcome is a **recorded status**, not a guarantee of long-term success or failure. The analysis used stratified four-fold cross-validation, with preprocessing fitted on training folds. The report includes a simple always-operating reference and a secondary random-forest comparison.

The data preparation combined company-status and funding information from two sources with AI assistance:

- [Kaggle: Startup Success/Fail Dataset from Crunchbase](https://www.kaggle.com/datasets/yanmaksi/big-startup-secsees-fail-dataset-from-crunchbase)
- [Fliar BI: Global Startup Funding Rounds 2019–2026](https://fliarbi.com/datasets/global-startup-funding/)

The reported 21,920-company analysis primarily uses funding summaries from the older company-status source. The company-level dataset and individual prediction records are not intended to be published here. Check the source licences and permissions before sharing data or derived results.

## Reported findings

In the supplied report, average precision was **0.288** using basic information, **0.295** after adding total funding, and **0.295** after adding the funding-history features. This suggests a small improvement from recorded funding amount and little additional improvement from the available history features in this experiment. The model also produced many false alarms. These findings are exploratory and depend on the sample and the quality of its source records.

## Limitations

- The date when company statuses were recorded is not confirmed. A date inferred from funding records is not proof of a status date.
- Closure dates are unavailable, so the analysis does not establish closure within 36 months or another fixed period.
- Matching, alias handling and some cohort-selection rules have not been independently validated. The last recorded funding round was used as an anchor, which involves hindsight.
- Missing values and differences in observation periods may influence model results. Operating status does not mean a company will remain open.
- The results come from one selected dataset and have not been externally validated. Full independent reproduction requires the omitted data and preparation inputs.

## Run the dashboard

Open a terminal in the project folder that contains `app.py`, `requirements.txt` and the `results` folder, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will display a local URL. Open it in a browser if the page does not open automatically. Press `Ctrl+C` in the terminal to stop the app.

The dashboard reads its aggregate result files from `results/`. Some versions of the original app also require the individual out-of-fold predictions file; the public dashboard version omits that dependency and its interactive threshold page. Use the app and results files supplied together.

## Tests

Tests written with Python's `unittest` can be run with:

```bash
python -m unittest discover -v
```

Run that command from the folder containing the test files. Tests can check that the dashboard and required files work, but passing tests do not validate the original data or establish that the model predicts future closure.

## Tools

Python, pandas, scikit-learn, matplotlib and Streamlit.
