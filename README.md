# Email Spam Detection
Kanwar Lal | FA23-BSCS-0198 | Muhammad Ali Jinnah University
Report and presentation due 15 January 2027. Check the author details and add any group members before submitting.

## Quick start
Extract the ZIP. Open Demo.html in Chrome or Edge. It works offline. Select Class reminder, then Check message. Repeat with Prize offer and try a new message. The demo has a fixed copy of the trained reference weights. It neither sends messages nor connects to an inbox.

## Run the notebook in Google Colab (recommended)
1. Visit https://colab.research.google.com/ and choose File > Upload notebook. Select Email_Spam_Detection.ipynb.
2. Choose Runtime > Run all. The first section fetches UCI's public archive if data/uci.zip is absent. If that fails, use Colab's Files pane to upload the supplied uci.zip inside the data folder, then rerun.
3. Check section 7 for the Scikit-learn version and zero disagreements. Section 8 prints the classification report and confusion matrix. If a mismatch occurs, investigate it before relying on the saved results.
4. Save the executed notebook using File > Download > Download .ipynb. Download results/spam_pipeline.joblib from the Files pane if you need the fitted Scikit-learn model. Colab storage is temporary.
5. Use the executed notebook for submission. The shipped notebook shows the offline Python run. Scikit-learn was unavailable during the build, so its run has not been verified.

## Run locally on Windows
Use Python 3.11 or 3.12 with pip. Open PowerShell in this extracted folder. Use python instead of py -3.12 if that is your installed interpreter.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe train.py
    .\.venv\Scripts\python.exe -m jupyter lab Email_Spam_Detection.ipynb

Choose Run > Run All Cells, check the engine and save. train.py requires Scikit-learn and prints the evaluation without opening Jupyter. To reproduce the portable calculation with standard Python alone, run python reference.py in the extracted folder. This regenerates the reference CSV and JSON outputs. The static demo, report, slides and JPGs describe the supplied data and settings and do not automatically update if you change them.

## Files and evidence
- Proposal.pdf and Final_Report.pdf contain the one-page proposal and six-page report.
- Presentation.pptx has 11 slides. Present the browser demo during slide 10.
- data/uci.zip is the original UCI download. SMSSpamCollection and uci_readme.txt are its unmodified contents. cleaned.csv contains normalized, deduplicated text with original line numbers. Read text as strings in Python.
- results/metrics.json records cleaning counts and evaluation. split.csv maps original line numbers to training and test. predictions.csv contains reference decisions and log odds. notebook_predictions.csv uses 0 for ham and 1 for spam.
- results/eda.csv summarizes training data. eda1 through eda5 show class count, median characters, median words, digits and exclamation marks. SVGs regenerate from the notebook. JPGs are report illustrations.
- results/model.json contains the reference TF-IDF weights, log likelihood ratios and log prior odds. Demo.html uses the same weights. Unknown words have no weight. With no recognized terms the demo asks for more text, while the evaluation uses the class prior.

## Live demo talking points
Start with the class reminder. Explain that ham means legitimate. Try the prize offer, then change the words. The model combines evidence from recognized terms rather than enforcing a list of forbidden words. Show the confusion matrix. Of 115 alerts, 113 were correct (precision). Of 128 real spam messages, 113 were found (recall). The other 15 were missed. These numbers describe SMS only. No live demonstration has been delivered on your behalf.

## Sources
Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
https://archive.ics.uci.edu/dataset/228/sms+spam+collection
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . The cleaned copy normalizes case and whitespace and removes duplicate messages. The original archive is unchanged.
Almeida, Hidalgo & Yamakami (2011). Contributions to the Study of SMS Spam Filtering. https://doi.org/10.1145/2034691.2034742
Reference: Labonne & Moran, Spam-T5, https://github.com/jpmorganchase/llm-email-spam-detection . The supplied project inspired the SMS loading, TF-IDF and MultinomialNB choices. The implementation, split and scores here are independent. Follow course rules for acknowledging code and AI assistance.
