# AI-Powered Supply Chain Risk Intelligence
### Supplier risk prediction + demand forecasting

A beginner-friendly end-to-end data science portfolio project. It combines:
1. **Supplier risk classification** – predicts Low / Medium / High supplier risk using a Random Forest classifier.
2. **Demand forecasting** – predicts weekly demand for a selected product category using lag features, rolling averages, calendar features and a Random Forest regressor.
3. **Streamlit dashboard** – explores risk patterns, scores a hypothetical supplier and displays future demand estimates.

> **Data notice:** both CSV files are synthetic, generated for demonstration and learning. They are not real supplier records and should not be used for real procurement decisions.

## Project structure
```text
AI_Supply_Chain_Risk_Intelligence/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── supplier_risk_data.csv
│   └── weekly_demand.csv
├── models/                 # trained model files are generated here (not committed)
└── src/
    └── pipeline.py
```

## 1. Run locally (Windows / VS Code)
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted project folder in VS Code (`File > Open Folder`).
4. Open Terminal > New Terminal.
5. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```
6. Activate it:
   ```powershell
   .venv\Scripts\activate
   ```
7. Install packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
8. Train both models:
   ```powershell
   python train.py
   ```
9. Start the dashboard:
   ```powershell
   streamlit run app.py
   ```
10. Streamlit opens the dashboard in your browser. If it does not, copy the Local URL shown in the terminal (usually `http://localhost:8501`).

## 2. How the models work
### Risk prediction
- Inputs: supplier tier, region, product category, lead time, defect rate, inventory cover, demand volatility, weather risk, geopolitical risk, financial health and on-time delivery.
- Target: Low / Medium / High risk level.
- Model: preprocessing pipeline (one-hot encoding + scaling) and Random Forest classifier.
- A holdout classification report is written to `models/risk_metrics.txt`.

### Demand forecasting
- Weekly synthetic demand history is generated for five product categories.
- Features include week, month, trend index, previous week's demand, demand four weeks earlier and previous four-week average.
- Model: Random Forest regression.
- The app recursively predicts the selected forecast horizon.

## 3. Upload the project to GitHub
1. Sign in at https://github.com/ and click **New** (or the `+` icon > **New repository**).
2. Repository name: `ai-supply-chain-risk-intelligence`.
3. Add a short description, e.g. `AI-based supplier risk prediction and weekly demand forecasting dashboard`.
4. Choose **Public** if you want recruiters to view it (or Private if preferred).
5. Do not select “Add a README” because this project already contains one.
6. Click **Create repository**.
7. In VS Code, open the extracted project folder and select **Terminal > New Terminal**.
8. Run these commands one by one (replace `YOUR-USERNAME` only if using the remote command shown):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: supply chain risk intelligence project"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/ai-supply-chain-risk-intelligence.git
   git push -u origin main
   ```
9. Refresh your GitHub repository page. Your files should appear.

### If Git is not installed
Install Git for Windows from https://git-scm.com/download/win, then close and reopen VS Code. Check:
```bash
git --version
```
If Git asks you to sign in, complete the browser authentication prompt.

### Alternative: upload using the GitHub website
1. Open your new repository.
2. Select **Add file > Upload files**.
3. Drag the extracted project files/folders into the upload area.
4. Wait for upload, enter commit message `Upload supply chain risk intelligence project`, then click **Commit changes**.
5. For a project with multiple files, Git commands are generally more reliable.

## 4. Suggested GitHub project description
AI-powered supply chain risk intelligence platform combining machine-learning supplier risk classification and weekly demand forecasting. Includes a Streamlit dashboard, synthetic datasets, model training pipeline and setup instructions.

## 5. Resume bullet (edit to reflect your actual work)
**AI-Powered Supply Chain Risk Intelligence | Python, Pandas, Scikit-learn, Streamlit**
- Built a machine-learning application to classify supplier risk into Low, Medium and High categories using operational, financial and disruption indicators.
- Developed a weekly demand forecasting pipeline using historical demand, lag variables and rolling averages.
- Created an interactive Streamlit dashboard for risk exploration, supplier scoring and demand forecast visualization.

## Limitations and next improvements
- Synthetic data is used; model performance on real supply-chain data may differ substantially.
- The forecast is a learning baseline, not a production-grade forecasting system.
- Future enhancements: ingest real supplier and logistics data, add explainability (SHAP), model monitoring, forecast confidence intervals, and alert notifications.
