# Submission & deployment guide (BITS WILP ML Assignment 2)

Use this checklist after the code in this folder works locally (`python train_models.py` then `streamlit run app.py`).

---

## 1. Initialize Git and push to GitHub

On your machine (PowerShell), inside `ml-assignment-2`:

```powershell
git init
git add app.py train_models.py requirements.txt README.md SUBMISSION.md test_data.csv model .gitignore
git commit -m "Add Dry Bean classifiers, Streamlit app, and evaluation artifacts"
```

Create an empty GitHub repository named **`ml-assignment-2`** under [naveen291024](https://github.com/naveen291024)  
(use https://github.com/new — leave “Add a README” **unchecked**), then:

```powershell
git branch -M main
git remote add origin https://github.com/naveen291024/ml-assignment-2.git
git push -u origin main
```

Make **several meaningful commits** over time if you still edit files (data prep → models → app → README). Course staff may review commit history.

---

## 2. Deploy on Streamlit Community Cloud (free)

1. Open https://streamlit.io/cloud  
2. Sign in with the **same GitHub** account  
3. **New app** → select your repository → branch `main` → Main file path: `app.py`  
4. Click **Deploy**  
5. Wait until the app URL opens without errors  

Update the Streamlit URL placeholder in `README.md`.

**If deploy fails:** check the Cloud logs. Missing packages → fix `requirements.txt`. Missing `model/*.joblib` → ensure those files were pushed to GitHub (they are required so the app does not retrain on Cloud).

---

## 3. BITS Virtual Lab screenshot (1 mark)

1. Log into BITS Virtual Lab  
2. Clone or copy this project, install requirements, run:

   ```bash
   python train_models.py
   # and/or
   streamlit run app.py
   ```

3. Take **ONE** clear screenshot showing execution on the Lab (training output table and/or the Streamlit UI in the Lab browser)  
4. Keep that image for the PDF  

If Lab access fails, email support as instructed in the assignment brief.

---

## 4. Build the single PDF (mandatory order)

Create **one PDF** containing, in this order:

1. **GitHub repository link** (clickable)  
2. **Live Streamlit app link** (clickable; must open the interactive app)  
3. **Screenshot** of assignment execution on BITS Virtual Lab  
4. **Full README.md content** (sections a–d, including both tables)

---

## 5. Final checklist before upload

- [ ] GitHub repo link works; contains `app.py`, `requirements.txt`, `README.md`, `test_data.csv`, and `model/`  
- [ ] Streamlit app link opens and loads without errors  
- [ ] App has: CSV upload, model dropdown, metrics, confusion matrix / classification report  
- [ ] README comparison + observation tables filled with your real metrics  
- [ ] BITS Lab screenshot included  
- [ ] README text also pasted into the PDF  
- [ ] PDF link order matches the assignment  

---

## Quick local verification

```powershell
pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

Upload `test_data.csv` in the app and switch models in the dropdown to confirm metrics and the confusion matrix appear.
