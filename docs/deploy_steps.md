# How to put the app online (free)

The folder `deploy/` is a ready copy of the app (about 80 MB: the DuckDB warehouse is most of it).

**Rebuild the folder any time** (after the data or the app changes):
```
python src/pipeline.py --deploy
```
(or only `python src/build_deploy.py` if the pipeline already ran)

**Big files:** Hugging Face needs "Git LFS" for files bigger than 10 MB. When you upload with the
web page (Add file > Upload files), it handles this for you. The warehouse is about 74 MB.

---

## Option A: Hugging Face Spaces (my first choice)

Free. You get a public link you can put on your resume.

1. Go to **huggingface.co** and make a free account (you do this, I cannot).
2. Click your picture, then **New Space**.
3. Fill in:
   - **Space name:** `business-location-finder`
   - **SDK:** **Docker** (choose "Blank")
   - **Hardware:** the free one (CPU basic)
   - **Visibility:** Public
4. Open the **Files** tab of your new Space, click **Add file**, then **Upload files**.
5. Open the `deploy/` folder on your computer. Select **everything inside it** and drag it in.
   Make sure these are uploaded, with their folders:
   - `Dockerfile`, `README.md`, `requirements.txt`, `app.py`, `.dockerignore`
   - `src/` (5 files), `data/gold/warehouse.duckdb`, `data/gold/predictions.parquet`
   - `models/sba_risk_model.joblib` (the loan risk model)
   - Do **not** upload a `.env` file. (There is none inside `deploy/`.)
6. Click **Commit**. The Space starts to build. This takes a few minutes. Open the **Logs** to watch.
7. Your link will be: `https://huggingface.co/spaces/YOUR_USERNAME/business-location-finder`

Good to know:
- Free Spaces usually go to sleep when nobody visits. The first visit after that is slow (it wakes up).
- If the build fails, open **Logs**, copy the last red lines, and show them to me.

---

## Option B: shinyapps.io (no Docker)

Free plan has a limit of active hours each month.

1. Make a free account at **shinyapps.io** (you do this).
2. In the site, open **Account > Tokens**, and copy the command it shows for your token.
3. In PowerShell (in the project folder):
```
pip install rsconnect-python
rsconnect add --account YOUR_ACCOUNT --name shinyapps --token YOUR_TOKEN --secret YOUR_SECRET
rsconnect deploy shiny deploy/ --name shinyapps --title business-location-finder
```
(If a command is different, follow the shinyapps.io Python guide. They change it sometimes.)

---

## Before you share the link

- [ ] Open the link. In **Idea Finder**, move the skill sliders and check the top 10 changes.
- [ ] Click an idea: the **deep dive** must show the SHAP chart and the "what if" chart.
- [ ] Open **Models & pipeline**: the tables must not be empty.
- [ ] In **Find counties**, try 3 different states and industries.
- [ ] Ask the assistant 3 questions (it runs in free basic mode online).
- [ ] Read the "Please read" box. It must be there.
- [ ] Add the link to your resume and to the top of your README.

## About the chatbot online

The online app uses the **free assistant** (no key, no cost). The Claude AI package is not in
`deploy/requirements.txt` on purpose. Never upload your API keys to a public place.
