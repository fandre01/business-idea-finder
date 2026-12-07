---
title: Business Idea and Location Finder
emoji: 📍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Find a business idea that fits your skills, and where to open it
---

# Business Idea & Location Finder

For people who want to start a business but have no specific passion.
Rate your skills and your money plan; get the business ideas that fit you, with a LIVE
loan-risk prediction, the market gap in your state or county, and growth.

- **Data (7 public sources):** SBA 7(a) loans (479,000 loans, 2010-2019), Census CBP, BDS, ACS,
  ACS PUMS (1.5 million workers), O*NET skills, BLS QCEW.
- **Models:** XGBoost loan-risk classifier (tested on later years it never saw), XGBoost Poisson
  market-gap model, skill-match recommender (cosine similarity), k-means county groups, XGBoost
  county success model with SHAP.
- **Honest limits:** related, not cause. The models are a starting point for research, not a promise.

Made by Fabrice Andre, BYU-Idaho, Data Science senior project.
