# My Senior Project: Where Should I Open My Business?

**Fabrice Andre | Data Science | BYU-Idaho**

---

## 1. The question

Which type of business does best in each U.S. county?

I want to help people choose a good place to open a business, using real data and not guesses.

---

## 2. The data

I use open data from the U.S. Census Bureau. I have three sources:

| Source | What it gives me | Status |
|---|---|---|
| **BDS** (Business Dynamics Statistics) | How many businesses open and close, and how many jobs are added or lost | Loaded with Polars |
| **CBP** (County Business Patterns) | Number of businesses, employees and pay | Downloaded |
| **ACS** (American Community Survey) | Income, population, age, race, foreign-born people | Downloaded |

Today I show the **BDS** data.

---

## 3. BDS table in numbers

- **2,791,556 rows**
- **29 columns** in the file (I use 13 of them)
- **Years:** 1978 to 2023
- **Counties:** 3,194
- **Industry sectors:** 19
- **One row =** one county + one industry + one year

---

## 4. The columns I need

### Keys (to find and join rows)
| Column | Meaning |
|---|---|
| `county_fips` | County code, 5 characters (state + county). I made this one. |
| `st` | State code |
| `cty` | County code |
| `sector` | Industry (NAICS code) |
| `year` | Year |

### Size (how big is the industry in this county)
| Column | Meaning |
|---|---|
| `firms` | Number of firms |
| `estabs` | Number of establishments (places of business) |
| `emp` | Number of jobs |

### Success (what I want to predict)
| Column | Meaning | Better when |
|---|---|---|
| `estabs_entry_rate` | Percent of new businesses | Higher |
| `estabs_exit_rate` | Percent of businesses that closed | **Lower** |
| `job_creation_rate` | Percent of jobs added | Higher |
| `job_destruction_rate` | Percent of jobs lost | Lower |
| `net_job_creation_rate` | Jobs added minus jobs lost, in percent | **Higher** |

---

## 5. Problems I found in the data

1. **Hidden values.** The Census hides small numbers to protect privacy. It writes `D` (hidden) or `N` (not available) in the file. I changed both to missing values (null).
2. **Missing values by column:**

| Column group | Missing |
|---|---|
| Size (`firms`, `estabs`, `emp`) | 13.5% |
| Entry and exit rates | 44% |
| Job creation and destruction rates | 21% |

3. **My first load was wrong.** The rate columns loaded as text because of the `N` code. After I fixed it, they became numbers (`Float64`).
4. **County codes must be text.** If they become numbers, `01001` turns into `1001` and the joins break.

---

## 6. Important idea

My project shows what is **related** to success. It does **not** prove what **causes** success.

---

## 7. What I will do next

1. Clean the BDS, CBP and ACS tables
2. Join them by county and industry
3. Make a success score (low closings, high job growth)
4. Explore with plots
5. Train machine learning models (random forest, XGBoost, clustering)
6. Build a web app: pick a state and an industry, and see the best counties

---

## 8. Tools

Python, **Polars** (data), scikit-learn and XGBoost (machine learning), Plotly (plots), Shiny for Python (app).

---

## How to show the columns in class

```bash
python src/show_columns.py
```
