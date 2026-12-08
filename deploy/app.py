"""
app.py - the web app (Shiny for Python): "Business Idea & Location Finder".

FOR WHO?
    A person who wants to start a business (for example a new business graduate) but has
    NO specific passion. The app helps them find an idea that fits THEM, is SAFER, has
    ROOM in the market, and is GROWING - with real government data and live ML.

THE 5 TABS
    1. Idea Finder     the person rates their skills + money plan -> top 10 ideas (LIVE ML)
    2. Idea deep dive  one idea: why the risk (SHAP), "what if" loan sizes, where it is missing
    3. Find counties   the original tool: best counties for a sector (success score)
    4. Ask the assistant  a chatbot that answers only from this project's data
    5. Models & pipeline  how good the models are, data quality, load log, pipeline runs

WHERE THE DATA COMES FROM
    The app reads the DuckDB warehouse (data/gold/warehouse.duckdb, a star schema) with SQL,
    and the loan risk model (models/sba_risk_model.joblib). Everything is built by
    src/pipeline.py. The app never changes the data (read-only).

How to run (from the project folder):
    shiny run app/app.py
Then open http://127.0.0.1:8000
"""
import asyncio
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw plots without a window (needed for a web app)
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from shiny import App, reactive, render, ui

# ---------------------------------------------------------------------------
# 1. LOAD EVERYTHING ONCE, when the app starts
# ---------------------------------------------------------------------------
# This file lives in 2 places: app/app.py (my project) and deploy/app.py (the online copy).
# The main folder is the one with the data/ folder inside.
_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE if (_HERE / "data").exists() else _HERE.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from chatbot import ai_is_available, make_assistant  # noqa: E402
from config import PREDICTIONS_FILE, RISK_MODEL, WAREHOUSE_DB  # noqa: E402
from idea_engine import DEFAULT_PROFILE, IdeaEngine  # noqa: E402
from skill_match import GROUPS  # noqa: E402

engine = IdeaEngine(WAREHOUSE_DB, RISK_MODEL)
data = pl.read_parquet(PREDICTIONS_FILE)          # for the "Find counties" tab

STATES = sorted(data["state_name"].unique().to_list())
INDUSTRIES = sorted(data["sector_name"].unique().to_list())
STATE_CODES = dict(engine.sql("""
    SELECT DISTINCT s.state_code, s.state_name FROM dim_state s
    JOIN v_state_idea_market v USING (state_code) ORDER BY s.state_name""").iter_rows())
IDEA_CHOICES = dict(engine.ideas.sort("title").select("naics4", "title").iter_rows())

BLUE, RED, GREY, GREEN = "#2874a6", "#c0392b", "#95a5a6", "#27ae60"

# Two cards side by side on a big screen, one under the other on a phone or small window
SIDE_BY_SIDE = {"sm": [12, 12], "xl": [6, 6]}
PART_COLORS = {"fit": "#2874a6", "safety": "#27ae60", "opportunity": "#e67e22", "growth": "#8e44ad"}

CHAT_GREETING = (
    "Hi! I answer questions about where to open a business, using only the data in this app. "
    "Try:\n\n"
    "- *What are the best counties in Idaho for a restaurant?*\n"
    "- *Tell me about Ada County, Idaho.*\n"
    "- *Which industries close the most?*\n\n"
    + ("" if ai_is_available() else
       "*Basic mode: I understand simple questions. Write the full state name, like Idaho.*\n\n")
    + "I am a guide, not a promise. I do not give financial or legal advice."
)


def money(x):
    return "-" if x is None else f"${x:,.0f}"


def short_county(name):
    return name.split(", ")[0] if name else name


def short_title(title, length=48):
    """Some official industry names are very long. Cut them for tables and boxes."""
    return title if len(title) <= length else title[: length - 1].rstrip(" ,") + "…"


# Charts get a simpler layout on a phone: shorter labels, legend on top, horizontal bars.
NARROW_PX = 520


def is_narrow(session, output_id):
    """True when this chart is drawn in a small box (a phone, or a very small window)."""
    width = session.clientdata.output_width(output_id)
    return width is not None and width < NARROW_PX


# ---------------------------------------------------------------------------
# 2. THE PAGE
# ---------------------------------------------------------------------------
skill_sliders = [ui.input_slider(f"skill_{i}", g, min=1, max=5, value=3, step=1, ticks=False)
                 for i, g in enumerate(GROUPS)]

finder_tab = ui.nav_panel(
    "Idea Finder",
    ui.layout_sidebar(
        ui.sidebar(
            ui.h5("Find a business idea that fits YOU"),
            ui.accordion(
                ui.accordion_panel(
                    "1. Where?",
                    ui.input_select("state", "State", STATE_CODES, selected="ID"),
                    ui.input_select("county", "County (optional)", {"": "Whole state"}),
                ),
                ui.accordion_panel(
                    "2. Your skills (1 = weak, 5 = strong)",
                    ui.p("No passion needed. Be honest: what are you GOOD at?", class_="small text-muted"),
                    *skill_sliders,
                ),
                ui.accordion_panel(
                    "3. Your money plan",
                    ui.input_numeric("loan", "Loan you plan to get ($)", value=150_000, min=5_000,
                                     max=5_000_000, step=10_000),
                    ui.input_numeric("jobs", "Jobs you will create (with you)", value=3, min=1, max=200),
                    ui.input_select("age", "Your business will be", {
                        "startup": "A new start (not open yet)",
                        "new (under 2 years)": "Open less than 2 years",
                        "existing": "Already open 2+ years",
                        "buying a business": "Buying an existing business"}),
                    ui.input_select("owner", "Owner type", {
                        "individual": "Just me (sole owner)", "corporation": "A company (LLC / corp.)",
                        "partnership": "Partners"}),
                    ui.input_checkbox("franchise", "It is a franchise", False),
                    ui.input_checkbox("credit_line", "Line of credit (not a normal loan)", False),
                    ui.input_checkbox("collateral", "I can give collateral (house, equipment)", True),
                ),
                ui.accordion_panel(
                    "4. What matters most to you?",
                    ui.input_slider("w_fit", "Fits my skills", 0, 100, 35, step=5),
                    ui.input_slider("w_safety", "Low risk of failure", 0, 100, 30, step=5),
                    ui.input_slider("w_opportunity", "Few competitors (market gap)", 0, 100, 20, step=5),
                    ui.input_slider("w_growth", "Growing industry", 0, 100, 15, step=5),
                ),
                open=["1. Where?", "2. Your skills (1 = weak, 5 = strong)"],
            ),
            ui.input_checkbox("hide_budget", "Hide ideas that usually need 2x+ my loan", False),
            width=340,
        ),
        ui.tags.style(".shiny-data-grid td, .shiny-data-grid th { white-space: nowrap !important; }"),
        ui.output_ui("welcome"),
        ui.output_ui("finder_boxes"),
        ui.card(
            ui.card_header("Your top 10 business ideas (click a row to see the deep dive)"),
            ui.output_data_frame("ideas_table"),
        ),
        ui.card(
            ui.card_header("What makes each score"),
            ui.output_plot("score_parts", height="380px"),
        ),
        ui.card(
            ui.card_header("How the score is made (and what it can NOT do)"),
            ui.tags.ul(
                ui.tags.li(ui.tags.b("Fit: "), "your skills vs the skills used in this industry "
                           "(O*NET skills x 1.5 million real workers from the Census PUMS survey). "
                           "Cosine similarity, 0-100."),
                ui.tags.li(ui.tags.b("Safety: "), "100 minus the risk rank. The risk is a LIVE prediction from "
                           "an XGBoost model trained on 479,000 real SBA loans (2010-2019): the chance the loan "
                           "is not paid back within 7 years, for YOUR state, loan, jobs and plan."),
                ui.tags.li(ui.tags.b("Opportunity: "), "how many businesses exist vs how many a model expects "
                           "for the people and economy of your state or county (Census CBP 2023)."),
                ui.tags.li(ui.tags.b("Growth: "), "job growth of the sector in your state, end of 2023 to end of "
                           "2025 (BLS QCEW)."),
                ui.tags.li("The loan risk model ranks loans better than the industry average (ROC-AUC 0.65 vs "
                           "0.59 on 2017-2019 loans it never saw), but it is far from perfect. Owner skill, "
                           "location and luck matter a lot. Use this as a starting point for research."),
                ui.tags.li("SBA data only has businesses that GOT a loan. 'Not paid back' is not exactly the "
                           "same as 'closed'. Related is not cause."),
            ),
        ),
    ),
)

deep_tab = ui.nav_panel(
    "Idea deep dive",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("idea", "Business idea", IDEA_CHOICES, selected="7225"),
            ui.p("Your answers from the Idea Finder tab are used here too (state, loan, skills ...).",
                 class_="small text-muted"),
            width=320,
        ),
        ui.output_ui("deep_boxes"),
        ui.layout_columns(
            ui.card(ui.card_header("Why this risk? (SHAP: what pushes YOUR risk up or down)"),
                    ui.output_plot("shap_plot", height="330px")),
            ui.card(ui.card_header("What if I borrow more or less?"),
                    ui.output_plot("what_if_plot", height="330px")),
            col_widths=SIDE_BY_SIDE,
        ),
        ui.card(ui.card_header(ui.output_text("counties_title", inline=True)),
                ui.output_data_frame("gap_counties")),
        ui.card(ui.card_header("Skills this idea needs (compared with other ideas) vs your skills"),
                ui.output_plot("skills_plot", height="320px")),
    ),
)

# --- The original tool (sector-level success score by county) ---
counties_tab = ui.nav_panel(
    "Find counties",
    ui.layout_sidebar(
        ui.sidebar(
            ui.h4("Where should I open my business?"),
            ui.input_select("c_state", "1. Choose a state", STATES, selected="Idaho"),
            ui.input_select("c_industry", "2. Choose an industry", INDUSTRIES, selected="Food & Lodging"),
            ui.input_radio_buttons("rank_by", "3. Rank counties by", {
                "actual": "What really happened (2019-2023)", "predicted": "What my model expects"}),
            ui.input_slider("top_n", "How many counties to show", min=5, max=25, value=10),
            ui.hr(),
            ui.p("Data: U.S. Census Bureau (BDS, CBP, ACS) 2019-2023, and BLS (QCEW) up to 2025.",
                 class_="text-muted small"),
            width=320,
        ),
        ui.output_ui("headline"),
        ui.card(ui.card_header("Best counties"), ui.output_data_frame("table")),
        ui.card(ui.card_header("Score of the top counties"), ui.output_plot("chart", height="360px")),
        ui.card(
            ui.card_header("Please read: what this tab can and cannot do"),
            ui.tags.ul(
                ui.tags.li("The score mixes two things: businesses that stay open, and jobs that grow. "
                           "A score of 90 means: better than 90% of U.S. counties for this industry."),
                ui.tags.li("This shows what is RELATED to success. It does NOT prove what CAUSES it."),
                ui.tags.li("The closing rate is per year. It is not a 5-year survival rate."),
                ui.tags.li("Only counties with 20 or more businesses in the industry are included."),
                ui.tags.li("My model explains only a small part of success (R2 about 0.16 on states it had "
                           "never seen). Use it as a GUIDE, not a promise."),
            ),
        ),
    ),
)

chat_tab = ui.nav_panel("Ask the assistant", ui.chat_ui("chat", greeting=CHAT_GREETING))

pipeline_tab = ui.nav_panel(
    "Models & pipeline",
    ui.output_ui("pipeline_boxes"),
    ui.layout_columns(
        ui.card(ui.card_header("Model 1 - Loan risk (classification), tested on 2017-2019 loans"),
                ui.output_data_frame("risk_scores"),
                ui.p("ROC-AUC: 0.5 = coin flip, 1 = perfect. PR-AUC: compare with the failure rate "
                     "(a coin flip gets the failure rate). Brier: smaller is better. "
                     "Leakage found and removed: the loan LENGTH is changed by the SBA after a loan "
                     "fails (with it, ROC-AUC was a fake 0.935).", class_="small text-muted")),
        ui.card(ui.card_header("Calibration: when the model says X%, how many really failed?"),
                ui.output_plot("calibration_plot", height="300px")),
        col_widths=SIDE_BY_SIDE,
    ),
    ui.layout_columns(
        ui.card(ui.card_header("Model 2 - Market gap (Poisson count regression)"),
                ui.output_data_frame("gap_scores"),
                ui.p("Deviance: smaller is better. Every county is predicted by a model that never saw "
                     "its state (5 folds).", class_="small text-muted")),
        ui.card(ui.card_header("Model 3 - County success (regression), tested on unseen states"),
                ui.output_data_frame("success_scores")),
        col_widths=SIDE_BY_SIDE,
    ),
    ui.card(ui.card_header("Last pipeline run (Prefect): every step and its time"),
            ui.output_data_frame("runs_table")),
    ui.layout_columns(
        ui.card(ui.card_header("Data quality checks (pandera + my rules), latest results"),
                ui.output_data_frame("dq_table")),
        ui.card(ui.card_header("Load log: what data I have, and when it arrived (bronze layer)"),
                ui.output_data_frame("load_table")),
        col_widths=SIDE_BY_SIDE,
    ),
    ui.card(ui.card_header("The warehouse: a star schema in DuckDB"),
            ui.layout_columns(
                ui.tags.pre(
                    "                 dim_state\n"
                    "                     |\n"
                    "  dim_sector --- dim_county --- fact_market --- dim_industry --- fact_sba_loan\n"
                    "       \\              |                                (skills + SBA facts)\n"
                    "        \\--- fact_county_sector\n\n"
                    "FACT tables = things measured (a loan, a count).\n"
                    "DIMENSION tables = who / what / where.\n"
                    "Foreign keys: the database REFUSES a fact that points to a\n"
                    "county or industry that does not exist.",
                    style="font-size: 12px;"),
                ui.output_data_frame("table_sizes"),
                col_widths={"sm": [12, 12], "lg": [7, 5]},
            )),
)

# --- About: for visitors who open the public link for the first time ---
about_tab = ui.nav_panel(
    "About",
    ui.layout_columns(
        ui.card(
            ui.card_header("What is this app?"),
            ui.p("Many people want to start a business but have no passion area. This app helps them find "
                 "a business IDEA that fits their skills, is safer, has room in the market and is growing, "
                 "and shows WHERE it is missing. It uses public government data and machine learning."),
            ui.tags.b("How to use it (2 minutes)"),
            ui.tags.ol(
                ui.tags.li("Idea Finder: choose your state (and a county, if you want)."),
                ui.tags.li("Rate your skills from 1 to 5. Be honest."),
                ui.tags.li("Set your money plan: loan size, jobs, new start or buying a business."),
                ui.tags.li("Click an idea in your top 10 to see why it has that risk, what happens if you "
                           "borrow more or less, and which counties are missing this business."),
            ),
        ),
        ui.card(
            ui.card_header("What is inside"),
            ui.tags.ul(
                ui.tags.li(ui.tags.b("Data: "), "478,951 SBA small business loans (2010-2019), U.S. Census "
                           "(CBP, BDS, ACS, and PUMS with 1.55 million workers), BLS job growth and O*NET skills."),
                ui.tags.li(ui.tags.b("Pipeline: "), "bronze, silver and gold layers, 73 data quality checks, "
                           "Prefect and a DuckDB star schema."),
                ui.tags.li(ui.tags.b("Models: "), "XGBoost loan risk (tested on 2017-2019 loans it never saw), "
                           "a Poisson market gap model, skill match (cosine similarity) and k-means county types."),
                ui.tags.li(ui.tags.b("Explanations: "), "SHAP shows what pushes YOUR risk up or down."),
            ),
        ),
        col_widths=SIDE_BY_SIDE,
    ),
    ui.card(
        ui.card_header("Please read: what this app can NOT do"),
        ui.tags.ul(
            ui.tags.li("It is a starting point for research, not financial or legal advice."),
            ui.tags.li("SBA data only has businesses that GOT a loan. The patterns are related, not causes."),
            ui.tags.li("The risk model ranks ideas (ROC-AUC 0.65). It can not say if ONE business will fail."),
            ui.tags.li("No race, sex or age data is used. The app does not save your answers."),
        ),
    ),
    ui.p("Senior project by Fabrice Andre, data science student, Brigham Young University-Idaho (Fall 2026). "
         "Advisor: J. Hathaway.", class_="text-muted small"),
)

app_ui = ui.page_navbar(
    finder_tab, deep_tab, counties_tab, chat_tab, pipeline_tab, about_tab,
    id="tabs", title="Business Idea & Location Finder",
    window_title="Business Idea & Location Finder",
    navbar_options=ui.navbar_options(bg="#14213D", theme="dark"),
    footer=ui.div("Educational project, not financial advice. Data: U.S. Small Business Administration, "
                  "U.S. Census Bureau, Bureau of Labor Statistics, O*NET.",
                  class_="text-muted small text-center py-3"),
)


# ---------------------------------------------------------------------------
# 3. THE LOGIC
# ---------------------------------------------------------------------------
def server(input, output, session):

    # ================= Shared: the person's answers =================
    @reactive.calc
    def profile():
        return {
            "state_code": input.state(),
            "county_fips": input.county() or None,
            "skills": {g: input[f"skill_{i}"]() for i, g in enumerate(GROUPS)},
            "loan_amount": float(input.loan() or DEFAULT_PROFILE["loan_amount"]),
            "jobs": float(input.jobs() or 1),
            "business_age": input.age(),
            "business_type": input.owner(),
            "is_franchise": int(input.franchise()),
            "is_line_of_credit": int(input.credit_line()),
            "has_collateral": int(input.collateral()),
            "weights": {"fit": input.w_fit(), "safety": input.w_safety(),
                        "opportunity": input.w_opportunity(), "growth": input.w_growth()},
        }

    @reactive.calc
    def scored():
        table = engine.score_ideas(profile())   # LIVE ML: the risk model runs here for 169 ideas
        if input.hide_budget():
            table = table.filter(pl.col("budget_ok"))
        return table

    @reactive.calc
    def top10():
        return scored().head(10)

    # When the state changes: load its counties
    @reactive.effect
    @reactive.event(input.state)
    def _load_counties():
        rows = engine.sql("""
            SELECT county_fips, county_name FROM dim_county
            WHERE state_code = ? AND county_fips IN (SELECT DISTINCT county_fips FROM fact_market)
            ORDER BY county_name""", [input.state()])
        choices = {"": "Whole state", **{f: short_county(n) for f, n in rows.iter_rows()}}
        ui.update_select("county", choices=choices, selected="")

    # ================= Tab 1: Idea Finder =================
    @render.ui
    def welcome():
        """A 'start here' hint for new visitors, until they move the skill sliders."""
        if len(set(profile()["skills"].values())) > 1:
            return None
        return ui.div(
            ui.tags.b("Start here: "),
            "move the skill sliders in the side panel (1 = weak, 5 = strong). On a phone, tap › at the "
            "top to open it. Right now all your skills are the same, so every idea gets Fit 50. Then open "
            "'3. Your money plan' and set your loan. Your top 10 changes every time you change an answer.",
            class_="alert alert-info", role="status",
        )

    @render.ui
    def finder_boxes():
        table = top10()
        if table.height == 0:
            return ui.p("No idea fits these filters. Try a bigger loan or untick the budget filter.")
        best = table.row(0, named=True)
        place = STATE_CODES.get(input.state(), input.state())
        return ui.layout_columns(
            ui.value_box("Best idea for you", ui.span(short_title(best["title"], 60), style="font-size: 1.4rem"),
                         f"Score {best['score']:.0f} / 100"),
            ui.value_box("Your predicted risk (7 years)", f"{best['risk']:.1f}%",
                         f"{best['risk_vs_average']:.1f}x the average SBA loan"),
            ui.value_box("Skill fit", f"{best['fit']:.0f} / 100", f"Searching in {place}"),
            col_widths={"sm": [12, 6, 6], "xl": [6, 3, 3]},
        )

    @render.data_frame
    def ideas_table():
        table = top10().with_row_index("Rank", offset=1)
        shown = table.select(
            "Rank",
            pl.col("title").map_elements(short_title, return_dtype=pl.Utf8).alias("Business idea"),
            pl.col("score").round(0).cast(pl.Int64).alias("Score"),
            pl.col("fit").round(0).cast(pl.Int64).alias("Fit"),
            pl.col("risk").round(1).alias("Your risk (%)"),
            pl.col("safety").round(0).cast(pl.Int64).alias("Safety"),
            pl.col("opportunity").round(0).cast(pl.Int64).alias("Opportunity"),
            pl.col("growth").round(0).cast(pl.Int64).alias("Growth"),
            pl.col("median_startup_loan").map_elements(money, return_dtype=pl.Utf8).alias("Typical start loan"),
            pl.when(pl.col("budget_ok")).then(pl.lit("yes")).otherwise(pl.lit("needs more"))
            .alias("My loan is enough?"),
            (pl.col("self_employed_share") * 100).round(0).cast(pl.Int64).alias("Owners (%)"),
        )
        return render.DataGrid(shown.to_pandas(), width="100%", height="auto", selection_mode="row")

    # Click a row -> open the deep dive for that idea
    @reactive.effect
    def _open_deep_dive():
        selection = ideas_table.cell_selection()
        rows = list(selection.get("rows", [])) if selection else []
        if rows:
            naics4 = top10()["naics4"][rows[0]]
            ui.update_select("idea", selected=naics4)
            ui.update_navs("tabs", selected="Idea deep dive")

    # When the best idea changes, show it in the deep dive too
    last_top = reactive.value(None)

    @reactive.effect
    def _follow_top_idea():
        table = top10()
        if table.height and table["naics4"][0] != last_top.get():
            last_top.set(table["naics4"][0])
            ui.update_select("idea", selected=table["naics4"][0])

    @render.plot
    def score_parts():
        table = top10()
        fig, ax = plt.subplots(layout="constrained")
        if table.height == 0:
            ax.axis("off")
            return fig
        narrow = is_narrow(session, "score_parts")
        weights = profile()["weights"]
        total = sum(weights.values()) or 1
        # On a phone: rank + a short name (the table above has the full names)
        names = [f"{i}. {short_title(t, 16)}" if narrow else short_title(t, 45)
                 for i, t in enumerate(table["title"].to_list(), start=1)][::-1]
        left = np.zeros(len(names))
        for part, color in PART_COLORS.items():
            values = (table[part].to_numpy() * weights[part] / total)[::-1]
            ax.barh(names, values, left=left, color=color, label=part.capitalize())
            left += values
        for i, v in enumerate(left):
            ax.text(v + 0.5, i, f"{v:.0f}", va="center", fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Final score (0-100)" if narrow else "Final score (each color = one part, after your weights)")
        # Legend above the chart, so it never covers a bar (Shiny uses "tight" layout, which makes room for it)
        # (on a phone: 2 rows, lined up with the right edge so nothing is cut)
        ax.legend(loc="lower right" if narrow else "lower center", bbox_to_anchor=(1.0 if narrow else 0.5, 1.0),
                  ncol=2 if narrow else 4, fontsize=8, frameon=False, handlelength=1.2, columnspacing=0.8)
        ax.tick_params(axis="y", labelsize=8)
        return fig

    # ================= Tab 2: Idea deep dive =================
    @reactive.calc
    def idea_row():
        table = engine.score_ideas(profile())
        row = table.filter(pl.col("naics4") == input.idea())
        return row.row(0, named=True) if row.height else None

    @render.ui
    def deep_boxes():
        row = idea_row()
        if row is None:
            return ui.p("Choose an idea.")
        return ui.layout_columns(
            ui.value_box("Your predicted risk", f"{row['risk']:.1f}%",
                         f"Same plan, average idea: {engine.base_rate * 100:.1f}%"),
            ui.value_box("Real SBA loans in this idea", f"{row['loans']:,}",
                         f"{row['failure_rate'] * 100:.1f}% not paid back within 7 years"),
            ui.value_box("Typical start loan", money(row["median_startup_loan"]),
                         f"Typical jobs: {row['median_jobs']:.0f}"),
            ui.value_box("Run by owners", f"{row['self_employed_share'] * 100:.0f}%",
                         "of workers in this industry are self-employed"),
            col_widths={"sm": [6, 6, 6, 6], "xl": [3, 3, 3, 3]},
        )

    @render.plot
    def shap_plot():
        narrow = is_narrow(session, "shap_plot")
        shap = engine.explain_risk(profile(), input.idea()).head(8)
        fig, ax = plt.subplots(layout="constrained")
        values = shap["push"].to_list()[::-1]
        factors = shap["factor"].to_list()[::-1]
        if narrow:  # "Industry (its past failure rate)" -> "Industry"
            factors = [f.split(" (")[0] for f in factors]
        ax.barh(factors, values, color=[RED if v > 0 else BLUE for v in values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4 if narrow else 6))
        if narrow:
            ax.set_xlabel("<- lowers risk | raises risk ->\n(log-odds)", fontsize=8)
        else:
            ax.set_xlabel("<- lowers risk    raises risk ->\n(log-odds, the model's inner scale)", fontsize=9)
        ax.tick_params(axis="both", labelsize=8 if narrow else 9)
        return fig

    @render.plot
    def what_if_plot():
        amounts, risks = engine.what_if_loan(profile(), input.idea())
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(amounts, risks, color=BLUE, linewidth=2)
        ax.axhline(engine.base_rate * 100, color=GREY, linestyle="--", label="average SBA loan")
        loan = profile()["loan_amount"]
        ax.axvline(loan, color=RED, linestyle=":", label=f"your loan ({money(loan)})")
        ax.set_xscale("log")
        # Plain money labels ($10k, $100k, $1M) instead of 10^4, 10^5, 10^6
        ax.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: f"${v / 1e6:.0f}M" if v >= 1e6 else f"${v / 1e3:.0f}k"))
        ax.set_xlabel("Loan size (log scale)")
        ax.set_ylabel("Predicted risk (%)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.tick_params(axis="both", labelsize=8 if is_narrow(session, "what_if_plot") else 10)
        return fig

    @render.text
    def counties_title():
        return (f"Where in {STATE_CODES.get(input.state(), input.state())} is "
                f"'{IDEA_CHOICES.get(input.idea(), '')}' missing? (fewer businesses than expected)")

    @render.data_frame
    def gap_counties():
        rows = engine.best_counties(input.state(), input.idea())
        shown = rows.select(
            pl.col("county_name").map_elements(short_county, return_dtype=pl.Utf8).alias("County"),
            pl.col("population").cast(pl.Int64).alias("People"),
            pl.col("actual").alias("Businesses now"),
            pl.col("expected").alias("Model expects"),
            pl.col("gap").alias("Missing"),
            pl.when(pl.col("p_fewer") < 0.05).then(pl.lit("yes")).otherwise(pl.lit("no"))
            .alias("Clear shortage? (p < 0.05)"),
            pl.col("cluster_name").alias("County type"),
        )
        return render.DataGrid(shown.to_pandas(), width="100%", height="auto")

    @render.plot
    def skills_plot():
        idea = engine.ideas.filter(pl.col("naics4") == input.idea())
        skill_cols = [c for c in engine.ideas.columns if c.startswith("skill_")]
        idea_z = idea.select(skill_cols).row(0) if idea.height else [0] * len(GROUPS)
        user = np.array(list(profile()["skills"].values()), dtype=float)
        user = user - user.mean()
        x = np.arange(len(GROUPS))
        fig, ax = plt.subplots(layout="constrained")
        if is_narrow(session, "skills_plot"):
            # Phone: horizontal bars, so the 8 skill names are written one under the other
            y = x[::-1]
            ax.barh(y + 0.2, idea_z, height=0.4, color=GREY, label="This idea needs")
            ax.barh(y - 0.2, user, height=0.4, color=BLUE, label="You")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_yticks(y, [g.replace(" (hands-on)", "") for g in GROUPS], fontsize=8)
            ax.tick_params(axis="x", labelsize=8)
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8, frameon=False,
                      handlelength=1.2, columnspacing=0.8)
            return fig
        ax.bar(x - 0.2, idea_z, width=0.4, color=GREY, label="This idea needs (vs other ideas)")
        ax.bar(x + 0.2, user, width=0.4, color=BLUE, label="You (vs your own average)")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x, [g.replace(" (hands-on)", "\n(hands-on)").replace(" and ", " &\n") for g in GROUPS],
                      fontsize=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
        return fig

    # ================= Tab 3: Find counties (original tool) =================
    def selected_rows():
        score_column = "actual_score" if input.rank_by() == "actual" else "predicted_score"
        return (
            data.filter((pl.col("state_name") == input.c_state()) & (pl.col("sector_name") == input.c_industry()))
            .sort(score_column, descending=True)
            .head(input.top_n())
        )

    @render.ui
    def headline():
        rows = selected_rows()
        total = data.filter(
            (pl.col("state_name") == input.c_state()) & (pl.col("sector_name") == input.c_industry())).height
        if rows.height == 0:
            return ui.div(ui.h3("No counties to show"),
                          ui.p("This state has no county with 20 or more businesses in this industry."))
        best = rows.row(0, named=True)
        return ui.div(ui.h3(f"{input.c_industry()} in {input.c_state()}"),
                      ui.p(f"Best county: {best['county_name']}. {total} counties have enough data in this state."))

    @render.data_frame
    def table():
        shown = selected_rows().select(
            pl.col("county_name").str.split(", ").list.first().alias("County"),
            pl.col("actual_percentile").cast(pl.Int64).alias("Score: what happened (0-100)"),
            pl.col("predicted_percentile").cast(pl.Int64).alias("Score: model expects (0-100)"),
            pl.col("avg_exit_rate").round(1).alias("Businesses closing per year (%)"),
            pl.col("avg_net_job_creation_rate").round(1).alias("Net job growth per year (%)"),
            pl.col("recent_job_growth_pct").round(1).alias("Jobs, last 2 years (%)"),
            pl.col("recent_business_growth_pct").round(1).alias("Businesses, last 2 years (%)"),
            pl.col("avg_estabs").round(0).cast(pl.Int64).alias("Businesses"),
            pl.col("median_income").cast(pl.Int64).alias("Median income ($)"),
            pl.col("helps").alias("What helps"),
            pl.col("hurts").alias("What hurts"),
        )
        return render.DataGrid(shown.to_pandas(), width="100%", height="auto")

    @render.plot
    def chart():
        rows = selected_rows()
        fig, ax = plt.subplots(layout="constrained")
        if rows.height == 0:
            ax.text(0.5, 0.5, "No data", ha="center")
            ax.axis("off")
            return fig
        column = "actual_percentile" if input.rank_by() == "actual" else "predicted_percentile"
        names = rows["county_name"].str.split(", ").list.first().to_list()
        values = rows[column].to_list()
        narrow = is_narrow(session, "chart")
        if narrow:  # "Twin Falls County" -> "Twin Falls"
            names = [n.removesuffix(" County") for n in names]
        ax.barh(names[::-1], values[::-1], color=BLUE)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Better than X% of U.S. counties\nfor this industry" if narrow
                      else "Better than X% of U.S. counties for this industry", fontsize=9 if narrow else 10)
        for i, v in enumerate(values[::-1]):
            ax.text(v + 1, i, f"{int(v)}", va="center", fontsize=8 if narrow else 9)
        ax.tick_params(axis="both", labelsize=8 if narrow else 10)
        return fig

    # ================= Tab 4: the assistant =================
    chat = ui.Chat("chat", history=False)
    assistant = make_assistant()

    @chat.on_user_submit
    async def answer_question():
        question = chat.user_input().text
        answer = await asyncio.to_thread(assistant.ask, question)
        await chat.append_message(answer)

    # ================= Tab 5: Models & pipeline =================
    def metrics(name):
        rows = engine.sql("SELECT metrics FROM model_metrics WHERE model = ?", [name])
        return json.loads(rows["metrics"][0]) if rows.height else {}

    @render.ui
    def pipeline_boxes():
        last = engine.sql("""SELECT status, seconds, finished_at FROM pipeline_runs
                             WHERE step = 'WHOLE PIPELINE' ORDER BY finished_at DESC LIMIT 1""")
        dq = engine.sql("""
            SELECT COUNT(*) AS checks, SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed
            FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY table_name, check_name ORDER BY run_at DESC) AS n
                  FROM dq_results) WHERE n = 1""").row(0, named=True)
        loans = engine.sql("SELECT COUNT(*) AS n FROM fact_sba_loan")["n"][0]
        market = engine.sql("SELECT COUNT(*) AS n FROM fact_market")["n"][0]
        run_text = ("never" if last.height == 0 else
                    f"{last['status'][0]} - {last['finished_at'][0]:%Y-%m-%d %H:%M} UTC")
        run_time = "" if last.height == 0 else f"took {last['seconds'][0] / 60:.1f} minutes"
        return ui.layout_columns(
            ui.value_box("Last full pipeline run", run_text, run_time),
            ui.value_box("Data quality checks passing", f"{dq['passed']} / {dq['checks']}", "latest result of each check"),
            ui.value_box("Real SBA loans in the warehouse", f"{loans:,}", "2010-2019, with the outcome"),
            ui.value_box("County x idea rows (market model)", f"{market:,}", "expected vs real businesses"),
            col_widths=[3, 3, 3, 3],
        )

    @render.data_frame
    def risk_scores():
        results = metrics("risk_model").get("results", {})
        rows = [{"Model": k, "ROC-AUC": v["roc_auc"], "PR-AUC": v["pr_auc"], "Brier": v["brier"]}
                for k, v in results.items()]
        return render.DataGrid(pl.DataFrame(rows).to_pandas(), width="100%", height="auto")

    @render.plot
    def calibration_plot():
        bins = engine.sql("""
            SELECT AVG(p_xgboost) * 100 AS said, AVG(failed) * 100 AS real
            FROM (SELECT *, NTILE(10) OVER (ORDER BY p_xgboost) AS decile FROM risk_test_predictions)
            GROUP BY decile ORDER BY decile""")
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(bins["said"], bins["real"], marker="o", color=BLUE, label="XGBoost (10 groups of loans)")
        top = float(max(bins["said"].max(), bins["real"].max())) * 1.1
        ax.plot([0, top], [0, top], "--", color=GREY, label="perfect")
        ax.set_xlabel("Model says (% fail)")
        ax.set_ylabel("Really failed (%)")
        ax.legend(fontsize=8)
        return fig

    @render.data_frame
    def gap_scores():
        m = metrics("gap_model")
        dev, explained = m.get("poisson_deviance", {}), m.get("deviance_explained", {})
        rows = [{"Model": k.replace("_", " "), "Poisson deviance": v,
                 "Deviance explained": f"{explained[k] * 100:.1f}%" if k in explained else "-"}
                for k, v in dev.items()]
        return render.DataGrid(pl.DataFrame(rows).to_pandas(), width="100%", height="auto")

    @render.data_frame
    def success_scores():
        m = metrics("success_model")
        rows = [{"Model": k, "R2": round(v["r2"], 3), "RMSE": round(v["rmse"], 3)} for k, v in m.items()]
        return render.DataGrid(pl.DataFrame(rows).to_pandas() if rows else pl.DataFrame().to_pandas(),
                               width="100%", height="auto")

    @render.data_frame
    def runs_table():
        rows = engine.sql("""
            SELECT step AS "Step", status AS "Status", ROUND(seconds, 1) AS "Seconds"
            FROM pipeline_runs
            WHERE run_id = (SELECT run_id FROM pipeline_runs WHERE step = 'WHOLE PIPELINE'
                            ORDER BY finished_at DESC LIMIT 1)
            ORDER BY finished_at""")
        return render.DataGrid(rows.to_pandas(), width="100%", height="auto")

    @render.data_frame
    def dq_table():
        rows = engine.sql("""
            SELECT layer AS "Layer", table_name AS "Table", COUNT(*) AS "Checks",
                   SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS "Passed", MAX(rows_checked) AS "Rows"
            FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY table_name, check_name ORDER BY run_at DESC) AS n
                  FROM dq_results) WHERE n = 1
            GROUP BY layer, table_name ORDER BY layer DESC, table_name""")
        return render.DataGrid(rows.to_pandas(), width="100%", height="auto")

    @render.data_frame
    def load_table():
        rows = engine.sql("""
            SELECT source AS "Source", COUNT(*) AS "Files", ROUND(SUM(bytes) / 1e6, 1) AS "MB",
                   MAX(version) AS "Data version", STRFTIME(MAX(loaded_at), '%Y-%m-%d') AS "Last load"
            FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY source, file_name ORDER BY loaded_at DESC) AS n
                  FROM load_log) WHERE n = 1
            GROUP BY source ORDER BY "MB" DESC""")
        return render.DataGrid(rows.to_pandas(), width="100%", height="auto")

    @render.data_frame
    def table_sizes():
        names = ["dim_state", "dim_sector", "dim_county", "dim_industry",
                 "fact_sba_loan", "fact_market", "fact_county_sector"]
        query = " UNION ALL ".join(f"SELECT '{n}' AS \"Table\", COUNT(*) AS \"Rows\" FROM {n}" for n in names)
        return render.DataGrid(engine.sql(query).to_pandas(), width="100%", height="auto")


app = App(app_ui, server)
