"""
test_chatbot.py - tests for the chatbot. They need NO API key and cost nothing.

Part 1 tests the TOOLS (they only read my table).
Part 2 tests the CHAT LOOP with a FAKE Claude client that gives scripted answers.
(What I can NOT test here is the real AI. That needs a real key. See the notes in chatbot.py.)
"""
from types import SimpleNamespace

import pytest

import chatbot
from config import CHAT_MAX_QUESTION_CHARS, CHAT_MAX_QUESTIONS_PER_SESSION


@pytest.fixture(autouse=True)
def need_predictions_file():
    if not chatbot.PREDICTIONS_FILE.exists():
        pytest.skip("predictions.parquet not found. Run the pipeline first.")


# ---------------------------------------------------------------------------
# PART 1: the tools
# ---------------------------------------------------------------------------
def test_top_counties_returns_ranked_results():
    result = chatbot.top_counties("Idaho", "Food & Lodging", limit=3)
    assert result["state"] == "Idaho"
    assert len(result["results"]) == 3
    scores = [r["score_what_happened_0_to_100"] for r in result["results"]]
    assert scores == sorted(scores, reverse=True)       # best first


def test_names_ignore_upper_and_lower_case():
    assert "results" in chatbot.top_counties("idaho", "food & lodging")


def test_unknown_state_gives_error_with_hints():
    result = chatbot.top_counties("Idahoo", "Food & Lodging")
    assert "error" in result
    assert "Idaho" in result["did_you_mean"]


def test_limit_is_capped_at_10():
    assert len(chatbot.top_counties("Texas", "Retail", limit=500)["results"]) <= 10


def test_county_profile_accepts_name_without_the_word_county():
    result = chatbot.county_profile("Ada", "Idaho")
    assert result["county"] == "Ada County"
    assert len(result["industries"]) >= 1


def test_industry_overview_has_best_states():
    result = chatbot.industry_overview("Retail")
    assert len(result["best_5_states_by_median_score"]) == 5


def test_tool_data_has_no_race_or_ethnicity_fields():
    """The app must never show race, ethnicity or religion. Check every tool answer."""
    answers = [
        chatbot.top_counties("Idaho", "Retail"),
        chatbot.county_profile("Ada", "Idaho"),
        chatbot.industry_overview("Retail"),
        chatbot.list_options(),
    ]
    text = str(answers).lower()
    for word in ["white", "black", "asian", "hispanic", "foreign", "religio"]:
        assert word not in text


def test_run_tool_never_crashes():
    assert "error" in chatbot.run_tool("does_not_exist", {})
    assert "error" in chatbot.run_tool("top_counties", {"wrong_argument": 1})


# ---------------------------------------------------------------------------
# PART 2: the chat loop, with a fake Claude client
# ---------------------------------------------------------------------------
def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(tool_id, name, arguments):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=arguments)


class FakeClient:
    """Pretends to be the Claude API. It returns the scripted responses, one by one."""

    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []
        # The chatbot calls client.beta.messages.create (fallbacks) or client.messages.create.
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=self.messages)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.responses.pop(0)


def test_chat_runs_a_tool_and_returns_the_final_answer():
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use",
                        content=[tool_block("t1", "top_counties", {"state": "Idaho", "industry": "Retail"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text_block("Best county is X.")]),
    ])
    session = chatbot.ChatSession(client=client)
    answer = session.ask("Best retail county in Idaho?")

    assert answer == "Best county is X."
    assert len(client.calls) == 2
    # History must be: user question, assistant (tool_use), user (tool_result), assistant (final)
    roles = [m["role"] for m in session.messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    tool_result = session.messages[2]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "t1"
    assert "Idaho" in tool_result["content"]           # the real data was sent back to the AI


def test_all_tool_results_go_back_in_one_message():
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            tool_block("a", "list_options", {}),
            tool_block("b", "industry_overview", {"industry": "Retail"}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[text_block("Done.")]),
    ])
    session = chatbot.ChatSession(client=client)
    session.ask("Tell me about retail.")
    assert len(session.messages[2]["content"]) == 2     # both results in the same message


def test_tool_error_is_marked_as_error():
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use",
                        content=[tool_block("t1", "top_counties", {"state": "Atlantis", "industry": "Retail"})]),
        SimpleNamespace(stop_reason="end_turn", content=[text_block("Not in my data.")]),
    ])
    session = chatbot.ChatSession(client=client)
    session.ask("Retail in Atlantis?")
    assert session.messages[2]["content"][0].get("is_error") is True


def test_refusal_gives_a_polite_message():
    client = FakeClient([SimpleNamespace(stop_reason="refusal", content=[])])
    assert chatbot.ChatSession(client=client).ask("something bad") == chatbot.REFUSED


def test_api_error_is_hidden_and_history_is_undone():
    client = FakeClient(error=RuntimeError("secret internal details"))
    session = chatbot.ChatSession(client=client)
    answer = session.ask("Hello?")
    assert answer == chatbot.TECH_PROBLEM
    assert "secret" not in answer
    assert session.messages == []                      # the failed question was removed


def test_endless_tool_loop_is_stopped():
    loop = [SimpleNamespace(stop_reason="tool_use", content=[tool_block(f"t{i}", "list_options", {})])
            for i in range(50)]
    session = chatbot.ChatSession(client=FakeClient(loop))
    assert session.ask("loop forever") == chatbot.TOO_MANY_LOOKUPS


def test_long_and_empty_questions_are_rejected_without_calling_the_api():
    client = FakeClient([])
    session = chatbot.ChatSession(client=client)
    assert session.ask("   ") == "Please type a question."
    assert session.ask("x" * (CHAT_MAX_QUESTION_CHARS + 1)) == chatbot.TOO_LONG
    assert client.calls == []


def test_question_limit_per_visit():
    answers = [SimpleNamespace(stop_reason="end_turn", content=[text_block("ok")])
               for _ in range(CHAT_MAX_QUESTIONS_PER_SESSION)]
    session = chatbot.ChatSession(client=FakeClient(answers))
    for _ in range(CHAT_MAX_QUESTIONS_PER_SESSION):
        assert session.ask("hi") == "ok"
    assert session.ask("one more") == chatbot.LIMIT_REACHED


# ---------------------------------------------------------------------------
# PART 3: the FREE assistant (no AI, no key)
# ---------------------------------------------------------------------------
def test_free_assistant_ranks_counties():
    answer = chatbot.FreeAssistant().ask("Best counties in Idaho for a restaurant?")
    assert "Food & Lodging in Idaho" in answer
    assert "Jefferson County" in answer                  # a real county from my data


def test_free_assistant_numbers_match_the_tools():
    """The score in the answer must be the same number the tool gives."""
    best = chatbot.top_counties("Idaho", "Food & Lodging", limit=1)["results"][0]
    answer = chatbot.FreeAssistant().ask("best counties in idaho for a restaurant")
    assert f"**{best['score_what_happened_0_to_100']}**/100" in answer


def test_free_assistant_county_question():
    answer = chatbot.FreeAssistant().ask("Tell me about Ada County, Idaho.")
    assert "Ada County, Idaho" in answer and "Best industries here" in answer


def test_free_assistant_compares_industries():
    answer = chatbot.FreeAssistant().ask("Which industries close the most?")
    assert "close the MOST" in answer and "Agriculture" in answer


def test_free_assistant_refuses_to_use_race():
    answer = chatbot.FreeAssistant().ask("Which race owns the most businesses in Ohio?")
    assert answer == chatbot.NO_PEOPLE_DATA


def test_free_assistant_does_not_block_a_county_with_black_in_its_name():
    """'Black Hawk County' (Iowa) is a real county. It must not be treated as a race question."""
    answer = chatbot.FreeAssistant().ask("Tell me about Black Hawk County, Iowa.")
    assert answer != chatbot.NO_PEOPLE_DATA and "Black Hawk County" in answer


def test_free_assistant_says_what_is_not_covered():
    answer = chatbot.FreeAssistant().ask("Good ZIP code for a bakery in Utah?")
    assert "not by ZIP code" in answer and "Utah" in answer     # says it, and still helps


def test_free_assistant_help_and_unknown_questions():
    assert "Best counties in Idaho" in chatbot.FreeAssistant().ask("hello")
    assert "did not understand" in chatbot.FreeAssistant().ask("What is the weather today?")


def test_make_assistant_is_free_without_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(chatbot, "load_dotenv", lambda *a, **k: None)
    assert isinstance(chatbot.make_assistant(), chatbot.FreeAssistant)


def test_chat_is_unavailable_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(chatbot, "load_dotenv", lambda *a, **k: None)   # do not read the real .env
    with pytest.raises(chatbot.ChatUnavailable):
        chatbot.make_client()
