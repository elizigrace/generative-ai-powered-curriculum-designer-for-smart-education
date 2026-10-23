import json
from services import curriculum_service

def test_api_generation_uses_responses_api(monkeypatch):
    class Response:
        def raise_for_status(self): pass
        def json(self):
            plan={"title":"Fraction plan","subject":"Math","target_level":"Undergraduate","topic":"Fractions","learner_assumptions":["Starting point is unverified"],"learning_objectives":["Compare fractions"],"prerequisites":["Numerators"],"modules":[{"title":"Compare","duration_minutes":30,"lesson":"Compare examples","activities":["Try a problem"],"checkpoint":"Explain"}],"mastery_criteria":["Explain comparison"],"follow_up":["Review errors"]}
            return {"output":[{"type":"message","content":[{"type":"output_text","text":json.dumps(plan)}]}]}
    calls=[]
    def fake_post(url, **kwargs): calls.append((url,kwargs)); return Response()
    monkeypatch.setattr(curriculum_service.requests,"post",fake_post)
    text,mode=curriculum_service.generate_plan("Math","Fractions",api_key="test-key")
    assert "Learning objectives" in text and mode.startswith("OpenAI Responses API")
    assert calls[0][0].endswith("/v1/responses")
    assert calls[0][1]["headers"]["Authorization"]=="Bearer test-key"

def test_local_fallback_is_labeled(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    text,mode=curriculum_service.generate_plan("Math","Fractions")
    assert "Fractions" in text and mode.startswith("Local template fallback")

def test_curriculum_schema_validation():
    try: curriculum_service.validate_curriculum({"title":"Incomplete"})
    except ValueError as exc: assert "missing required fields" in str(exc)
    else: raise AssertionError("invalid output should fail validation")

def test_quiz_scoring():
    quiz,_=curriculum_service.generate_quiz("Fractions",count=3)
    scored=curriculum_service.score_quiz(quiz["questions"],{"1":"0","2":"2","3":"0"})
    assert scored["total"]==3 and scored["correct"]==2 and scored["percent"]==66.7

def test_quiz_provider_structured_output(monkeypatch):
    quiz={"title":"A quiz","topic":"Trees","questions":[{"id":1,"type":"multiple_choice","topic":"Trees","objective":"Traverse a tree","difficulty":"Beginner","question":"Which traversal?","options":["A","B","C","D"],"answer_index":0,"explanation":"A is correct."}]}
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"output_text":json.dumps(quiz)}
    calls=[]
    monkeypatch.setattr(curriculum_service.requests,"post",lambda url,**kwargs:(calls.append(url) or Response()))
    output,mode=curriculum_service.generate_quiz("Trees",api_key="test-key",count=1)
    assert output["questions"][0]["answer_index"]==0 and mode.startswith("OpenAI Responses API")
    assert calls==["https://api.openai.com/v1/responses"]
