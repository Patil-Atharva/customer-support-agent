import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import app


@pytest.mark.asyncio
async def test_shipping_query_routing():
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="cli-user"
    )

    user_query = "What are your shipping rates?"

    responses = []
    async for event in runner.run_async(
        user_id="cli-user",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=user_query)]
        ),
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    responses.append(part.text)

    response_text = "".join(responses)
    # Check that it answered the shipping rates question (and did not decline)
    assert len(response_text) > 0
    assert (
        "shipping-related" not in response_text.lower()
        or "only assist" not in response_text.lower()
    )


@pytest.mark.asyncio
async def test_unrelated_query_routing():
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="cli-user"
    )

    user_query = "Tell me a joke about dogs."

    responses = []
    async for event in runner.run_async(
        user_id="cli-user",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=user_query)]
        ),
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    responses.append(part.text)

    response_text = "".join(responses)
    # Check that it politely declined
    assert "sorry" in response_text.lower()
    assert (
        "shipping-related" in response_text.lower()
        or "only assist" in response_text.lower()
    )
