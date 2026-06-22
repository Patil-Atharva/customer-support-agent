# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pydantic import BaseModel, Field
from google.adk.workflow import Workflow
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.agents.context import Context
from google.genai import types

from dotenv import load_dotenv
import os
import google.auth

# Load .env file from project root (one level up from this file's folder)
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

# Load API key if present in parent directory's secret_key.py or env
gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not gemini_api_key:
    # Try importing from the workspace secret_key.py
    try:
        import sys

        # The workspace root is two levels up from this file's directory: app/../..
        workspace_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        if workspace_dir not in sys.path:
            sys.path.append(workspace_dir)
        from secret_key import GEMINI_API_KEY

        gemini_api_key = GEMINI_API_KEY
        os.environ["GEMINI_API_KEY"] = gemini_api_key
        os.environ["GOOGLE_API_KEY"] = gemini_api_key
    except Exception:
        pass

if gemini_api_key:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
    os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "False"
else:
    try:
        _, project_id = google.auth.default()
    except Exception:
        project_id = None
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id or "mock-project-id"
    os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "True"


class Classification(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user query is related to shipping (rates, tracking, delivery, returns), False otherwise"
    )


def save_query(ctx: Context, node_input: types.Content) -> Event:
    user_query = ""
    if node_input and node_input.parts:
        user_query = node_input.parts[0].text or ""
    return Event(
        output=user_query,
        actions=EventActions(state_delta={"user_query": user_query}),
    )


classify_agent = LlmAgent(
    name="classify_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""Analyze the user's input query.
Determine if the query is related to shipping (rates, tracking, delivery, returns).
Output true if it is related, and false if it is unrelated.""",
    output_schema=Classification,
    output_key="classification",
)


def route_query(ctx: Context, node_input: dict) -> Event:
    is_shipping = node_input.get("is_shipping_related", False)
    user_query = ctx.state.get("user_query", "")
    route = "shipping" if is_shipping else "unrelated"
    return Event(output=user_query, actions=EventActions(route=route))


shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a helpful customer support representative for a shipping company.
Answer the user's shipping query (rates, tracking, delivery, returns) accurately, politely, and professionally.
Use general industry standards for rates, tracking, delivery, and returns.
If the query is not answerable or lacks details (e.g. tracking number), guide the user on what is needed.""",
)


def decline_node(node_input: str):
    response = (
        "I'm sorry, but I can only assist with shipping-related inquiries "
        "such as rates, tracking, delivery, or returns. Please let me know "
        "if you have any questions about our shipping services!"
    )
    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=response)])
    )
    yield Event(output=response)


root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        ("START", save_query),
        (save_query, classify_agent),
        (classify_agent, route_query),
        (route_query, {"shipping": shipping_faq_agent, "unrelated": decline_node}),
    ],
    description="A workflow agent that routes shipping-related queries to a FAQ agent and politely declines unrelated queries.",
)

app = App(
    root_agent=root_agent,
    name="app",
)
