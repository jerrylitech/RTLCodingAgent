"""OpenAI-compatible teacher client shared by the data stages."""

from __future__ import annotations

import json

from openai import OpenAI

from rtlcodingagent.data.teacher_sft import cloud_teacher_client
from rtlcodingagent.env_utils import env_value


def teacher_client() -> OpenAI:
    return cloud_teacher_client()


def teacher_extra_body() -> dict:
    """Optional extra JSON body for teacher calls via TEACHER_EXTRA_BODY (default {})."""
    raw = env_value("TEACHER_EXTRA_BODY").strip().strip("'")
    return json.loads(raw) if raw else {}
