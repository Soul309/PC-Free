"""OpenAI Chat Completions bridge to IBM watsonx Orchestrate ChatWxO.
Run with: uvicorn ibm_gateway:app --host 127.0.0.1 --port 8001
"""
import json
import os
import time
import uuid
import secrets
from collections.abc import Generator
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi_openai_compat import (
    ChatCompletion, Choice, Message, create_chat_completion_router,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from ibm_watsonx_orchestrate_sdk.langchain import ChatWxO

ALIAS = os.getenv('IBM_MODEL_ALIAS', 'claude-sonnet-4-6-ibm')
MODEL = os.getenv('IBM_WXO_MODEL', 'bedrock/us.anthropic.claude-sonnet-4-6')
GATEWAY_KEY = os.getenv('GATEWAY_API_KEY', '')


def _check_config():
    if not os.getenv('IBM_WXO_URL') or not os.getenv('IBM_API_KEY'):
        raise RuntimeError('IBM_WXO_URL and IBM_API_KEY are required')
    if not GATEWAY_KEY:
        raise RuntimeError('GATEWAY_API_KEY must be configured')


@lru_cache(maxsize=1)
def _llm():
    _check_config()
    return ChatWxO.from_instance_credentials(
        instance_url=os.environ['IBM_WXO_URL'],
        api_key=os.environ['IBM_API_KEY'],
        model=MODEL,
        temperature=0.2,
        max_tokens=4096,
    )


def _content(value):
    if isinstance(value, str):
        return value
    if value is None:
        return ''
    if isinstance(value, list):
        # Text-only POC. Fail closed rather than silently discarding image/audio data.
        if all(isinstance(part, dict) and part.get('type') == 'text' for part in value):
            return '\n'.join(part.get('text', '') for part in value)
    raise ValueError('Only text message content is supported by this gateway')


def _messages(items):
    out = []
    for item in items:
        role = item.get('role')
        content = _content(item.get('content'))
        if role in ('system', 'developer'):
            out.append(SystemMessage(content=content))
        elif role == 'user':
            out.append(HumanMessage(content=content))
        elif role == 'tool':
            if not item.get('tool_call_id'):
                raise ValueError('tool message missing tool_call_id')
            out.append(ToolMessage(content=content, tool_call_id=item['tool_call_id']))
        elif role == 'assistant':
            calls = []
            for tc in item.get('tool_calls') or []:
                fn = tc.get('function') or {}
                raw = fn.get('arguments', '{}')
                args = json.loads(raw) if isinstance(raw, str) else raw
                calls.append({'id': tc['id'], 'name': fn['name'], 'args': args, 'type': 'tool_call'})
            out.append(AIMessage(content=content, tool_calls=calls))
        else:
            raise ValueError(f'Unsupported role: {role}')
    return out


def _tools(raw):
    result = []
    for tool in raw or []:
        if tool.get('type') != 'function':
            raise ValueError('Only function tools supported')
        fn = tool.get('function') or {}
        if not fn.get('name'):
            raise ValueError('Function name required')
        result.append({'type': 'function', 'function': {
            'name': fn['name'], 'description': fn.get('description', ''),
            'parameters': fn.get('parameters') or {'type': 'object', 'properties': {}}
        }})
    return result


def _tool_calls(message):
    calls = []
    for tc in getattr(message, 'tool_calls', None) or []:
        calls.append({'id': tc['id'], 'type': 'function', 'function': {
            'name': tc['name'], 'arguments': json.dumps(tc['args'], separators=(',', ':'))
        }})
    return calls


def _envelope(model, message):
    calls = _tool_calls(message)
    content = _content(message.content)
    meta = getattr(message, 'response_metadata', {}) or {}
    usage = meta.get('token_usage') or {}
    usage = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens') if k in usage}
    return ChatCompletion(
        id='chatcmpl-' + uuid.uuid4().hex, object='chat.completion',
        created=int(time.time()), model=model,
        choices=[Choice(index=0, message=Message(
            role='assistant', content=content or None, tool_calls=calls or None
        ), finish_reason='tool_calls' if calls else 'stop')],
        usage=usage or None,
    )


def _stream(model, bound, messages) -> Generator[ChatCompletion, None, None]:
    """Stream text and tool deltas as OpenAI chat.completion.chunk objects.
    LangChain tool_call_chunks can split arguments across arbitrary boundaries.
    """
    completion_id = 'chatcmpl-' + uuid.uuid4().hex
    created = int(time.time())
    def chunk(delta, finish=None):
        return ChatCompletion(
            id=completion_id, object='chat.completion.chunk', created=created,
            model=model, choices=[Choice(index=0, delta=Message(role='assistant', **delta), finish_reason=finish)]
        )
    yield chunk({'content': ''})
    saw_tools = False
    # Tool chunks already carry partial JSON argument strings; never reserialize them.
    for part in bound.stream(messages):
        text = part.content
        if isinstance(text, str) and text:
            yield chunk({'content': text})
        elif isinstance(text, list) and text:
            raise ValueError('Unsupported non-text streaming content')
        tcs = getattr(part, 'tool_call_chunks', None) or []
        if tcs:
            saw_tools = True
            deltas = []
            for tc in tcs:
                fn = {}
                if tc.get('name') is not None:
                    fn['name'] = tc['name']
                if tc.get('args') is not None:
                    fn['arguments'] = tc['args']
                d = {'index': tc.get('index') or 0, 'function': fn}
                if tc.get('id'):
                    d['id'] = tc['id']
                    d['type'] = 'function'
                deltas.append(d)
            yield chunk({'content': None, 'tool_calls': deltas})
    yield chunk({'content': None}, 'tool_calls' if saw_tools else 'stop')


def list_models():
    return [ALIAS]


def run_completion(model: str, messages: list[dict], body: dict):
    if model != ALIAS:
        raise HTTPException(status_code=404, detail='Unknown model')
    try:
        history = _messages(messages)
        tools = _tools(body.get('tools'))
        bound = _llm().bind_tools(tools) if tools else _llm()
        choice = body.get('tool_choice', 'auto')
        if choice not in ('auto', None, 'none') and not tools:
            raise ValueError('tool_choice requires tools')
        if choice == 'none' and tools:
            bound = _llm()  # Do not supply tools when disabled.
        elif choice not in ('auto', None, 'none'):
            # No silent false claim of forced-tool support.
            raise ValueError('Forced tool_choice is not yet supported')
        if body.get('stream'):
            return _stream(model, bound, history)
        return _envelope(model, bound.invoke(history))
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Do not expose raw upstream exceptions, which can contain connection details.
        raise HTTPException(status_code=502, detail=f'IBM inference failed ({type(exc).__name__})') from exc


app = FastAPI(title='Private IBM ChatWxO Gateway')

@app.middleware('http')
async def local_auth(request: Request, call_next):
    if request.url.path == '/health':
        return await call_next(request)
    if not GATEWAY_KEY:
        from fastapi.responses import JSONResponse
        return JSONResponse({'error': {'message': 'Gateway key not configured'}}, status_code=503)
    auth = request.headers.get('authorization', '')
    if not secrets.compare_digest(auth, 'Bearer ' + GATEWAY_KEY):
        from fastapi.responses import JSONResponse
        return JSONResponse({'error': {'message': 'Unauthorized', 'type': 'authentication_error'}}, status_code=401)
    return await call_next(request)

@app.get('/health')
def health():
    return {'status': 'ok'}

app.include_router(create_chat_completion_router(list_models=list_models, run_completion=run_completion))
