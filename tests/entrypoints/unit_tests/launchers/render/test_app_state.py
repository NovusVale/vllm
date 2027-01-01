# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

import pytest
from starlette.datastructures import State

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.render.app_state import init_render_app_state
from vllm.reasoning.gptoss_reasoning_parser import GptOssReasoningParser
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _render_cli_args(*argv: str) -> Namespace:
    """Parse `argv` the way `vllm launch render` does, so new serve flags
    carry their defaults instead of needing a hand-maintained `Namespace`."""
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(list(argv))
    if args.model_tag is not None:
        args.model = args.model_tag
    return args


@pytest.mark.asyncio
async def test_render_app_state_uses_config_resolved_reasoning_parser():
    """gpt_oss defaults its reasoning parser through verify_and_update_config;
    the render server must pick up that resolved value like the main API
    server does, otherwise harmony markup leaks unparsed into derender output.
    """
    model_config = ModelConfig("openai/gpt-oss-20b", skip_tokenizer_init=True)
    vllm_config = VllmConfig(model_config=model_config)
    assert vllm_config.structured_outputs_config.reasoning_parser == "openai_gptoss"

    args = _render_cli_args("openai/gpt-oss-20b")
    state = State()
    await init_render_app_state(vllm_config, state, args)

    parser = state.online_renderer.parser
    assert parser is not None
    assert parser.reasoning_parser_cls is GptOssReasoningParser
    assert state.online_derenderer.parser is parser


def test_explicit_reasoning_parser_flag_wins_over_model_default():
    """An explicit --reasoning-parser must survive VllmConfig construction
    for models that define their own default (gpt_oss); the default only
    applies when the resolved value is empty."""
    from vllm.engine.arg_utils import AsyncEngineArgs

    engine_args = AsyncEngineArgs(
        model="openai/gpt-oss-20b", reasoning_parser="deepseek_r1"
    )
    model_config = engine_args.create_model_config()
    vllm_config = VllmConfig(
        model_config=model_config,
        structured_outputs_config=engine_args.create_structured_outputs_config(),
    )

    assert vllm_config.structured_outputs_config.reasoning_parser == "deepseek_r1"


def _make_local_render_vllm_config(tmp_path) -> VllmConfig:
    """Create an offline VllmConfig with a minimal real HF tokenizer so
    `/render` and `/derender` can run end-to-end without network access."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, TokenizersBackend

    vocab = {"[UNK]": 0, "<s>": 1, "</s>": 2, "rendered": 3}
    LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=1024,
        vocab_size=len(vocab),
    ).save_pretrained(tmp_path)
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="<s>",
        eos_token="</s>",
        chat_template="{{ 'rendered' }}",
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=False)
    return VllmConfig(model_config=model_config)


@pytest.mark.asyncio
async def test_render_app_state_registers_lora_modules(tmp_path):
    """`vllm launch render --lora-modules ...` advertises static adapters on
    `/v1/models` and accepts them on `/render` and `/derender` without an
    engine client."""
    import json
    from http import HTTPStatus

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
        DerenderCompletionRequest,
        GenerateTokensChoice,
        GenerateTokensResponse,
    )
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo

    vllm_config = _make_local_render_vllm_config(tmp_path)
    args = _render_cli_args(
        vllm_config.model_config.model,
        "--served-model-name",
        "base-a",
        "base-b",
        "--lora-modules",
        "sql=/tmp/lora-sql",
        json.dumps(
            {
                "name": "on-b",
                "path": "/tmp/lora-b",
                "base_model_name": "base-b",
            }
        ),
        json.dumps(
            {
                "name": "unknown-parent",
                "path": "/tmp/lora-u",
                "base_model_name": "not-served",
            }
        ),
    )
    state = State()
    await init_render_app_state(vllm_config, state, args)

    models = state.openai_serving_models
    cards = {card.id: card for card in (await models.show_available_models()).data}
    assert set(cards) == {"base-a", "base-b", "sql", "on-b", "unknown-parent"}
    assert cards["sql"].root == "/tmp/lora-sql"
    assert cards["sql"].parent == "base-a"
    assert cards["on-b"].parent == "base-b"
    assert cards["unknown-parent"].parent == "base-a"
    assert await models.check_model("sql") is None
    assert models.model_name(models.lora_requests["sql"]) == "sql"

    rendered_chat = await state.serving_render.render_chat_request(
        ChatCompletionRequest(model="sql", messages=[{"role": "user", "content": "hi"}])
    )
    assert not isinstance(rendered_chat, ErrorResponse)
    assert rendered_chat.model == "sql"

    rendered_cmpl = await state.serving_render.render_completion_request(
        CompletionRequest(model="on-b", prompt=[3])
    )
    assert isinstance(rendered_cmpl, list) and rendered_cmpl[0].model == "on-b"

    unknown_render = await state.serving_render.render_completion_request(
        CompletionRequest(model="missing", prompt=[3])
    )
    assert isinstance(unknown_render, ErrorResponse)
    assert unknown_render.error.code == HTTPStatus.NOT_FOUND.value

    gen_resp = GenerateTokensResponse(
        request_id="cmpl-1",
        choices=[GenerateTokensChoice(index=0, token_ids=[3], finish_reason="stop")],
        usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    derendered = await state.serving_derender.derender_completion_response(
        DerenderCompletionRequest(model="sql", generate_responses=[gen_resp])
    )
    assert not isinstance(derendered, ErrorResponse)
    assert derendered.model == "sql"
    assert derendered.choices[0].text == "rendered"

    unknown_derender = await state.serving_derender.derender_completion_response(
        DerenderCompletionRequest(model="missing", generate_responses=[gen_resp])
    )
    assert isinstance(unknown_derender, ErrorResponse)
    assert unknown_derender.error.code == HTTPStatus.NOT_FOUND.value


@pytest.mark.asyncio
async def test_render_app_state_registers_cli_default_mm_loras_without_mutating_args():
    """`--default-mm-loras` is picked up from CLI args even when `vllm_config`
    has no `lora_config`, without mutating `args.lora_modules`."""
    from tests.config_utils import create_test_vllm_config

    vllm_config = create_test_vllm_config()
    assert vllm_config.lora_config is None
    args = _render_cli_args(
        vllm_config.model_config.model,
        "--lora-modules",
        "sql=/tmp/lora-sql",
        "--default-mm-loras",
        '{"image": "/tmp/img-lora"}',
    )
    state = State()
    await init_render_app_state(vllm_config, state, args)

    assert set(state.openai_serving_models.lora_requests) == {"sql", "image"}
    assert len(args.lora_modules) == 1


@pytest.mark.asyncio
async def test_render_app_state_unknown_model_returns_404_with_runtime_lora_env(
    monkeypatch,
):
    """Enabling `VLLM_ALLOW_RUNTIME_LORA_UPDATING` must still return 404 (not
    500) for unknown models on a render-only server."""
    from http import HTTPStatus

    from tests.config_utils import create_test_vllm_config
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    vllm_config = create_test_vllm_config()
    args = _render_cli_args(
        vllm_config.model_config.model,
        "--lora-modules",
        "sql=/tmp/lora-sql",
    )
    state = State()
    await init_render_app_state(vllm_config, state, args)

    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "1")
    err = await state.serving_render.render_completion_request(
        CompletionRequest(model="missing", prompt=[1])
    )
    assert isinstance(err, ErrorResponse)
    assert err.error.code == HTTPStatus.NOT_FOUND.value


@pytest.mark.parametrize(
    ("lora_pairs", "match"),
    [
        ([("sql", "/tmp/a"), ("sql", "/tmp/b")], "already been loaded"),
        ([("base-model", "/tmp/a")], "conflicts with a served base model"),
        ([("", "/tmp/a")], "must be provided"),
        ([("sql", "")], "must be provided"),
    ],
)
def test_model_registry_rejects_invalid_static_loras(lora_pairs, match):
    """`OpenAIModelRegistry` rejects duplicate, colliding, and empty adapters."""
    from tests.config_utils import create_test_model_config
    from vllm.entrypoints.openai.models.protocol import BaseModelPath, LoRAModulePath
    from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry

    model_config = create_test_model_config()
    with pytest.raises(ValueError, match=match):
        OpenAIModelRegistry(
            model_config,
            [BaseModelPath(name="base-model", model_path=model_config.model)],
            lora_modules=[LoRAModulePath(name=n, path=p) for n, p in lora_pairs],
        )
