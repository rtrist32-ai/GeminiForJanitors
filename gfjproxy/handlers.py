import json
import re
from hashlib import sha256
from random import choice, randint
from typing import Any, cast

from ._globals import BANNER, BANNER_VERSION
from .commands import CommandError, CommandExit
from .logging import xlog
from .models import JaiMessage, JaiRequest, JaiResult, JaiResultMetadata
from .prefill import apply_prefill, clear_prefill
from .providers.cerebras import cerebras_generate_content
from .providers.deepseek import deepseek_generate_content
from .providers.gemini import gemini_generate_content
from .providers.gemini_cli import gemini_cli_generate_content
from .providers.nvidia import nvidia_generate_content
from .providers.openrouter import openrouter_generate_content
from .providers.proxy import proxy_generate_content
from .providers.z_ai import z_ai_generate_content
from .statistics import track_stats
from .storage import get_redis_client
from .utils import ResponseHelper
from .xuiduser import XUID, UserSettings

################################################################################

API_KEY_PREFIXES = {
    "AIza": "google",  # Standard API keys
    "AQ.": "google",  # Authorization keys
    "csk-": "cerebras",
    "nvapi-": "nvidia",
    "sk-ant-": "anthropic",
    "sk-or-v1-": "openrouter",
    "sk-proj-": "openai",
    "gfjproxy.gemini_cli.": "gemini_cli",
}

PROVIDER_FUNCS = {
    "cerebras": cerebras_generate_content,
    "deepseek": deepseek_generate_content,
    "gemini_cli": gemini_cli_generate_content,
    "google": gemini_generate_content,
    "nvidia": nvidia_generate_content,
    "openrouter": openrouter_generate_content,
    "proxy": proxy_generate_content,
    "z_ai": z_ai_generate_content,
}

################################################################################

_MENU_AUTO_REGEX = re.compile(
    r"(?i)-menu\s+(char|story|activity|tension|npc|plot|jump)(?:\s+(nsfw))?\s+auto\b"
)

_LOCAL_RESWIPE_CACHE: dict[str, list[str]] = {}
_LOCAL_RESWIPE_LAST: dict[str, str] = {}
_RESWIPE_TTL_SECONDS = 6 * 60 * 60  # 6 hours
_RESWIPE_MAX_DRAFTS = 4


def _compute_turn_hash(user_xuid: XUID, messages: list[JaiMessage]) -> str:
    payload = json.dumps(
        [{"role": m.role, "content": m.content} for m in messages],
        ensure_ascii=False,
    )
    return sha256(f"{user_xuid!r}:{payload}".encode("utf-8")).hexdigest()[:24]


def _extract_reswipe_excerpt(text: str) -> str:
    cleaned = re.sub(
        r"<(?:think|thought)>[\s\S]*?</(?:think|thought)>",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return ""

    if cleaned.startswith("==="):
        lines = [
            line.strip()[:140]
            for line in cleaned.splitlines()
            if line.strip().startswith("**")
        ]
        if lines:
            return "\n".join(lines[:10])

    words = cleaned.split()
    excerpt = " ".join(words[:180])
    if len(words) > 180:
        excerpt += " ..."
    return excerpt


def _reswipe_load(user_xuid: XUID, turn_hash: str) -> list[str]:
    key = f":reswipe:{user_xuid!r}:{turn_hash}"
    if client := get_redis_client():
        raw = client.get(key)
        if isinstance(raw, bytes):
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, list) else []
            except json.JSONDecodeError:
                return []
        return []
    return list(_LOCAL_RESWIPE_CACHE.get(key, []))


def _reswipe_save(user_xuid: XUID, turn_hash: str, raw_text: str) -> None:
    excerpt = _extract_reswipe_excerpt(raw_text)
    if not excerpt:
        return

    key = f":reswipe:{user_xuid!r}:{turn_hash}"
    last_key = f":reswipe_last:{user_xuid!r}"

    drafts = _reswipe_load(user_xuid, turn_hash)
    if excerpt not in drafts:
        drafts.append(excerpt)
        if len(drafts) > _RESWIPE_MAX_DRAFTS:
            drafts = drafts[-_RESWIPE_MAX_DRAFTS:]

    if client := get_redis_client():
        client.set(key, json.dumps(drafts, ensure_ascii=False), ex=_RESWIPE_TTL_SECONDS)
        client.set(last_key, turn_hash, ex=_RESWIPE_TTL_SECONDS)
    else:
        _LOCAL_RESWIPE_CACHE[key] = drafts
        _LOCAL_RESWIPE_LAST[last_key] = turn_hash


def _reswipe_clear(user_xuid: XUID, turn_hash: str) -> None:
    key = f":reswipe:{user_xuid!r}:{turn_hash}"
    last_key = f":reswipe_last:{user_xuid!r}"

    if client := get_redis_client():
        last_hash = client.get(last_key)
        client.delete(key)
        if isinstance(last_hash, bytes):
            client.delete(f":reswipe:{user_xuid!r}:{last_hash.decode('utf-8')}")
        client.delete(last_key)
    else:
        _LOCAL_RESWIPE_CACHE.pop(key, None)
        if last_hash := _LOCAL_RESWIPE_LAST.pop(last_key, None):
            _LOCAL_RESWIPE_CACHE.pop(f":reswipe:{user_xuid!r}:{last_hash}", None)


################################################################################


def _resolve_provider(api_key: str) -> tuple[str | None, str]:
    """Resolves which provider an API key belongs to.

    Returns:
        provider (str | None): The provider's name if any.
        api_key (str): The cleaned up API key.
    """
    api_key_split = api_key.split("/", maxsplit=1)
    if len(api_key_split) == 2:  # "provider/api_key" syntax
        return api_key_split[0].lower(), api_key_split[1]

    # The API key is plain and needs to be pattern matched
    for prefix, provider in API_KEY_PREFIXES.items():
        if api_key.startswith(prefix):
            return provider, api_key

    return None, api_key


def _handle_request(
    user: XUID,
    api_key: str,
    models: dict[str, str],
    messages: list[JaiMessage],
    settings: dict[str, Any] | None = None,
) -> JaiResult:
    """Dispatch a JaiRequest request to the appropriate providen given the API key."""
    provider_name, api_key = _resolve_provider(api_key)
    if not provider_name:
        return JaiResult(
            400,
            "The proxy couldn't recognize an API key.",
            extras=(
                f"Your API key `{api_key}` didn't match any of the proxy's prefixes.\n"
                "You should specify the provider at the start of your API key. For example:\n"
                "- If the key is for Cerebras, add `cerebras/` at the start of it.\n"
                "- If the key is for DeepSeek, add `deepseek/` at the start of it.\n"
                "- If the key is for Google AI or Vertex AI, add `google/` at the start of it.\n"
                "- If the key is for Nvidia NIM, add `nvidia/` at the start of it.\n"
                "- If the key is for Z.AI, add `z_ai/` at the start of it.\n"
                "- If the key is for OpenRouter, add `openrouter/` at the start of it.\n"
            ),
            metadata=JaiResultMetadata(api_key_valid=False),
        )

    provider_func = PROVIDER_FUNCS.get(provider_name)
    if not provider_func:
        return JaiResult(
            500,
            f"You have a `{provider_name}` API key but this proxy does not support it.",
        )

    model = models.get(provider_name)
    if not model:
        extras = (
            f"You have a `{provider_name}` API key but you didn't specify a model for it.\n"
            "Make sure to use OpenRouter model syntax `provider/model`.\n"
            "Examples: `google/gemini-2.5-flash`, `cerebras/llama3.1-8b`, `deepseek/deepseek-chat`, etc."
        )

        if provider_name in ("openrouter", "nvidia"):
            extras += (
                "\n**Note For OpenRouter and Nvidia NIM API keys**:"
                "  use an extended model name:"
                " `openrouter/anthropic/claude-3.5-sonnet`,"
                " `nvidia/deepseek-ai/deepseek-v4-pro`, etc."
            )

        return JaiResult(
            400,
            f"Missing model for {provider_name}",
            extras=extras,
        )

    xlog(user, f"Using {provider_name}/{model}")

    return provider_func(user, api_key, model, messages, settings)


################################################################################


PERSONA_REGEX = re.compile(r"</([^<>]+?)'s Persona>")


def parse_user_persona_names(
    user: UserSettings, jai_req: JaiRequest
) -> tuple[str, str]:
    # JanitorAI sends at least four messages with roles: system, user, assistant, user
    if len(jai_req.messages) < 4:
        return "User", "Narrator"

    user_name: str | None = None
    first_user_message = next(
        (m for m in jai_req.messages if m.role == "user" and len(m.content) > 1),
        None,
    )
    if (
        first_user_message is not None
        and (user_name_index := first_user_message.content.find(": ")) > 0
    ):
        user_name = first_user_message.content[:user_name_index].strip()
        xlog(user, f"Parsed user name: {user_name!r}")
    if not user_name:
        xlog(user, "User name not parsed")
        user_name = "User"

    persona_name: str | None = None
    system_message = jai_req.messages[0]
    if system_message.role == "system" and (
        persona_match := PERSONA_REGEX.search(system_message.content)
    ):
        persona_name = str(persona_match.group(1)).strip()
        xlog(user, f"Parsed persona name: {persona_name!r}")
    if not persona_name:
        xlog(user, "Persona name not parsed")
        persona_name = "Narrator"

    return user_name, persona_name


################################################################################


def handle_proxy_test(
    user: UserSettings, jai_req: JaiRequest, response: ResponseHelper
) -> ResponseHelper:
    """Proxy test handler.

    The sole purpose of this is to test out the user's API key and model."""

    # Pass no settings. Defaults should allow for a successfuly proxy test.
    result = _handle_request(
        user.xuid,
        jai_req.api_key,
        jai_req.models,
        jai_req.messages,
    )

    user.valid = result.metadata.api_key_valid

    if not result:
        track_stats("r.test.failed")
        extra = ""
        if result.extras:
            extra = "\n(Send a chat message to get the full error)"
        return response.add_error(
            result.error + extra,
            result.status,
        )

    track_stats("r.test.succeeded")
    return response.add_message(
        "TEST"  # Don't send result.text in case it isn't perfect a "TEST" string
    )


def handle_chat_message(
    user: UserSettings, jai_req: JaiRequest, response: ResponseHelper
) -> ResponseHelper:
    """Chat message handler.

    This handles when the user sends a simple chat message to the bot."""

    # For in-prod print debugging and data mining lmao
    xlog(
        user,
        f"Request has {len(jai_req.messages)} message(s) with role(s): "
        + "".join(m.role[0] if m.role else "?" for m in jai_req.messages),
    )

    user_name, persona_name = parse_user_persona_names(user, jai_req)

    last_user_message = jai_req.messages[-1]
    if jai_req.messages[-1].role == "assistant":
        xlog(user, "User set prefill detected")
        last_user_message = jai_req.messages[-2]

    fwp_prefill = "SYSTEM NOTE: Do not include the following words/phrases in your output under any circumstances: "
    fwp_index = last_user_message.content.find(fwp_prefill)
    if fwp_index != -1:
        xlog(user, "User set forbidden words/phrases detected")

    if last_user_message.content.startswith("Rewrite/Enhance this message: "):
        xlog(user, "Handling enhance message ...")
        rtype = "enhance"
    elif last_user_message.content.startswith("Create a brief, focused summary"):
        xlog(user, "Handling auto summary ...")
        rtype = "summary"
    else:
        xlog(user, "Handling chat message ...")
        rtype = "message"

    command_exit = False
    command_exit_list: list[str] = []

    for command in last_user_message.commands:
        xlog(user, f"//{command.name} {command.args}")

        try:
            response = cast(ResponseHelper, command(user, jai_req, response))
        except CommandError as e:
            message = f"Error: {e} (Command has been ignored.)"
            response.add_proxy_message(message)
            xlog(user, message)
        except CommandExit:
            xlog(user, "Command exit set")
            command_exit = True
            command_exit_list.append(command.name)

    if command_exit:
        command_exit_list_str = ", ".join(f"//{c}" for c in command_exit_list)
        response.add_proxy_message(
            f"\n***\n\nRemove the command(s) {command_exit_list_str} to continue.",
        )
        return response

    is_ooc_turn = last_user_message.content.lstrip().lower().startswith(
        ("(ooc:", "ooc:")
    )
    effective_reswipe = (
        user.use_reswipe
        if jai_req.use_reswipe is None
        else jai_req.use_reswipe
    )
    reswipe_turn_hash = _compute_turn_hash(user.xuid, jai_req.messages)

    if jai_req.clear_reswipe:
        _reswipe_clear(user.xuid, reswipe_turn_hash)
        xlog(user, "Cleared ReSwipe cache for current/last turn")

    if jai_req.reswipe_cmd_used and not last_user_message.content.strip():
        return response

    if jai_req.use_nobot or user.use_nobot:
        xlog(
            user,
            "Omitting bot description from system prompt"
            + (" (for this message only)." if not user.use_nobot else "."),
        )

        if jai_req.messages and jai_req.messages[0].role == "system":
            jai_req.messages.pop(0)

    if jai_req.use_dice_char or user.use_dice_char:
        xlog(
            user,
            "Adding character dice to chat"
            + (" (for this message only)." if not user.use_dice_char else "."),
        )

        jai_req.append_message(
            "user",
            "<system>\n"
            f"  Character d20 roll: {randint(1, 20)}.\n"
            "  A character roll is made on every message.\n"
            "  Use this only if it is relevant.\n"
            "</system>",
        )

    used_think = False
    if jai_req.use_preset:
        xlog(user, "Adding preset to chat")
        jai_req.append_message("assistant", jai_req.use_preset)
    used_prefill = False
    used_ooctrick = False
    used_btrick = False

    auto_menu_match = (
        _MENU_AUTO_REGEX.search(last_user_message.content)
        if rtype == "message" and not is_ooc_turn
        else None
    )
    if auto_menu_match:
        menu_kind = auto_menu_match.group(1).lower()
        menu_nsfw = bool(auto_menu_match.group(2))
        full_menu_cmd = f"-menu {menu_kind}{' nsfw' if menu_nsfw else ''}"
        picked_letter = choice("ABCDEFGHIJ")
        xlog(user, f"Menu Auto-Pick: {full_menu_cmd} -> Option {picked_letter}")

        stripped = _MENU_AUTO_REGEX.sub("", last_user_message.content).strip()
        last_user_message.content = (
            stripped
            if stripped
            else "[Continue the scene seamlessly using the auto-picked menu beat below.]"
        )

        extra_note = (
            " For activity menus, briefly kickstart the picked {{user}} initiative per <menu_resolution_handling> #5, then pivot straight into {{char}}'s raw reaction."
            if menu_kind == "activity"
            else ""
        )

        jai_req.append_message(
            "user",
            "<system>\n"
            f"  SILENT MENU AUTO-PICK ({full_menu_cmd} -> OPTION {picked_letter}):\n"
            f"  - In internal reasoning ONLY, map 10 distinct options (A-J) for `{full_menu_cmd}` obeying `<slot_diversity_architecture>` so each letter keeps its assigned category/intensity/cast-spread.\n"
            "  - Do NOT output `===`, headers, or the option list. Exit Menu-Only Mode.\n"
            f"  - Execute **Option {picked_letter}** directly inside standard 4-paragraph binary prose (`*narration*` and `\"dialogue\"`, zero `**`).{extra_note}\n"
            "</system>",
        )

    if (
        rtype == "message"
        and not is_ooc_turn
        and effective_reswipe
        and (rejected_drafts := _reswipe_load(user.xuid, reswipe_turn_hash))
    ):
        xlog(
            user,
            f"Applying ReSwipe divergence ({len(rejected_drafts)} rejected draft(s))",
        )
        excerpts_block = "\n\n".join(
            f"[Rejected Draft #{i + 1}]\n{item}"
            for i, item in enumerate(rejected_drafts)
        )
        jai_req.append_message(
            "user",
            "<system>\n"
            "  RESWIPE DIVERGENCE DIRECTIVE: The user rejected the earlier draft direction(s) below and regenerated for a fresh alternative.\n"
            "  - Preserve 100% of the active System Prompt, formatting, character canon, morality, and logical continuity.\n"
            "  - Do NOT reuse the same opening beat, phrasing, or menu concepts below. Deliver an equally high-quality, coherent, genuinely distinct alternative.\n\n"
            f"{excerpts_block}\n"
            "</system>",
        )

    if jai_req.use_noass or user.use_noass:
        xlog(
            user,
            "Applying NoAss to prompt"
            + (" (for this message only)." if not user.use_noass else "."),
        )

        separator = ": " if not used_btrick else ":\u2800"
        squashed = ""

        for message in jai_req.messages:
            if message.role == "assistant":
                squashed += f"\n\n{persona_name}{separator}{message.content}"
            elif message.role == "user" and not message.content.startswith(user_name):
                squashed += f"\n\n{user_name}{separator}{message.content}"
            else:  # the system message goes unprefixed
                squashed += f"\n\n{message.content}"

        jai_req.messages = [JaiMessage(content=squashed.strip(), role="assistant")]

        used_noass = True
    else:
        used_noass = False

    settings = {}

    for setting in [
        "temperature",
        "frequency_penalty",
        "repetition_penalty",
        "top_k",
        "top_p",
    ]:
        jai_req_advset = jai_req.advsettings.get(setting, False)
        user_advset = user.advsettings.get(setting, False)
        if jai_req_advset or user_advset:
            value = getattr(jai_req, setting)

            xlog(
                user,
                f"Adding advanced setting {setting} to model"
                + (" (for this message only)" if not user_advset else "")
                + f" with value `{value}`.",
            )

            settings[setting] = value

    if user.think_level and user.think_level != "default":
        xlog(user, f"Setting Gemini thinkingLevel to {user.think_level.upper()!r}")
        settings["thinking_level"] = user.think_level

    if jai_req.use_search or user.use_search:
        xlog(
            user,
            "Adding Google Search tool to model"
            + (" (for this message only)." if not user.use_search else "."),
        )

        settings["search"] = True

    if jai_req.use_fixturns or user.use_fixturns:
        xlog(
            user,
            "Fixing request turns"
            + (" (for this message only)." if not user.use_fixturns else "."),
        )

        if jai_req.messages[-1].role != "user":
            jai_req.messages.append(JaiMessage(content=".", role="user"))

    result = _handle_request(
        user.xuid,
        jai_req.api_key,
        jai_req.models,
        jai_req.messages,
        settings,
    )

    user.valid = result.metadata.api_key_valid

    if not result:
        track_stats(f"r.{rtype}.failed")

        if feedback := result.metadata.rejection_feedback:
            if feedback == "MAX_TOKENS":
                result.error += '\nTry increasing "Max tokens" in your Generation Settings or set it to zero to disable it.'
            elif not (
                used_btrick or used_ooctrick or used_prefill or used_think or used_noass
            ):
                result.error += (
                    "\nTry using one of: "
                    + "`//btrick on`, `//ooctrick on`, "
                    + "`//noass on`, "
                    + "`//prefill on`, `//think on`"
                )

        response.add_error(result.error, result.status)

        if result.extras:
            response.add_proxy_message(result.extras)

        return response

    if used_btrick:
        result.text = result.text.replace("\u2800", " ")

    if used_prefill and (metadata := clear_prefill(result, user.prefill_mode)):
        if metadata & 2:
            xlog(user, "Removed <starter> from response")
        if metadata & 4:
            xlog(user, "Removed matching code from response")

    if used_think:
        text = result.text

        # Try first to remove any thinking and then try to recover the response
        # Make sure to remove the tags as well

        t_open = text.find("<think>")  # len = 7
        t_close = text.find("</think>")  # len = 8
        thinking = None

        if -1 == t_open == t_close:
            xlog(user, "No thinking tags found")
        elif -1 < t_open < t_close:
            xlog(user, f"Removing thinking {t_open} to {t_close + 8}")
            thinking = text[t_open + 7 : t_close]
            text = text[:t_open] + text[t_close + 8 :]
        elif -1 < t_close:
            xlog(user, f"Removing thinking up until {t_close + 8}")
            thinking = text[:t_close]
            text = text[t_close + 8 :]
        else:
            xlog(user, "Removing thinking failure")

        r_open = text.find("<response>")  # len = 10
        r_close = text.find("</response>")  # len = 11

        if -1 == r_open == r_close:
            xlog(user, "No response tags found")
        elif -1 < r_open < r_close:
            xlog(user, f"Parsing response {r_open + 10} to {r_close}")
            text = text[r_open + 10 : r_close]
        elif -1 < r_open:
            xlog(user, f"Parsing response {r_open + 10} onwards")
            text = text[r_open + 10 :]
        else:
            xlog(user, "Parsing response failure")

        if user.think_text == "keep" and isinstance(thinking, str):
            xlog(user, "Thinking text kept")
            text = f"<think>\n{thinking}\n</think>\n{text}"

        result.text = text

    result.text = result.text.strip()

    if rtype == "message" and not is_ooc_turn and effective_reswipe and result.text:
        _reswipe_save(user.xuid, reswipe_turn_hash, result.text)

    xlog(user, f"Result text is {len(result.text.split())} words")

    response.add_message(result.text)

    if result.extras:
        response.add_proxy_message(result.extras)

    if usage := result.metadata.token_usage:
        xlog(user, f" - Prompt   tokens {usage.prompt_tokens}")
        xlog(user, f" - Response tokens {usage.completion_tokens}")
        xlog(user, f" - Thinking tokens {usage.reasoning_tokens}")
        xlog(user, f" - Total    tokens {usage.total_tokens}")
    else:
        xlog(user, " - No usage metadata")

    if not jai_req.quiet and user.do_show_banner(BANNER_VERSION):
        xlog(
            user, f"Showing{' new ' if not user.exists else ' '}user the latest banner"
        )
        response.add_message(BANNER)

    track_stats(f"r.{rtype}.succeeded")
    return response
