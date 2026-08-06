"""
ComfyUI-LlamaOmni — llama.cpp / llama-server nodes for ComfyUI.

WHY THIS PACK EXISTS
Ollama gates multimodal capability behind its own runtime support. A model can
be omni upstream and still be refused: `nemotron_h_omni` reports only
['completion','vision','tools','thinking'] under Ollama, so audio requests 400.
llama.cpp is upstream of that runtime — models get audio there first, and the
GGUFs worth using are often published by ggml-org itself.

DESIGN
Everything goes through llama-server's OpenAI-compatible /v1/chat/completions.
Audio rides as `input_audio`, images as `image_url` data URIs, ordered
audio -> images -> text (what the multimodal encoders expect).

Deliberate differences from the Ollama pack, each for a reason:
  * `history` (a JSON messages list) replaces Ollama's opaque `context` token
    array. llama-server has no resumable token blob, and a messages list is
    portable across models and inspectable when something goes wrong.
  * No capability pre-flight. llama-server has no /api/show; /props reports the
    loaded model, which is checked at connectivity rather than per request.
  * `keep_alive` is absent. llama-swap owns model lifetime via its own config.
"""

import base64
import io
import json
import urllib.error
import urllib.request
import wave

import numpy as np
from PIL import Image
from server import PromptServer
from aiohttp import web

DEFAULT_URL = "http://127.0.0.1:8000"

# llama-swap loads a model on first request. A 30B cold start can take a minute
# or more, and the failure mode of a short timeout is an opaque socket error
# that looks like the server is down.
CONNECT_TIMEOUT = 30
GENERATE_TIMEOUT = 1800


# --------------------------------------------------------------------------- #
# HTTP                                                                         #
# --------------------------------------------------------------------------- #

def _read_body(r, endpoint):
    """Decode a 2xx response body as JSON, tolerantly.

    Not every 2xx carries JSON. llama-swap answers POST /api/models/unload with
    {"msg":"ok"} but POST /api/models/unload/<id> with text/plain "OK", and a
    bare json.loads() on the latter raises 'Expecting value: line 1 column 1
    (char 0)' -- an error naming neither the endpoint nor the body, which reads
    like a transport failure even though the request SUCCEEDED.

    Empty body -> {}. Unparseable non-empty body -> RuntimeError carrying the
    status, content type and raw text, so the next one of these is obvious.
    """
    raw = r.read()
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        # Not an error: the request returned 2xx. Hand the text back under _raw
        # with enough context to identify it, and let the caller decide.
        return {"_raw": raw.decode("utf-8", "replace")[:500],
                "_endpoint": endpoint,
                "_status": r.status,
                "_content_type": r.headers.get("Content-Type")}


def _get(url, path, timeout=CONNECT_TIMEOUT):
    endpoint = url.rstrip("/") + path
    req = urllib.request.Request(endpoint)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return _read_body(r, endpoint)


def _post(url, path, body, timeout=GENERATE_TIMEOUT, expect_json=True):
    """POST JSON. With expect_json=False the body comes back as text and is never
    parsed -- for endpoints that legitimately answer in plain text.

    Measured against llama-swap: POST /api/models/unload answers
    `200 application/json {"msg":"ok"}`, but POST /api/models/unload/<id> answers
    `200 text/plain OK`. Parsing the second raised "Expecting value: line 1
    column 1 (char 0)", which unload_model() then reported as a FAILURE -- while
    the unload had in fact succeeded.
    """
    endpoint = url.rstrip("/") + path
    req = urllib.request.Request(
        endpoint, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if not expect_json:
                return r.read().decode("utf-8", "replace").strip()
            return _read_body(r, endpoint)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(
            f"[LlamaOmni] request failed ({e.code}) at {endpoint}: {detail}"
        ) from None
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"[LlamaOmni] could not reach {endpoint}: {e.reason}. "
            f"Is llama-server / llama-swap running?"
        ) from None


def running_models(url):
    """llama-swap GET /running — what is actually resident right now."""
    try:
        d = _get(url, "/running")
        items = d.get("running", d) if isinstance(d, dict) else d
        out = []
        for it in (items or []):
            out.append(it.get("model") if isinstance(it, dict) else str(it))
        return [m for m in out if m]
    except Exception:
        return []


def unload_model(url, model=None, debug=False):
    """Free VRAM via llama-swap.

    POST /api/models/unload/<id> unloads one; POST /api/models/unload unloads
    all. A bare llama-server has neither and holds the model for its process
    lifetime -- so a failure here is reported, never raised, since it must not
    take down a generation that otherwise succeeded.

    expect_json=False because the two routes disagree: unload-all answers with
    JSON, unload-one with text/plain "OK". Neither body is used -- reaching a 2xx
    without an exception IS the success signal.
    """
    import urllib.parse
    path = ("/api/models/unload/" + urllib.parse.quote(model, safe="")
            if model else "/api/models/unload")
    try:
        _post(url, path, {}, timeout=120, expect_json=False)
        print(f"[LlamaOmni] unloaded {model or 'all models'}")
        return True
    except Exception as e:
        if debug:
            # Blaming "bare llama-server" for every failure is what sent a wrong
            # diagnosis for a JSON-parse bug that fired AFTER a successful unload.
            # A 404 is still ambiguous: with a model id it usually means the id is
            # unknown, since /api/models/unload/<id> and an absent route look the
            # same from here. Only the no-model form pins it on the endpoint.
            if "(404)" in str(e) and model:
                print(f"[LlamaOmni] unload 404 for model {model!r}. Either the "
                      f"server does not know that id (check it against the model "
                      f"list) or there is no unload endpoint -- only llama-swap "
                      f"has one, a bare llama-server does not.")
            elif "(404)" in str(e):
                print(f"[LlamaOmni] no unload endpoint at {url} -- a bare "
                      f"llama-server has none, only llama-swap does. The model "
                      f"stays resident for the server's process lifetime.")
            else:
                print(f"[LlamaOmni] unload of {model or 'all models'} failed: {e}")
        return False


def list_models(url):
    """Model ids, or [] on any failure. Convenience wrapper -- callers that
    need to tell 'server down' from 'server up, no models' must use
    list_models_detailed(), because those two demand completely different
    fixes and an empty list cannot distinguish them."""
    return list_models_detailed(url)[0]


def list_models_detailed(url):
    """Returns (models, error). error is None on success.

    The distinction matters: an unreachable server and a server with an empty
    config both yield zero models, and reporting the second when it is the
    first sends you debugging the wrong thing entirely.
    """
    try:
        data = _get(url, "/v1/models").get("data", [])
        return [m.get("id") for m in data if m.get("id")], None
    except urllib.error.HTTPError as e:
        return [], f"HTTP {e.code} from {url}/v1/models"
    except urllib.error.URLError as e:
        return [], (f"cannot reach {url} ({e.reason}). llama-swap / "
                    f"llama-server is not running on that port.")
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"


def server_props(url):
    """llama-server /props — the closest thing to a capability report.

    There is no field that says 'this model accepts audio'. The presence of a
    multimodal projector is the best available signal, and even that does not
    distinguish a vision projector from an audio one. Treated as advisory:
    surfaced to the user, never used to block a request.
    """
    try:
        return _get(url, "/props")
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# Media encoding                                                               #
# --------------------------------------------------------------------------- #

def audio_to_wav_b64(audio_dict, target_sr=16000):
    """ComfyUI AUDIO -> base64 mono 16kHz 16-bit WAV.

    16k mono with a full WAV header is what the audio encoders expect; raw PCM
    and odd sample rates fail silently rather than erroring.
    """
    waveform = audio_dict["waveform"]
    sample_rate = int(audio_dict["sample_rate"])
    if waveform.dim() == 3:
        waveform = waveform[0]
    a = waveform.cpu().numpy()
    if a.ndim == 2:
        a = a.mean(axis=0)
    if sample_rate != target_sr:
        n = int(round(len(a) * target_sr / sample_rate))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)
    pcm = (np.clip(a, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def images_to_png_b64(images, max_frames=0):
    """ComfyUI IMAGE batch -> list of base64 PNGs."""
    if images is None:
        return []
    out = []
    total = images.shape[0]
    idxs = range(total)
    if max_frames and total > max_frames:
        # Evenly spaced rather than the first N: a clip's meaning is rarely in
        # its opening frames.
        step = total / float(max_frames)
        idxs = [int(i * step) for i in range(max_frames)]
    for i in idxs:
        arr = (images[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return out


def build_content(prompt, audio_b64=None, images_b64=None):
    """Audio, then images, then text — the order the encoders expect."""
    content = []
    if audio_b64:
        content.append({"type": "input_audio",
                        "input_audio": {"data": audio_b64, "format": "wav"}})
    for img in (images_b64 or []):
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img}"}})
    content.append({"type": "text", "text": prompt})
    return content


# --------------------------------------------------------------------------- #
# Thinking                                                                     #
# --------------------------------------------------------------------------- #

def split_thinking(text):
    """Separate <think>...</think> from the answer.

    Models emit reasoning inline regardless of request flags, and a leaked
    trace in a training caption is worse than a slow one — with identical
    captions across a dataset, one polluted sample is a measurable fraction of
    the signal. Always split; never hand a trace back as content.
    """
    if not text:
        return "", None
    thinking = None
    for open_tag, close_tag in (("<think>", "</think>"),
                                ("<thinking>", "</thinking>"),
                                ("<reasoning>", "</reasoning>")):
        if open_tag in text and close_tag in text:
            head, _, rest = text.partition(open_tag)
            trace, _, tail = rest.partition(close_tag)
            thinking = trace.strip()
            text = (head + tail).strip()
            break
    return text.strip(), thinking


# --------------------------------------------------------------------------- #
# Routes (populate the model dropdown, same pattern as the Ollama pack)        #
# --------------------------------------------------------------------------- #

@PromptServer.instance.routes.post("/llamaomni/get_models")
async def _route_get_models(request):
    data = await request.json()
    models, error = list_models_detailed(data.get("url", DEFAULT_URL))
    return web.json_response({"models": models, "error": error})


@PromptServer.instance.routes.post("/llamaomni/unload")
async def _route_unload(request):
    data = await request.json()
    url = data.get("url", DEFAULT_URL)
    ok = unload_model(url, data.get("model") or None, debug=True)
    return web.json_response({"ok": ok, "running": running_models(url)})


@PromptServer.instance.routes.post("/llamaomni/props")
async def _route_props(request):
    data = await request.json()
    return web.json_response(server_props(data.get("url", DEFAULT_URL)))


# --------------------------------------------------------------------------- #
# Nodes                                                                        #
# --------------------------------------------------------------------------- #

class LlamaConnectivity:
    """Server + model selection. Mirrors OllamaConnectivityV2."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {
                    "multiline": False, "default": DEFAULT_URL,
                    "tooltip": "llama-server or llama-swap base URL. llama-swap "
                               "defaults to :8000, a bare llama-server to :8080.",
                }),
                # Empty tuple = populated by web/js/LlamaNode.js from /v1/models.
                "model": ((), {
                    "tooltip": "Models the server reports at /v1/models. Under "
                               "llama-swap these are the names in its config, "
                               "and selecting one causes a swap on first use.",
                }),
                "unload_after": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Ask llama-swap to unload the model after "
                               "generation. Ignored by a bare llama-server, "
                               "which holds the model for its process lifetime.",
                }),
            },
        }

    RETURN_TYPES = ("LLAMA_CONNECTIVITY",)
    RETURN_NAMES = ("connectivity",)
    FUNCTION = "connect"
    CATEGORY = "LlamaOmni"

    def connect(self, url, model, unload_after):
        props = server_props(url)
        loaded = props.get("model_path") or props.get("default_generation_settings", {}).get("model")
        if loaded:
            print(f"[LlamaOmni] {url} — selected '{model}' (server currently holds: {loaded})")
        else:
            print(f"[LlamaOmni] {url} — selected '{model}'")
        return ({"url": url, "model": model, "unload_after": unload_after},)


class LlamaOptions:
    """Sampling parameters. Separate node so one set can feed several calls."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "temperature": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 200}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "max_tokens": ("INT", {
                    "default": 512, "min": 1, "max": 131072,
                    "tooltip": "Cap on the RESPONSE only, not context. Captions "
                               "want this low; a runaway model is the usual "
                               "cause of a caption run taking hours.",
                }),
                "seed": ("INT", {
                    "default": -1, "min": -1, "max": 0xFFFFFFFF,
                    "tooltip": "-1 = random. Fix it when comparing prompts, or "
                               "differences you see are partly sampling noise.",
                }),
            },
        }

    RETURN_TYPES = ("LLAMA_OPTIONS",)
    RETURN_NAMES = ("options",)
    FUNCTION = "make"
    CATEGORY = "LlamaOmni"

    def make(self, temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, seed):
        o = {"temperature": temperature, "top_p": top_p, "top_k": top_k,
             "min_p": min_p, "repeat_penalty": repeat_penalty,
             "max_tokens": max_tokens}
        if seed >= 0:
            o["seed"] = seed
        return (o,)


class LlamaGenerate:
    """Text / vision / audio generation against llama-server."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "connectivity": ("LLAMA_CONNECTIVITY",),
                "system": ("STRING", {
                    "multiline": True, "default": "You are a helpful assistant.",
                }),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "think": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Ask the model to reason before answering. Helps "
                               "where there is something to be RIGHT about — "
                               "constraints, rules, structured extraction. Hurts "
                               "open creative work (planning flattens voice) and "
                               "is pure overhead for captioning. Traces are "
                               "always split into the `thinking` output and "
                               "never left in `text`.",
                }),
                "keep_history": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Append this exchange to the history output so it "
                               "can be fed back in for a multi-turn chat.",
                }),
                "max_frames": ("INT", {
                    "default": 0, "min": 0, "max": 256,
                    "tooltip": "Cap on images sampled from an IMAGE batch. 0 = "
                               "all. Frames are taken evenly across the batch, "
                               "not from the front.",
                }),
                "send_enable_thinking_kwarg": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Send chat_template_kwargs.enable_thinking to the "
                               "server. OFF by default because it BREAKS some "
                               "templates - on Qwen3-Omni it corrupts the prompt "
                               "and returns a bare role marker instead of an "
                               "answer. Qwen3.6 supports it. Turn it on only for "
                               "a model you have confirmed accepts it; it saves "
                               "the tokens the model would spend thinking. "
                               "Reasoning traces are stripped from `text` either "
                               "way.",
                }),
                "debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "options": ("LLAMA_OPTIONS",),
                "history": ("STRING", {"forceInput": True}),
                "json_schema": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "JSON schema for constrained output. llama.cpp "
                               "enforces it with a grammar, so the result parses "
                               "or the request fails — unlike prompt-level "
                               "pleading for JSON.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "thinking", "history")
    FUNCTION = "generate"
    CATEGORY = "LlamaOmni"

    def generate(self, connectivity, system, prompt, think, keep_history,
                 max_frames, debug, images=None, audio=None, options=None,
                 history=None, json_schema="", send_enable_thinking_kwarg=False):
        url = connectivity["url"]
        model = connectivity["model"]

        audio_b64 = audio_to_wav_b64(audio) if audio is not None else None
        images_b64 = images_to_png_b64(images, max_frames) if images is not None else []

        messages = []
        if history:
            try:
                prior = json.loads(history)
                if isinstance(prior, list):
                    messages.extend(prior)
            except json.JSONDecodeError:
                print("[LlamaOmni] history is not valid JSON; starting a new "
                      "conversation rather than discarding the request.")
        if system and not any(m.get("role") == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": system})
        messages.append({"role": "user",
                         "content": build_content(prompt, audio_b64, images_b64)})

        body = {"model": model, "messages": messages, "stream": False}
        if options:
            body.update(options)
        # NOT sent by default. "harmlessly ignored by templates that do not
        # implement it" was wrong: on Qwen3-Omni it CORRUPTS the template --
        # the model emits a bare role marker (' user', 4 tokens) and stops,
        # which reads as "audio is broken" rather than as a template fault.
        # Qwen3.6 accepts it, so it is model-dependent and the user's call.
        # Reasoning traces are stripped from the answer either way.
        if send_enable_thinking_kwarg:
            body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        if json_schema.strip():
            try:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "strict": True,
                                    "schema": json.loads(json_schema)},
                }
            except json.JSONDecodeError as e:
                raise ValueError(f"[LlamaOmni] json_schema is not valid JSON: {e}") from None

        if debug:
            print(f"--- LlamaOmni {url} | model={model} | "
                  f"audio={'yes' if audio_b64 else 'no'} | "
                  f"images={len(images_b64)} | think={think} | "
                  f"history={len(messages) - 1} prior message(s) ---")

        payload = _post(url, "/v1/chat/completions", body)
        message = (payload.get("choices") or [{}])[0].get("message", {}) or {}
        raw = message.get("content") or ""
        text, inline_thinking = split_thinking(raw)
        thinking = (message.get("reasoning_content")
                    or message.get("reasoning")
                    or inline_thinking)

        if not text.strip():
            # Report what the SERVER said rather than guessing at a cause. The
            # previous version blamed a missing audio projector, which sent
            # debugging in the wrong direction when the real fault was a
            # corrupted chat template.
            usage = payload.get("usage") or {}
            finish = (payload.get("choices") or [{}])[0].get("finish_reason")
            bits = [f"finish_reason={finish}",
                    f"prompt_tokens={usage.get('prompt_tokens')}",
                    f"completion_tokens={usage.get('completion_tokens')}"]
            if thinking:
                bits.append("reasoning_content was populated — the answer may "
                            "have gone there")
            print(f"[LlamaOmni] EMPTY response. {' | '.join(bits)}")
            if finish == "length":
                print("  -> hit the token limit. Raise max_tokens, or turn think "
                      "off so reasoning does not consume the budget.")
            elif (usage.get("completion_tokens") or 0) <= 8:
                print("  -> the model stopped almost immediately, which usually "
                      "means a malformed prompt rather than an empty answer. If "
                      "send_enable_thinking_kwarg is ON, turn it OFF: that kwarg "
                      "corrupts some chat templates (Qwen3-Omni among them).")
            if audio_b64:
                secs = len(audio_b64) * 3 // 4 // 32000
                print(f"  -> audio was attached (~{secs}s). Compare prompt_tokens "
                      f"against a text-only run: audio adds roughly 18 tokens per "
                      f"second, so a count matching your text alone means the "
                      f"audio never reached the model.")

        out_history = ""
        if keep_history:
            messages.append({"role": "assistant", "content": text})
            out_history = json.dumps(messages)

        if connectivity.get("unload_after"):
            unload_model(url, model, debug=debug)

        return (text, thinking or "", out_history)


class LlamaUnload:
    """Free VRAM on demand, sequenced inside a workflow.

    Exists because the failure it prevents is expensive and silent: a 25GB
    model idling behind a video generation does not error, it just makes
    everything slower until the TTL expires. `passthrough` gives ComfyUI a
    dependency edge so this runs BEFORE whatever consumes it, rather than
    whenever the scheduler feels like it.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"multiline": False, "default": DEFAULT_URL}),
                "scope": (["all models", "one model"], {
                    "default": "all models",
                    "tooltip": "'all models' is the safe default before a "
                               "generation: llama-swap may hold something you "
                               "did not load in this workflow.",
                }),
                "model": ("STRING", {
                    "multiline": False, "default": "",
                    "tooltip": "Only used when scope is 'one model'.",
                }),
            },
            "optional": {
                "passthrough": ("*", {
                    "tooltip": "Wire anything through to force ordering — this "
                               "node runs before whatever consumes its output.",
                }),
            },
        }

    RETURN_TYPES = ("*", "STRING")
    RETURN_NAMES = ("passthrough", "still_running")
    FUNCTION = "unload"
    CATEGORY = "LlamaOmni"
    OUTPUT_NODE = False

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")   # always run; VRAM state is not cacheable

    def unload(self, url, scope, model, passthrough=None):
        before = running_models(url)
        unload_model(url, model.strip() if scope == "one model" and model.strip() else None,
                     debug=True)
        after = running_models(url)
        if before and not after:
            print(f"[LlamaOmni] freed: {', '.join(before)}")
        elif after:
            print(f"[LlamaOmni] still resident: {', '.join(after)}")
        return (passthrough, ", ".join(after))


NODE_CLASS_MAPPINGS = {
    "LlamaConnectivity": LlamaConnectivity,
    "LlamaOptions": LlamaOptions,
    "LlamaGenerate": LlamaGenerate,
    "LlamaUnload": LlamaUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LlamaConnectivity": "Llama Connectivity",
    "LlamaOptions": "Llama Options",
    "LlamaGenerate": "Llama Generate",
    "LlamaUnload": "Llama Unload (free VRAM)",
}
