# Use your own model

## Use the model in your MCP client

Start `claudetube-mcp` over stdio. The default `host` provider delegates interpretation to the connected client, so the model or subscription you already use can analyze a transcript. If it accepts images, `get_frame_image` sends it a JPEG directly. `claude-code` remains supported in existing configuration files. When captions are unavailable, the server uses the selected transcription provider, which defaults to local Whisper.

## Run inference on the server

Install the optional adapter from the checkout with `pip install ".[mcp,litellm]"`. Set the model in `.claudetube/config.yaml` in the server's working directory or in `$CLAUDETUBE_ROOT/config.yaml` (normally `~/.claudetube/config.yaml` on macOS and Linux). Supply referenced environment variables to the server process.

```yaml
providers:
  litellm:
    model: ${VIDEO_MODEL}
    api_base: ${VIDEO_API_BASE}
    api_key: ${VIDEO_API_KEY}
  preferences:
    reasoning: litellm
    vision: litellm
```

For an OpenAI-compatible chat endpoint, set `VIDEO_MODEL` to `openai/<exact deployment ID>` and `VIDEO_API_BASE` to its API base URL, including the version path it expects. For a LiteLLM-supported vendor, use its provider/model identifier and omit `api_base` to use the vendor endpoint. Use the authentication scheme required by that endpoint. The model ID can include mixed case and slashes. The model must accept image inputs to serve the `vision` preference. A text-only deployment can serve `reasoning` while the MCP host or a different adapter handles images.

For text embeddings, set `preferences.embedding` to a qualified embedding model or a configured adapter that implements the embedding protocol. The LiteLLM embedding adapter uses scene text.

For a per-call override, MCP tools with a `provider` argument and the CLI `extract-entities --provider` option accept a qualified LiteLLM identifier such as `vendor/Exact-Model-ID`. This form uses the vendor credentials available to the server. Use `provider: litellm` to select the endpoint and credentials in the saved profile.

Native adapters also accept their model and credentials under the corresponding provider key. An explicit model or option on a Python call takes precedence over the saved configuration. Restart the server after editing the file, run `claudetube validate-config`, and inspect `list_providers_tool` for the active preferences. See the [LiteLLM provider list](https://docs.litellm.ai/docs/providers) and the [full configuration example](../../examples/config.full.yaml).

## Add an adapter for a different protocol

A Python distribution installed in the MCP server environment can register a provider under a unique lowercase name. Implement `claudetube.providers.base.Provider` and the protocol for each capability the adapter exposes. Return those capabilities in `info` and implement `is_available()` for the local setup.

```toml
[project.entry-points."claudetube.providers"]
company-inference = "company_video.adapter:CompanyProvider"
```

Set a capability preference to `company-inference`. Constructor arguments come from `providers.company-inference` in the same YAML file. The server discovers the installed entry point on restart.
