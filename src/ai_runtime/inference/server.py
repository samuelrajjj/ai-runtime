import json
import os
import secrets
import socket
import subprocess
import tempfile
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from urllib.error import URLError, HTTPError
from urllib.request import (
    Request,
    ProxyHandler,
    build_opener,
)

from ai_runtime.paths import (
    CACHE_DIR,
    LLAMA_CPP_DIR,
)

from ai_runtime.runtimes.llama_cpp import (
    LLAMA_VERSION,
    find_executable,
)

from ai_runtime.planning.native import (
    ProjectionConfig,
    validate_config,
)

from collections.abc import Callable

from ai_runtime.inference.streaming import (
    StreamResult,
    iter_chat_chunks,
)

from ai_runtime.monitoring.resources import (
    ResourceMonitor,
    ResourceSummary,
    print_resource_summary,
)

@dataclass(frozen=True)
class InferenceConfig:
    projection: ProjectionConfig = field(
        default_factory=ProjectionConfig
    )

    threads: int = 6
    batch_threads: int = 6

    device: str | None = None

    reasoning: str = "off"


def build_server_args(
    model: Path,
    config: InferenceConfig,
    port: int,
    alias: str,
) -> list[str]:

    projection = config.projection

    validate_config(projection)

    if config.threads <= 0:
        raise ValueError("Invalid thread count.")

    if config.batch_threads <= 0:
        raise ValueError("Invalid batch thread count.")

    if config.reasoning not in ("on", "off", "auto"):
        raise ValueError("Invalid reasoning mode.")

    if not 1 <= port <= 65535:
        raise ValueError("Invalid server port.")

    args = [
        "-m", str(model.resolve()),

        "-c", str(projection.context_length),

        "-ngl", str(projection.gpu_layers),

        "-b", str(projection.batch_size),

        "-ub", str(projection.micro_batch_size),

        "-np", str(projection.sequences),

        "-ctk", projection.cache_type_k,

        "-ctv", projection.cache_type_v,

        "-fa", projection.flash_attention,

        "-t", str(config.threads),

        "-tb", str(config.batch_threads),

        "--reasoning", config.reasoning,

        "--host", "127.0.0.1",

        "--port", str(port),

        "--alias", alias,

        "--fit", "off",

        "--no-webui",
    ]

    if config.device is not None:
        args.extend([
            "--device", config.device
        ])

    if config.device == "none":
        args.append("--no-op-offload")

    return args

def find_available_port() -> int:
    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as server:

        server.bind(("127.0.0.1", 0))

        return server.getsockname()[1]

class InferenceServer:

    def __init__(
        self,
        model: Path,
        config: InferenceConfig,
    ):
        self.model = model.expanduser().resolve()

        self.config = config

        self.port: int | None = None

        self.process: subprocess.Popen | None = None

        self.log_path: Path | None = None

        self.api_key = secrets.token_urlsafe(32)

        self.alias = (
            "ai-runtime-" + secrets.token_hex(8)
        )

        # Never send localhost requests through a proxy
        self.opener = build_opener(
            ProxyHandler({})
        )

        self.startup_seconds: float | None = None

        self.startup_resources: ResourceSummary | None = None

        self.startup_monitor_error: str | None = None

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError(
                "Server has not started."
            )

        return f"http://127.0.0.1:{self.port}"

    @property
    def running(self) -> bool:
        return (
            self.process is not None
            and self.process.poll() is None
        )

    def request(
        self,
        endpoint: str,
        payload: dict | None = None,
        timeout: float = 30,
    ) -> dict[str, Any]:

        data = None

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")

        request = Request(
            self.base_url + endpoint,

            data=data,

            headers={
                "Content-Type": "application/json",

                "Authorization":
                    f"Bearer {self.api_key}",
            },

            method="POST" if payload is not None
            else "GET",
        )

        with self.opener.open(
            request,
            timeout=timeout,
        ) as response:

            return json.load(response)

    def start(
        self,
        timeout: float = 120,
    ) -> None:

        if self.running:
            raise RuntimeError(
                "Server is already running."
            )

        if not self.model.is_file():
            raise FileNotFoundError(self.model)

        directory = (
            LLAMA_CPP_DIR
            / LLAMA_VERSION
            / "vulkan"
        )

        executable = find_executable(
            directory,
            "llama-server",
        ).resolve()

        self.port = find_available_port()

        args = build_server_args(
            model=self.model,
            config=self.config,
            port=self.port,
            alias=self.alias,
        )

        logs_dir = CACHE_DIR / "logs"

        logs_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("LLAMA_ARG_")
            and key != "HF_TOKEN"
        }

        # Documented llama-server API key variable
        environment["LLAMA_API_KEY"] = self.api_key

        startup_begin = time.perf_counter()

        self.startup_seconds = None
        self.startup_resources = None
        self.startup_monitor_error = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=logs_dir,
                prefix="llama-server-",
                suffix=".log",
                delete=False,
            ) as log:

                self.log_path = Path(log.name)

                self.process = subprocess.Popen(
                    [str(executable), *args],

                    cwd=executable.parent,

                    env=environment,

                    stdin=subprocess.DEVNULL,

                    stdout=log,

                    stderr=subprocess.STDOUT,

                    start_new_session=(os.name == "posix"),

                    creationflags=(
                        subprocess.CREATE_NEW_PROCESS_GROUP
                        if os.name == "nt"
                        else 0
                    ),
                )

            print(
                f"Starting llama-server on port "
                f"{self.port}..."
            )

            print(f"Log file: {self.log_path}")

            with ResourceMonitor(
                self.process.pid
            ) as monitor:

                self.wait_until_ready(timeout)

                ready_at = time.perf_counter()

            self.startup_seconds = (
                ready_at - startup_begin
            )

            self.startup_resources = monitor.summary

            self.startup_monitor_error = monitor.error

        except BaseException:
            self.stop()
            raise

    def wait_until_ready(
        self,
        timeout: float,
    ) -> None:

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            if not self.running:
                raise RuntimeError(
                    "Inference server exited during "
                    f"startup. Check: {self.log_path}"
                )

            try:
                health = self.request(
                    "/health",
                    timeout=2,
                )

                if health.get("status") == "ok":

                    models = self.request(
                        "/v1/models",
                        timeout=2,
                    )

                    model_ids = {
                        item.get("id")
                        for item in models.get("data", [])
                    }

                    if (
                        self.alias in model_ids
                        and self.running
                    ):
                        print("Inference server ready.")
                        return

            except (
                URLError,
                TimeoutError,
                ConnectionError,
            ):
                pass

            time.sleep(0.25)

        raise TimeoutError(
            "Inference server startup timed out. "
            f"Check: {self.log_path}"
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        timeout: float = 300,
    ) -> dict[str, Any]:

        if not self.running:
            raise RuntimeError(
                "Inference server is not running."
            )

        if not messages:
            raise ValueError("Messages cannot be empty.")

        if max_tokens <= 0:
            raise ValueError("Invalid token limit.")

        return self.request(
            endpoint="/v1/chat/completions",

            payload={
                "model": self.alias,

                "messages": messages,

                "max_tokens": max_tokens,

                "temperature": temperature,

                "stream": False,
            },

            timeout=timeout,
        )
    
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        on_text: Callable[[str], None],
        max_tokens: int = 256,
        temperature: float = 0.7,
        timeout: float = 300,
    ) -> StreamResult:

        if not self.running:
            raise RuntimeError(
                "Inference server is not running."
            )

        if not messages:
            raise ValueError("Messages cannot be empty.")

        if max_tokens <= 0:
            raise ValueError("Invalid token limit.")

        payload = {
            "model": self.alias,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "timings_per_token": True,
        }

        request = Request(
            self.base_url + "/v1/chat/completions",

            data=json.dumps(payload).encode("utf-8"),

            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {self.api_key}",
            },

            method="POST",
        )

        content_parts = []
        timings = {}
        finish_reason = None
        first_text = None

        started_at = time.perf_counter()

        with self.opener.open(
            request,
            timeout=timeout,
        ) as response:

            if response.headers.get_content_type() != (
                "text/event-stream"
            ):
                raise RuntimeError(
                    "Expected an SSE response."
                )

            for chunk in iter_chat_chunks(response):

                chunk_timings = chunk.get("timings")

                if isinstance(chunk_timings, dict):
                    timings.update(chunk_timings)

                for choice in chunk.get("choices", []):

                    if choice.get("index", 0) != 0:
                        continue

                    delta = choice.get("delta") or {}

                    text = delta.get("content")

                    if isinstance(text, str) and text:

                        if first_text is None:
                            first_text = (
                                time.perf_counter()
                                - started_at
                            )

                        content_parts.append(text)

                        on_text(text)

                    reason = choice.get("finish_reason")

                    if reason is not None:
                        finish_reason = reason

        return StreamResult(
            content="".join(content_parts),

            first_text_seconds=first_text,

            elapsed_seconds=(
                time.perf_counter() - started_at
            ),

            finish_reason=finish_reason,

            timings=timings,
        )

    def stop(self) -> None:
        process = self.process

        if process is None:
            return

        try:
            if process.poll() is None:
                print("Stopping inference server...")

                process.terminate()

                try:
                    process.wait(timeout=10)

                except (
                    subprocess.TimeoutExpired,
                    KeyboardInterrupt,
                ):
                    process.kill()
                    process.wait()

        finally:
            if process.poll() is not None:
                self.process = None
                self.port = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.stop()

def main() -> None:
    import argparse

    from ai_runtime.models.registry import (
        get_registered_summary,
    )

    parser = argparse.ArgumentParser(
        description="AI Runtime local chat"
    )

    parser.add_argument("model", type=Path)

    parser.add_argument(
        "--context", type=int, default=4096
    )

    parser.add_argument(
        "--threads", type=int, default=6
    )

    parser.add_argument(
        "--batch-threads", type=int, default=6
    )

    parser.add_argument(
        "--gpu-layers", type=int, default=999
    )

    parser.add_argument(
        "--batch-size", type=int, default=512
    )

    parser.add_argument(
        "--micro-batch-size", type=int, default=512
    )

    parser.add_argument(
        "--cpu-only", action="store_true"
    )

    args = parser.parse_args()

    projection = ProjectionConfig(
        context_length=args.context,

        gpu_layers=(
            0 if args.cpu_only
            else args.gpu_layers
        ),

        batch_size=args.batch_size,

        micro_batch_size=args.micro_batch_size,
    )

    config = InferenceConfig(
        projection=projection,

        threads=args.threads,

        batch_threads=args.batch_threads,

        device="none" if args.cpu_only else None,
    )

    try:
        summary = get_registered_summary(args.model)

        if args.context > summary["context_length"]:
            raise ValueError(
                "Context exceeds model limit."
            )

        messages = []

        with InferenceServer(
            args.model,
            config,
        ) as server:
            
            if server.startup_seconds is not None:
                print(
                    f"\nStartup latency: "
                    f"{server.startup_seconds:.3f}s"
                )

            print_resource_summary(
                server.startup_resources
            )

            if server.startup_monitor_error:
                print(
                    "Monitoring warning:",
                    server.startup_monitor_error,
                )

            print()
            print("AI Runtime Chat")
            print(f"Model: {summary['name']}")
            print("Type /exit to quit.")
            print("Type /clear to clear chat history.")

            while True:

                prompt = input("\nYou: ").strip()

                if prompt == "/exit":
                    break

                if prompt == "/clear":
                    messages.clear()
                    print("Conversation cleared.")
                    continue

                if not prompt:
                    continue

                messages.append({
                    "role": "user",
                    "content": prompt,
                })

                print("\nAssistant: ", end="", flush=True)

                with ResourceMonitor(
                    server.process.pid
                ) as monitor:

                    result = server.stream_chat(
                        messages=messages,

                        on_text=lambda text: print(
                            text,
                            end="",
                            flush=True,
                        ),
                    )

                print()

                messages.append({
                    "role": "assistant",
                    "content": result.content,
                })

                timings = result.timings

                ttft = (
                    f"{result.first_text_seconds:.3f}s"
                    if result.first_text_seconds is not None
                    else "N/A"
                )

                prompt_speed = timings.get("prompt_per_second")
                generation_speed = timings.get("predicted_per_second")

                prompt_display = (
                    f"{prompt_speed:.2f} t/s"
                    if isinstance(prompt_speed, (int, float))
                    else "N/A"
                )

                generation_display = (
                    f"{generation_speed:.2f} t/s"
                    if isinstance(generation_speed, (int, float))
                    else "N/A"
                )

                print(
                    f"\nTTFT: {ttft}"
                    f" | Prompt: {prompt_display}"
                    f" | Generation: {generation_display}"
                    f" | Elapsed: {result.elapsed_seconds:.2f}s"
                )

                print(
                    f"Finish reason: {result.finish_reason}"
                )

                print_resource_summary(
                    monitor.summary
                )

                if monitor.error:
                    print(
                        "Monitoring warning:",
                        monitor.error,
                    )

    except (KeyboardInterrupt, EOFError):
        print("\nChat ended.")

    except (
        ValueError,
        OSError,
        RuntimeError,
    ) as exc:
        parser.exit(
            status=1,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()