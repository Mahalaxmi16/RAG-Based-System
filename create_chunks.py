import argparse
import importlib
import multiprocessing
import os
import sys
import traceback
from pathlib import Path
from typing import Any
import getpass

from unused.stt import (
    SUPPORTED_AUDIO_EXTS,
    default_json_path,
    load_cached_transcription,
    save_transcription,
    transcribe_with_openai,
    transcribe_with_whisper,
)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def parse_audio_metadata(audio_path: Path) -> dict[str, str]:
    stem = audio_path.stem
    if "_" in stem:
        number, title = stem.split("_", 1)
    else:
        number, title = "unknown", stem
    return {
        "number": number,
        "title": title,
    }


def to_chunk_json(data: dict[str, Any], audio_path: Path) -> dict[str, Any]:
    metadata = parse_audio_metadata(audio_path)
    chunks = []

    if isinstance(data.get("chunks"), list) and data["chunks"]:
        for chunk in data["chunks"]:
            if not isinstance(chunk, dict):
                continue
            chunks.append(
                {
                    **metadata,
                    "start": chunk.get("start"),
                    "end": chunk.get("end"),
                    "text": chunk.get("text", ""),
                }
            )
    else:
        for segment in data.get("segments", []):
            chunks.append(
                {
                    **metadata,
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "text": segment.get("text", ""),
                }
            )

    if not chunks and isinstance(data.get("text"), str) and data.get("text").strip():
        chunks.append(
            {
                **metadata,
                "start": 0.0,
                "end": None,
                "text": data.get("text", "").strip(),
            }
        )

    return {
        **metadata,
        "source_audio": str(audio_path),
        "provider": data.get("provider", "cache"),
        "model": data.get("model"),
        "language": data.get("language", "hi"),
        "task": data.get("task", "translate"),
        "chunks": chunks,
        "text": data.get("text", ""),
    }


def iter_audio_files(audio_dir: str, selected_audio: str | None = None) -> list[Path]:
    if selected_audio:
        return [Path(selected_audio)]

    root = Path(audio_dir)
    if not root.exists():
        return []

    files = [
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTS
    ]
    return sorted(files, key=lambda path: path.name.lower())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create timestamped transcript chunks from audio files."
    )
    parser.add_argument("--audio", default=None, help="Transcribe one audio file only.")
    parser.add_argument("--audio-dir", default="audios", help="Directory of audio files.")
    parser.add_argument("--model", default="tiny", help="Whisper model name.")
    parser.add_argument(
        "--model-dir",
        default=str(Path("models") / "whisper"),
        help="Directory for downloaded Whisper model files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Transcribe again even when a JSON file already exists.",
    )
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use OpenAI Whisper API instead of local Whisper.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-file transcription timeout in seconds (0 = no timeout, default: 0).",
    )
    return parser.parse_args()


def call_with_timeout(func, args=(), kwargs=None, timeout=600):
    """Run `func(*args, **kwargs)` in a subprocess with a timeout.
    Returns the function result or raises TimeoutError/RuntimeError on failure.
    """
    if kwargs is None:
        kwargs = {}

    q = multiprocessing.Queue()
    func_name = func if isinstance(func, str) else getattr(func, "__name__", None)
    p = multiprocessing.Process(target=_process_target, args=(q, func_name, args, kwargs))
    p.start()
    if timeout is None or timeout <= 0:
        p.join()
    else:
        p.join(timeout)
        if p.is_alive():
            p.terminate()
            p.join()
            raise TimeoutError(f"Transcription exceeded {timeout}s timeout")

    if q.empty():
        raise RuntimeError("Transcription process did not return a result.")

    tag, payload = q.get()
    if tag == "RESULT":
        return payload
    raise RuntimeError(f"Transcription error:\n{payload}")


def _process_target(q, func_name, args, kwargs):
    try:
        if kwargs is None:
            kwargs = {}
        import unused.stt as _stt

        if isinstance(func_name, str):
            fn = getattr(_stt, func_name, None)
            if fn is None:
                raise RuntimeError(f"Function {func_name} not found in stt module")
        else:
            raise RuntimeError("call_with_timeout must be passed a function name string on Windows spawn")

        res = fn(*args, **(kwargs or {}))
        q.put(("RESULT", res))
    except Exception:
        q.put(("EXC", traceback.format_exc()))


def ensure_openai_api_key() -> bool:
    if os.environ.get("OPENAI_API_KEY"):
        return True

    try:
        key = getpass.getpass(
            "OPENAI_API_KEY not set. Enter OpenAI API key (input hidden) or leave blank to cancel: "
        )
    except Exception:
        key = input(
            "OPENAI_API_KEY not set. Enter OpenAI API key or leave blank to cancel: "
        )
    if not key:
        return False
    os.environ["OPENAI_API_KEY"] = key
    return True


def main() -> None:
    args = parse_args()
    audio_files = iter_audio_files(args.audio_dir, args.audio)

    if not audio_files:
        print(f"No supported audio files found in {args.audio_dir}/.")
        raise SystemExit(2)

    for audio_path in audio_files:
        if not audio_path.exists():
            print(f"Audio file not found: {audio_path}")
            continue

        output_path = default_json_path(str(audio_path))
        data = None

        if Path(output_path).exists() and not args.force:
            print(f"Loading existing transcript: {output_path}")
            data = load_cached_transcription(output_path)
            if not data.get("chunks") and not data.get("segments"):
                if data.get("text"):
                    print(
                        "Cached transcript has text but no chunks/segments; converting to a single chunk."
                    )
                else:
                    print(
                        "Cached transcript contains no chunk/segment/text data. Retranscribing."
                    )
                    data = None

        if data is None:
            if args.use_openai:
                if not ensure_openai_api_key():
                    print(
                        f"OPENAI_API_KEY not provided; skipping OpenAI transcription for {audio_path}."
                    )
                    continue

                print(f"Transcribing {audio_path} with OpenAI Whisper...")
                try:
                    data = call_with_timeout(
                        "transcribe_with_openai", (str(audio_path),), {}, args.timeout
                    )
                except TimeoutError as exc:
                    print(f"OpenAI transcription timed out: {exc}")
                    if not os.environ.get("OPENAI_API_KEY"):
                        continue
                    print("Attempting local Whisper fallback...")
                    try:
                        data = call_with_timeout(
                            "transcribe_with_whisper",
                            (str(audio_path), args.model, args.model_dir),
                            {},
                            args.timeout,
                        )
                    except Exception as inner_exc:
                        print(f"Local Whisper fallback failed: {inner_exc}")
                        continue
                except Exception as exc:
                    print(f"OpenAI transcription failed: {exc}")
                    print("Attempting local Whisper fallback...")
                    try:
                        data = call_with_timeout(
                            "transcribe_with_whisper",
                            (str(audio_path), args.model, args.model_dir),
                            {},
                            args.timeout,
                        )
                    except Exception as inner_exc:
                        print(f"Local Whisper fallback failed: {inner_exc}")
                        continue
            else:
                print(f"Transcribing {audio_path} with Whisper ({args.model})...")
                print("  (This may take several minutes or longer on CPU if no GPU is available.)")
                if args.timeout <= 0:
                    print("  No timeout is set; the script will wait until transcription completes.")
                try:
                    data = call_with_timeout(
                        "transcribe_with_whisper",
                        (str(audio_path), args.model, args.model_dir),
                        {},
                        args.timeout,
                    )
                except TimeoutError as exc:
                    print(f"Local Whisper transcription timed out: {exc}")
                    print("Skipping this file. Use --timeout with a higher value or --use-openai for remote transcription.")
                    continue
                except Exception as exc:
                    if "Local whisper package is unavailable" in str(exc):
                        print("Local Whisper unavailable.")
                        if os.environ.get("OPENAI_API_KEY") or args.use_openai:
                            if not ensure_openai_api_key():
                                print("OpenAI key not available; skipping file.")
                                continue
                            print("Falling back to OpenAI Whisper...")
                            try:
                                data = call_with_timeout(
                                    "transcribe_with_openai", (str(audio_path),), {}, args.timeout
                                )
                            except Exception as inner_exc:
                                print(f"OpenAI fallback failed: {inner_exc}")
                                continue
                        else:
                            print(
                                "Install the local Whisper package or set OPENAI_API_KEY and rerun with --use-openai."
                            )
                            continue
                    else:
                        print(f"Error transcribing with local Whisper: {exc}")
                        continue

        if data is not None:
            try:
                chunk_data = to_chunk_json(data, audio_path)
                save_transcription(output_path, chunk_data)
                print(
                    f"✓ Saved {len(chunk_data['chunks'])} chunks "
                    f"({len(chunk_data['text'])} chars) to {output_path}"
                )
            except Exception as exc:
                print(f"Error processing chunks for {audio_path}: {exc}")
                continue
        else:
            print(f"No transcription data available for {audio_path}. Skipping...")


if __name__ == "__main__":
    main()
