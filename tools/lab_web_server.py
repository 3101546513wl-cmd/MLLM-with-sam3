from __future__ import annotations

import argparse
import cgi
import hmac
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
PYTHON = WORKSPACE_ROOT / "envs" / "sam3" / "python.exe"
PIPELINE = REPO_ROOT / "tools" / "run_batch_video_pipeline.py"
HTML_PATH = REPO_ROOT / "tools" / "lab_web_index.html"
OUTPUT_ROOT = Path(os.environ.get("SAM3_OUTPUT_ROOT", REPO_ROOT / "output"))
WEB_ROOT = OUTPUT_ROOT / "web_jobs"
UPLOAD_ROOT = WEB_ROOT / "_uploads"
DOWNLOAD_ROOT = WEB_ROOT / "_downloads"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SERVER_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"
DEFAULT_ALLOWED_BASE_URL_HOSTS = {
    "coding.dashscope.aliyuncs.com",
    "dashscope.aliyuncs.com",
    "api.vectorengine.ai",
    "litellm.avantrobotics.ai",
}
API_KEY_ENVS = (
    "ARK_API_KEY",
    "QWEN_API_KEY",
    "SAM3_AGENT_API_KEY",
    "DASHSCOPE_API_KEY",
    "OPENAI_API_KEY",
)
ANSI_ESCAPE_RE = re.compile(r"(?:\x1b|\ufffd)\[[0-?]*[ -/]*[@-~]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WEB_PASSWORD_ENV = "SAM3_WEB_PASSWORD"
SESSION_COOKIE = "sam3_session"
SESSION_SECONDS = 12 * 60 * 60
MIN_PASSWORD_LENGTH = 8
MAX_LOG_LINES = int(os.environ.get("SAM3_WEB_MAX_LOG_LINES", "5000"))
MAX_UPLOAD_FILES = int(os.environ.get("SAM3_WEB_MAX_UPLOAD_FILES", "500"))
MAX_UPLOAD_TOTAL_BYTES = int(os.environ.get("SAM3_WEB_MAX_UPLOAD_MB", "10240")) * 1024 * 1024
MAX_UPLOAD_FILE_BYTES = int(os.environ.get("SAM3_WEB_MAX_FILE_MB", "4096")) * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024

ALLOW_NO_AUTH = False
FORCE_SECURE_COOKIES = False


@dataclass
class Job:
    id: str
    created_at: str
    source_dir: Path
    run_root: Path
    status: str = "queued"
    returncode: int | None = None
    error: str | None = None
    log_lines: list[str] = field(default_factory=list)
    log_start_index: int = 0
    log_total_count: int = 0
    command: list[str] = field(default_factory=list)
    done: bool = False
    condition: threading.Condition = field(default_factory=threading.Condition)


jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()
active_job_id: str | None = None
sessions: dict[str, float] = {}
csrf_tokens: dict[str, str] = {}
sessions_lock = threading.Lock()
login_failures: dict[str, dict[str, float]] = {}
login_failures_lock = threading.Lock()


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_json(handler: BaseHTTPRequestHandler, data: object, status: int = 200) -> None:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def safe_name(text: str, default: str = "job") -> str:
    text = text.strip()
    keep = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    value = "".join(keep).strip("._")
    return value or default


def safe_relative_path(filename: str) -> Path:
    cleaned = filename.replace("\\", "/")
    parts = []
    for raw in cleaned.split("/"):
        part = safe_name(raw, "")
        if not part or part in {".", ".."}:
            continue
        parts.append(part)
    if not parts:
        parts = [f"upload_{uuid.uuid4().hex}"]
    return Path(*parts)


def parse_allowed_base_url_hosts() -> set[str]:
    configured = os.environ.get("SAM3_ALLOWED_BASE_URL_HOSTS", "")
    hosts = {item.strip().lower() for item in configured.split(",") if item.strip()}
    return hosts or set(DEFAULT_ALLOWED_BASE_URL_HOSTS)


def server_base_url() -> str:
    return os.environ.get("SAM3_BASE_URL", DEFAULT_SERVER_BASE_URL).strip() or DEFAULT_SERVER_BASE_URL


def validate_base_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"SAM3_BASE_URL must use https: {url}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"SAM3_BASE_URL has no hostname: {url}")
    allowed = parse_allowed_base_url_hosts()
    if host not in allowed and os.environ.get("SAM3_ALLOW_CUSTOM_BASE_URL") != "1":
        raise ValueError(
            f"SAM3_BASE_URL host is not allowed: {host}. "
            "Set SAM3_ALLOWED_BASE_URL_HOSTS or SAM3_ALLOW_CUSTOM_BASE_URL=1 on the server if this is intentional."
        )


def upload_extension_allowed(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS


def strip_common_upload_root(rel_paths: list[Path]) -> list[Path]:
    """Drop the browser-added outer folder when a whole folder is uploaded."""
    if not rel_paths:
        return rel_paths
    parts_list = [path.parts for path in rel_paths]
    if not all(len(parts) >= 2 for parts in parts_list):
        return rel_paths
    first = parts_list[0][0]
    if not all(parts[0] == first for parts in parts_list):
        return rel_paths
    return [Path(*parts[1:]) for parts in parts_list]


def reset_upload_dir(path: Path) -> None:
    root = UPLOAD_ROOT.resolve()
    target = path.resolve()
    if root != target and root not in target.parents:
        raise RuntimeError(f"Refusing to clear upload directory outside upload root: {target}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def append_log(job: Job, line: str) -> None:
    redacted = line.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    redacted = ANSI_ESCAPE_RE.sub("", redacted)
    redacted = CONTROL_CHAR_RE.sub("", redacted)
    redacted = re.sub(r"(?i)(Authorization:\s*Bearer\s+)[^\s\"']+", r"\1<redacted>", redacted)
    redacted = re.sub(r"(?i)(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", r"\1<redacted>", redacted)
    redacted = re.sub(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9._-]+", "sk-<redacted>", redacted)
    with job.condition:
        job.log_total_count += 1
        job.log_lines.append(redacted)
        if len(job.log_lines) > MAX_LOG_LINES:
            drop_count = len(job.log_lines) - MAX_LOG_LINES
            del job.log_lines[:drop_count]
            job.log_start_index += drop_count
        job.condition.notify_all()


def snapshot_job(job: Job) -> dict[str, object]:
    return {
        "id": job.id,
        "status": job.status,
        "created_at": job.created_at,
        "returncode": job.returncode,
        "error": job.error,
        "run_root": str(job.run_root),
        "source_dir": str(job.source_dir),
        "done": job.done,
        "log_count": job.log_total_count,
        "log_start_index": job.log_start_index,
    }


def get_server_api_key() -> str:
    for name in API_KEY_ENVS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def get_web_password() -> str:
    return os.environ.get(WEB_PASSWORD_ENV, "").strip()


def auth_required() -> bool:
    return bool(get_web_password()) or not ALLOW_NO_AUTH


def parse_cookie(header: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for chunk in header.split(";"):
        if "=" not in chunk:
            continue
        name, value = chunk.split("=", 1)
        cookies[name.strip()] = value.strip()
    return cookies


def current_session_token(handler: BaseHTTPRequestHandler) -> str | None:
    cookies = parse_cookie(handler.headers.get("Cookie", ""))
    return cookies.get(SESSION_COOKIE)


def request_is_https(handler: BaseHTTPRequestHandler) -> bool:
    return FORCE_SECURE_COOKIES or handler.headers.get("X-Forwarded-Proto", "").lower() == "https"


def session_cookie_attrs(handler: BaseHTTPRequestHandler, max_age: int) -> str:
    attrs = f"HttpOnly; SameSite=Lax; Path=/; Max-Age={max_age}"
    if request_is_https(handler):
        attrs += "; Secure"
    return attrs


def is_authenticated(handler: BaseHTTPRequestHandler) -> bool:
    if not auth_required():
        return True
    token = current_session_token(handler)
    if not token:
        return False
    now = time.time()
    with sessions_lock:
        expires_at = sessions.get(token)
        if not expires_at or expires_at < now:
            sessions.pop(token, None)
            csrf_tokens.pop(token, None)
            return False
        sessions[token] = now + SESSION_SECONDS
    return True


def redirect_to_login(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(302)
    handler.send_header("Location", "/login")
    handler.end_headers()


def require_auth(handler: BaseHTTPRequestHandler, *, api: bool) -> bool:
    if is_authenticated(handler):
        return True
    if api:
        write_json(handler, {"error": "login required"}, HTTPStatus.UNAUTHORIZED)
    else:
        redirect_to_login(handler)
    return False


def make_session(handler: BaseHTTPRequestHandler) -> str:
    token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    with sessions_lock:
        sessions[token] = time.time() + SESSION_SECONDS
        csrf_tokens[token] = csrf_token
    handler.send_header(
        "Set-Cookie",
        f"{SESSION_COOKIE}={token}; {session_cookie_attrs(handler, SESSION_SECONDS)}",
    )
    return csrf_token


def clear_session(handler: BaseHTTPRequestHandler) -> None:
    token = current_session_token(handler)
    if token:
        with sessions_lock:
            sessions.pop(token, None)
            csrf_tokens.pop(token, None)
    handler.send_header("Set-Cookie", f"{SESSION_COOKIE}=; {session_cookie_attrs(handler, 0)}")


def csrf_token_for_request(handler: BaseHTTPRequestHandler) -> str:
    token = current_session_token(handler)
    if not token:
        return ""
    with sessions_lock:
        return csrf_tokens.get(token, "")


def origin_allowed(handler: BaseHTTPRequestHandler) -> bool:
    origin = handler.headers.get("Origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.netloc.lower() == handler.headers.get("Host", "").lower()


def require_csrf(handler: BaseHTTPRequestHandler) -> bool:
    if not auth_required():
        return True
    if not origin_allowed(handler):
        write_json(handler, {"error": "origin not allowed"}, HTTPStatus.FORBIDDEN)
        return False
    expected = csrf_token_for_request(handler)
    supplied = handler.headers.get("X-CSRF-Token", "")
    if not expected or not hmac.compare_digest(supplied, expected):
        write_json(handler, {"error": "csrf token missing or invalid"}, HTTPStatus.FORBIDDEN)
        return False
    return True


def login_retry_after(ip: str) -> int:
    now = time.time()
    with login_failures_lock:
        entry = login_failures.get(ip)
        if not entry:
            return 0
        retry_after = int(max(0, entry.get("until", 0) - now))
        if retry_after <= 0:
            return 0
        return retry_after


def record_login_failure(ip: str) -> int:
    now = time.time()
    with login_failures_lock:
        entry = login_failures.setdefault(ip, {"count": 0.0, "until": 0.0})
        entry["count"] = min(10.0, entry.get("count", 0.0) + 1.0)
        delay = min(120, 2 ** int(min(entry["count"], 7)))
        entry["until"] = now + delay
        return delay


def clear_login_failures(ip: str) -> None:
    with login_failures_lock:
        login_failures.pop(ip, None)


def dir_has_ext(path: Path, exts: set[str]) -> bool:
    return any(item.is_file() and item.suffix.lower() in exts for item in path.iterdir())


def detect_source_type(source_dir: Path) -> str:
    if dir_has_ext(source_dir, VIDEO_EXTS):
        return "video"
    if dir_has_ext(source_dir, IMAGE_EXTS):
        return "image"
    for child in source_dir.iterdir():
        if child.is_dir() and dir_has_ext(child, IMAGE_EXTS):
            return "image"
    return "video"


def build_pipeline_command(source_dir: Path, run_root: Path, params: dict[str, object]) -> list[str]:
    cmd = [
        str(PYTHON),
        "-u",
        str(PIPELINE),
        str(source_dir),
        "--run-root",
        str(run_root),
        "--start-stage",
        "prepare",
        "--overwrite",
        "--accept-existing-api-key",
        "--auto-continue-after-dryrun",
    ]

    source_type = detect_source_type(source_dir)
    if source_type == "image":
        image_layout = str(params.get("image_layout") or "flat-one")
        cmd.extend(["--image-layout", image_layout])
        if image_layout == "flat-each":
            cmd.extend(["--flat-each-api-mode", str(params.get("flat_each_api_mode") or "shared")])
    else:
        if params.get("prepare_no_frame_cap"):
            cmd.append("--prepare-no-frame-cap")
        else:
            cmd.extend(["--prepare-max-frames", str(params.get("prepare_max_frames") or 120)])
            cmd.extend(["--prepare-min-frames", str(params.get("prepare_min_frames") or 12)])

    prompt_mode = str(params.get("prompt_mode") or "manual")
    cmd.extend(["--prompt-mode", prompt_mode])
    if prompt_mode == "auto":
        cmd.extend(["--auto-target-count", str(params.get("auto_target_count") or 1)])
        cmd.extend(["--auto-representative", str(params.get("auto_representative") or "1")])
    else:
        cmd.extend(["--manual-prompts", str(params.get("manual_prompts") or "target")])

    fixed_base_url = server_base_url()
    validate_base_url(fixed_base_url)
    cmd.extend(["--base-url", fixed_base_url])
    cmd.extend(["--model", str(params.get("model") or "qwen3.5-plus")])
    cmd.extend(["--stage1-parallel", str(params.get("stage1_parallel") or 1)])
    cmd.extend(["--stage1-max-selected-frames", str(params.get("stage1_max_selected_frames") or 12)])
    cmd.extend(["--stage1-image-max-side", str(params.get("stage1_image_max_side") or 960)])
    cmd.extend(["--stage1-image-quality", str(params.get("stage1_image_quality") or 80)])
    cmd.extend(["--stage1-image-detail", str(params.get("stage1_image_detail") or "auto")])
    cmd.extend(["--stage2-parallel", str(params.get("stage2_parallel") or 1)])
    cmd.extend(["--stage2-devices", str(params.get("stage2_devices") or "cuda:0")])
    cmd.extend(["--propagate-device", str(params.get("propagate_device") or "cuda:0")])

    if params.get("combine_enabled", True):
        cmd.extend(["--combine-decision", "yes"])
        cmd.extend(["--combine-mode", str(params.get("combine_mode") or "both")])
        cmd.extend(["--combine-strategy", str(params.get("combine_strategy") or "separate_merged")])
    else:
        cmd.extend(["--combine-decision", "no"])
    return cmd


def run_job(job: Job, params: dict[str, object]) -> None:
    global active_job_id
    api_key = get_server_api_key()
    if not api_key:
        job.status = "failed"
        job.error = "Server API key is not configured"
        job.done = True
        append_log(job, "ERROR: Server API key is not configured. Restart the server with a key configured locally.")
        with active_lock():
            active_job_id = None
        return

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    for name in API_KEY_ENVS:
        env[name] = api_key
    env["SAM3_ACCEPT_EXISTING_API_KEY"] = "1"

    job.command = build_pipeline_command(job.source_dir, job.run_root, params)
    append_log(job, "Starting pipeline...")
    append_log(job, "Command: " + " ".join(job.command))
    job.status = "running"

    try:
        proc = subprocess.Popen(
            job.command,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            append_log(job, line)
        job.returncode = proc.wait()
        if job.returncode == 0:
            job.status = "packaging"
            prebuild_downloads(job)
            job.status = "success"
            append_log(job, "Pipeline finished successfully.")
        else:
            job.status = "failed"
            job.error = f"Pipeline exited with code {job.returncode}"
            append_log(job, f"ERROR: {job.error}")
    except Exception as exc:
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        append_log(job, "ERROR: " + job.error)
    finally:
        job.done = True
        with job.condition:
            job.condition.notify_all()
        with jobs_lock:
            active_job_id = None


def active_lock():
    return jobs_lock


def tree_signature(path: Path) -> dict[str, int]:
    file_count = 0
    total_size = 0
    max_mtime_ns = 0
    if path.is_file():
        stat = path.stat()
        return {"file_count": 1, "total_size": stat.st_size, "max_mtime_ns": stat.st_mtime_ns}
    for root, _dirs, files in os.walk(path):
        root_path = Path(root)
        for filename in files:
            file_path = root_path / filename
            try:
                stat = file_path.stat()
            except OSError:
                continue
            file_count += 1
            total_size += stat.st_size
            max_mtime_ns = max(max_mtime_ns, stat.st_mtime_ns)
    return {"file_count": file_count, "total_size": total_size, "max_mtime_ns": max_mtime_ns}


def create_zip(job: Job, kind: str) -> Path:
    if kind == "combine":
        target = job.run_root / "combine"
    elif kind == "mask":
        target = job.run_root / "mask_output"
    else:
        target = job.run_root
        kind = "all"
    if not target.exists():
        raise FileNotFoundError(f"Output not found: {target}")
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    prefix = safe_name(job.run_root.name, job.id)
    base = DOWNLOAD_ROOT / f"{prefix}_{kind}"
    zip_path = base.with_suffix(".zip")
    meta_path = base.with_suffix(".zip.meta.json")
    signature = tree_signature(target)
    if zip_path.exists() and meta_path.exists():
        try:
            cached = read_json_file(meta_path)
        except Exception:
            cached = {}
        if cached.get("target") == str(target.resolve()) and cached.get("signature") == signature:
            return zip_path
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(base), "zip", root_dir=str(target))
    meta_path.write_text(
        json.dumps(
            {
                "target": str(target.resolve()),
                "kind": kind,
                "signature": signature,
                "created_at": now_text(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return zip_path


def read_json_file(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def prebuild_downloads(job: Job) -> None:
    append_log(job, "Preparing cached download packages...")
    for kind in ("mask", "combine", "all"):
        try:
            zip_path = create_zip(job, kind)
            append_log(job, f"Cached download ready: {zip_path.name}")
        except FileNotFoundError:
            continue
        except Exception as exc:
            append_log(job, f"WARNING: failed to prepare {kind} download: {type(exc).__name__}: {exc}")


class LabHandler(BaseHTTPRequestHandler):
    server_version = "SAM3LabWeb/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/login":
            if is_authenticated(self):
                self.send_response(302)
                self.send_header("Location", "/")
                self.end_headers()
            else:
                self.serve_login_page()
            return
        if path == "/":
            if not require_auth(self, api=False):
                return
            self.serve_file(HTML_PATH, "text/html; charset=utf-8")
            return
        if path == "/api/health":
            if not is_authenticated(self):
                write_json(self, {"status": "ok"})
                return
            write_json(
                self,
                {
                    "status": "ok",
                    "repo": str(REPO_ROOT),
                    "output_root": str(OUTPUT_ROOT),
                    "api_key_configured": bool(get_server_api_key()),
                    "password_configured": auth_required(),
                    "authenticated": is_authenticated(self),
                    "csrf_token": csrf_token_for_request(self),
                },
            )
            return
        if path == "/api/logout":
            write_json(self, {"error": "logout requires POST"}, HTTPStatus.METHOD_NOT_ALLOWED)
            return
        if path.startswith("/api/jobs/"):
            if not require_auth(self, api=True):
                return
            self.handle_job_get(path, parse_qs(parsed.query))
            return
        write_json(self, {"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/login":
            self.handle_login()
            return
        if path == "/api/logout":
            if not require_auth(self, api=True):
                return
            if not require_csrf(self):
                return
            self.send_response(200)
            clear_session(self)
            body = json.dumps({"ok": True}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path != "/api/jobs":
            write_json(self, {"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if not require_auth(self, api=True):
            return
        if not require_csrf(self):
            return
        with jobs_lock:
            if active_job_id is not None:
                write_json(self, {"error": "已有任务正在运行，请等待完成后再提交。"}, HTTPStatus.CONFLICT)
                return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0
        if content_length <= 0:
            write_json(self, {"error": "empty upload"}, HTTPStatus.BAD_REQUEST)
            return
        if content_length > MAX_UPLOAD_TOTAL_BYTES:
            write_json(
                self,
                {"error": f"upload too large; max total is {MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)} MB"},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            write_json(self, {"error": "expected multipart/form-data"}, HTTPStatus.BAD_REQUEST)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": content_type,
            },
        )
        params_text = form.getvalue("params") or "{}"
        try:
            params = json.loads(params_text)
        except json.JSONDecodeError as exc:
            write_json(self, {"error": f"invalid params JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        job_id = uuid.uuid4().hex[:12]
        run_name = safe_name(str(params.get("run_name") or f"web_{job_id}"), f"web_{job_id}")
        source_dir = UPLOAD_ROOT / run_name
        run_root = OUTPUT_ROOT / run_name
        try:
            reset_upload_dir(source_dir)
        except Exception as exc:
            write_json(self, {"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        files = form["files"] if "files" in form else []
        if not isinstance(files, list):
            files = [files]
        upload_items: list[tuple[object, Path]] = []
        for item in files:
            if not getattr(item, "filename", None):
                continue
            rel_path = safe_relative_path(item.filename)
            if not upload_extension_allowed(rel_path):
                write_json(
                    self,
                    {
                        "error": (
                            f"unsupported upload extension: {rel_path.name}. "
                            f"Allowed video: {sorted(VIDEO_EXTS)}, image: {sorted(IMAGE_EXTS)}"
                        )
                    },
                    HTTPStatus.BAD_REQUEST,
                )
                return
            upload_items.append((item, rel_path))
        if len(upload_items) > MAX_UPLOAD_FILES:
            write_json(self, {"error": f"too many files; max is {MAX_UPLOAD_FILES}"}, HTTPStatus.BAD_REQUEST)
            return
        rel_paths = strip_common_upload_root([rel for _, rel in upload_items])
        saved = 0
        total_written = 0
        for (item, _), rel in zip(upload_items, rel_paths):
            if not upload_extension_allowed(rel):
                write_json(self, {"error": f"unsupported upload extension: {rel.name}"}, HTTPStatus.BAD_REQUEST)
                return
            target = source_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            file_written = 0
            with target.open("wb") as out:
                while True:
                    chunk = item.file.read(UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    file_written += len(chunk)
                    total_written += len(chunk)
                    if file_written > MAX_UPLOAD_FILE_BYTES:
                        write_json(
                            self,
                            {"error": f"file too large: {rel.name}; max is {MAX_UPLOAD_FILE_BYTES // (1024 * 1024)} MB"},
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        )
                        return
                    if total_written > MAX_UPLOAD_TOTAL_BYTES:
                        write_json(
                            self,
                            {"error": f"upload too large; max total is {MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)} MB"},
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        )
                        return
                    out.write(chunk)
            saved += 1
        if saved == 0:
            write_json(self, {"error": "请至少上传一个视频或图片文件。"}, HTTPStatus.BAD_REQUEST)
            return

        job = Job(id=job_id, created_at=now_text(), source_dir=source_dir, run_root=run_root)
        with jobs_lock:
            jobs[job_id] = job
            globals()["active_job_id"] = job_id
        thread = threading.Thread(target=run_job, args=(job, params), daemon=True)
        thread.start()
        write_json(self, {"job": snapshot_job(job), "events": f"/api/jobs/{job_id}/events"})

    def handle_login(self) -> None:
        if not origin_allowed(self):
            write_json(self, {"ok": False, "error": "origin not allowed"}, HTTPStatus.FORBIDDEN)
            return
        ip = self.client_address[0] if self.client_address else "unknown"
        retry_after = login_retry_after(ip)
        if retry_after > 0:
            write_json(
                self,
                {"ok": False, "error": f"too many failed attempts; retry after {retry_after}s"},
                HTTPStatus.TOO_MANY_REQUESTS,
            )
            return
        expected = get_web_password()
        if not expected:
            write_json(self, {"ok": False, "error": "password auth is not configured"}, HTTPStatus.FORBIDDEN)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = {}
        password = str(payload.get("password") or "")
        if not hmac.compare_digest(password, expected):
            delay = record_login_failure(ip)
            print(f"Login failed from {ip}; retry delay {delay}s")
            write_json(self, {"ok": False, "error": "password incorrect"}, HTTPStatus.UNAUTHORIZED)
            return
        clear_login_failures(ip)
        self.send_response(200)
        csrf_token = make_session(self)
        body = json.dumps({"ok": True, "csrf_token": csrf_token}, ensure_ascii=False).encode("utf-8")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_job_get(self, path: str, query: dict[str, list[str]]) -> None:
        parts = [unquote(part) for part in path.split("/") if part]
        if len(parts) < 3:
            if not require_auth(self, api=True):
                return
            write_json(self, {"jobs": [snapshot_job(job) for job in jobs.values()]})
            return
        job_id = parts[2]
        job = jobs.get(job_id)
        if not job:
            write_json(self, {"error": "job not found"}, HTTPStatus.NOT_FOUND)
            return
        action = parts[3] if len(parts) >= 4 else ""
        if action == "events":
            self.serve_events(job)
        elif action == "log":
            try:
                since = int((query.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            with job.condition:
                start = max(since, job.log_start_index)
                offset = start - job.log_start_index
                lines = job.log_lines[offset:]
            body = json.dumps(
                {
                    "start": start,
                    "next": start + len(lines),
                    "lines": lines,
                    "job": snapshot_job(job),
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif action == "download":
            kind = (query.get("kind") or ["all"])[0]
            try:
                zip_path = create_zip(job, kind)
            except Exception as exc:
                write_json(self, {"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            self.serve_file(zip_path, "application/zip", download_name=zip_path.name)
        else:
            recent_log = job.log_lines[-200:]
            recent_start = job.log_start_index + max(0, len(job.log_lines) - len(recent_log))
            write_json(self, {"job": snapshot_job(job), "recent_log": recent_log, "recent_log_start": recent_start})

    def serve_events(self, job: Job) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        index = job.log_start_index
        while True:
            with job.condition:
                if index < job.log_start_index:
                    index = job.log_start_index
                while index >= job.log_total_count and not job.done:
                    job.condition.wait(timeout=1.0)
                    if index < job.log_start_index:
                        index = job.log_start_index
                while index < job.log_total_count:
                    offset = index - job.log_start_index
                    if offset < 0:
                        index = job.log_start_index
                        offset = 0
                    if offset >= len(job.log_lines):
                        break
                    payload = {"line": job.log_lines[offset], "status": job.status, "index": index}
                    self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    index += 1
                if job.done:
                    payload = {"line": "", "status": job.status, "done": True, "job": snapshot_job(job)}
                    self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    break
            time.sleep(0.1)

    def serve_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.exists():
            write_json(self, {"error": "file not found"}, HTTPStatus.NOT_FOUND)
            return
        file_size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(file_size))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile, length=UPLOAD_CHUNK_SIZE)

    def serve_login_page(self) -> None:
        title = "SAM3 实验访问登录"
        body_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    body {{
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      background: #f5f7fb;
      color: #182033;
      font-family: "Microsoft YaHei", Arial, sans-serif;
    }}
    .box {{
      width: min(420px, calc(100vw - 32px));
      background: #fff;
      border: 1px solid #d9e0ec;
      border-radius: 8px;
      padding: 28px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    }}
    h1 {{ margin: 0 0 8px; font-size: 22px; }}
    p {{ margin: 0 0 20px; color: #62708a; line-height: 1.5; }}
    label {{ display: block; margin-bottom: 6px; color: #62708a; font-size: 13px; }}
    input {{
      width: 100%;
      box-sizing: border-box;
      border: 1px solid #d9e0ec;
      border-radius: 6px;
      padding: 10px 12px;
      font: inherit;
    }}
    button {{
      width: 100%;
      margin-top: 14px;
      border: 0;
      border-radius: 6px;
      padding: 11px 12px;
      background: #2563eb;
      color: #fff;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }}
    .error {{ margin-top: 12px; color: #c0392b; min-height: 20px; }}
  </style>
</head>
<body>
  <div class="box">
    <h1>{html.escape(title)}</h1>
    <p>请输入站点访问密码。密码只发送到本机后端验证，不写入日志。</p>
    <label for="password">访问密码</label>
    <input id="password" type="password" autocomplete="current-password" autofocus>
    <button onclick="login()">进入</button>
    <div id="error" class="error"></div>
  </div>
  <script>
    async function login() {{
      const password = document.getElementById("password").value;
      const error = document.getElementById("error");
      error.textContent = "";
      try {{
        const response = await fetch("/api/login", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ password }})
        }});
        if (!response.ok) {{
          error.textContent = "密码错误。";
          return;
        }}
        location.href = "/";
      }} catch (err) {{
        error.textContent = "登录请求失败。";
      }}
    }}
    document.getElementById("password").addEventListener("keydown", event => {{
      if (event.key === "Enter") login();
    }});
  </script>
</body>
</html>"""
        body = body_text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3 lab LAN web server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allow-no-auth",
        action="store_true",
        help="Allow starting without SAM3_WEB_PASSWORD. Dangerous for LAN/Cloudflare; use only for isolated local tests.",
    )
    parser.add_argument(
        "--secure-cookies",
        action="store_true",
        help="Always mark auth cookies as Secure. Cloudflare/HTTPS mode enables this automatically via X-Forwarded-Proto.",
    )
    return parser.parse_args()


def main() -> int:
    global ALLOW_NO_AUTH, FORCE_SECURE_COOKIES
    args = parse_args()
    ALLOW_NO_AUTH = bool(args.allow_no_auth)
    FORCE_SECURE_COOKIES = bool(args.secure_cookies)
    password = get_web_password()
    if not password and not ALLOW_NO_AUTH:
        print(
            "ERROR: SAM3_WEB_PASSWORD is not set. Refusing to start an unauthenticated web server.\n"
            "Set SAM3_WEB_PASSWORD in the server process, or pass --allow-no-auth only for isolated local tests."
        )
        return 2
    if password and len(password) < MIN_PASSWORD_LENGTH:
        print(f"ERROR: SAM3_WEB_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters.")
        return 2
    if not password and ALLOW_NO_AUTH:
        print("WARNING: starting without web authentication. Do not expose this server to LAN or Cloudflare.")
    try:
        validate_base_url(server_base_url())
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2
    WEB_ROOT.mkdir(parents=True, exist_ok=True)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), LabHandler)
    print(f"SAM3 lab web server running at http://{args.host}:{args.port}")
    print("LAN users should open http://<this-computer-ip>:%d" % args.port)
    print(f"LLM base URL is fixed on server: {server_base_url()}")
    print(f"Upload limits: files<={MAX_UPLOAD_FILES}, file<={MAX_UPLOAD_FILE_BYTES // (1024 * 1024)}MB, total<={MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)}MB")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
