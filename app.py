"""Local web interface for the trained Chinese-English translation model."""

import argparse
import json
import logging
from io import BytesIO
from pathlib import Path, PureWindowsPath
from secrets import token_hex
from threading import Lock

import torch
from flask import Flask, abort, jsonify, request, send_file
from waitress import serve
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from document_translation import MAX_BYTES, translate_document
from project_paths import PROJECT_ROOT, default_checkpoint
from tokenizer import DIRECTIONS
from translate import Translator
from web_translation import translate_blocks


TEXT_LIMIT = 20_000
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def checked_direction(value):
    if value not in DIRECTIONS:
        abort(400, description="请选择中译英或英译中。")
    return value


def document_with_warnings(app, document, suffix, download_name, warnings, vocabulary_available):
    """Send the binary file and its diagnostics together without changing the document."""
    boundary = token_hex(24)
    metadata = {"download_name": download_name, "word_warnings": list(warnings.values()),
                "training_vocabulary_available": vocabulary_available}
    parts = [
        (f'--{boundary}\r\nContent-Disposition: form-data; name="document"; filename="translation{suffix}"\r\n'
         f'Content-Type: {MIME_TYPES[suffix]}\r\n\r\n').encode("ascii"),
        document,
        (f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n'
         'Content-Type: application/json; charset=utf-8\r\n\r\n').encode("ascii"),
        json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
        f'\r\n--{boundary}--\r\n'.encode("ascii"),
    ]
    return app.response_class(parts, content_type=f"multipart/form-data; boundary={boundary}")


def create_app(checkpoint=None, device="auto"):
    app = Flask(__name__, static_folder=str(PROJECT_ROOT / "web"), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024  # multipart headers
    translator = Translator(default_checkpoint() if checkpoint is None else Path(checkpoint), device)
    model_lock = Lock()
    document_lock = Lock()  # PyMuPDF documents must not be processed concurrently in threads.

    def generate(blocks, direction, *, document=False, spelling_changes=None, spelling_suggestions=None,
                 word_warnings=None):
        with model_lock:
            return translate_blocks(translator, blocks, direction, preserve_target=document,
                                    spelling_changes=spelling_changes, spelling_suggestions=spelling_suggestions,
                                    word_warnings=word_warnings)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.post("/api/translate")
    def text_translation():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="请以 JSON 提交翻译文本和方向。")
        direction = checked_direction(payload.get("direction"))
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            abort(400, description="请输入要翻译的文本。")
        if len(text) > TEXT_LIMIT:
            abort(413, description="单次文本翻译最多支持 20,000 个字符。")
        correct_spelling = payload.get("correct_spelling", False)
        if not isinstance(correct_spelling, bool):
            abort(400, description="correct_spelling 需要为 true 或 false。")
        changes = {} if correct_spelling else None
        suggestions = []
        warnings = {}
        translation = generate([text], direction, spelling_changes=changes, spelling_suggestions=suggestions,
                               word_warnings=warnings)[0]
        available = translator.english_training_vocabulary() is not None if direction == "en-zh" else None
        return jsonify(translation=translation, corrections=changes or {}, spelling_suggestions=suggestions,
                       word_warnings=list(warnings.values()), training_vocabulary_available=available)

    @app.post("/api/document")
    def document_translation():
        direction = checked_direction(request.form.get("direction"))
        correct_spelling = request.form.get("correct_spelling", "false")
        if correct_spelling not in ("true", "false"):
            abort(400, description="correct_spelling 需要为 true 或 false。")
        changes = {} if correct_spelling == "true" else None
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            abort(400, description="请选择要翻译的 PDF 或 Word 文档。")
        filename = PureWindowsPath(upload.filename)
        extension = filename.suffix.lower()
        if extension not in (".pdf", ".docx", ".doc"):
            abort(415, description="支持的文档格式为 PDF、DOCX 和 DOC。")
        output_mime = MIME_TYPES[".pdf" if extension == ".pdf" else ".docx"]
        response_type = request.accept_mimetypes.best_match([output_mime, "multipart/form-data"])
        warnings = {} if direction == "en-zh" and response_type == "multipart/form-data" else None
        data = upload.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            abort(413, description="文件超过 20 MiB，请拆分后上传。")
        if not data:
            abort(400, description="上传的文件为空。")
        try:
            with document_lock:
                result, suffix = translate_document(
                    data, extension, lambda blocks: generate(blocks, direction, document=True,
                                                             spelling_changes=changes, word_warnings=warnings)
                )
        except ValueError as exc:
            abort(422, description=str(exc))
        stem = "".join(c for c in filename.stem if c.isprintable())[:120] or "translation"
        download_name = f"{stem}_{direction.split('-')[1]}{suffix}"
        if warnings is None:
            response = send_file(BytesIO(result), mimetype=MIME_TYPES[suffix], as_attachment=True,
                                 download_name=download_name, max_age=0)
        else:
            response = document_with_warnings(app, result, suffix, download_name, warnings,
                                              translator.english_training_vocabulary() is not None)
        response.headers["X-Spelling-Corrections"] = str(len(changes or {}))
        return response

    @app.after_request
    def response_headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            message = error.description
            if error.code == 413 and message == RequestEntityTooLarge.description:
                message = "上传内容过大，文档上限为 20 MiB。"
            return jsonify(error=message), error.code
        return error

    @app.errorhandler(500)
    def server_error(_error):
        return jsonify(error="翻译未能完成，请查看服务终端中的错误信息。"), 500

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5489)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Model weights (default: latest mixed model)")
    args = parser.parse_args()
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO)
    application = create_app(args.checkpoint, args.device)
    print(f"Translation workspace: http://127.0.0.1:{args.port}/", flush=True)
    serve(application, host="127.0.0.1", port=args.port, threads=4)
