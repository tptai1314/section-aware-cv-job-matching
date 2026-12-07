class ApiError(Exception):
    """Lỗi trả ra ngoài theo khuôn {detail, message} của spec mục 3.3."""

    def __init__(self, status: int, detail: str, message: str):
        super().__init__(message)
        self.status = status
        self.detail = detail
        self.message = message


def cv_file_required() -> ApiError:
    return ApiError(400, "CV_FILE_REQUIRED", "Thiếu field `file` trong multipart request")


def cv_file_invalid(detail: str = "CV_FILE_INVALID") -> ApiError:
    return ApiError(400, detail, "File không phải PDF/DOCX hợp lệ hoặc magic bytes sai")


def cv_file_too_large() -> ApiError:
    return ApiError(413, "CV_FILE_TOO_LARGE", "File vượt quá dung lượng cho phép")


def cv_text_empty() -> ApiError:
    return ApiError(422, "CV_TEXT_EMPTY", "Không trích xuất được nội dung từ file")


def cv_not_valid() -> ApiError:
    return ApiError(
        422,
        "CV_NOT_VALID",
        "Tệp tải lên không có cấu trúc CV hợp lệ (thiếu thông tin kỹ năng, kinh nghiệm và học vấn).",
    )


def cv_encrypted() -> ApiError:
    return ApiError(422, "CV_ENCRYPTED", "PDF có mật khẩu / bị mã hoá")


def llm_unavailable() -> ApiError:
    return ApiError(500, "LLM_UNAVAILABLE", "Không kết nối được dịch vụ LLM")


def llm_invalid_output() -> ApiError:
    return ApiError(500, "LLM_INVALID_OUTPUT", "Model trả JSON không hợp lệ sau khi retry")


def unauthorized() -> ApiError:
    return ApiError(401, "UNAUTHORIZED", "Thieu hoac sai internal token")


def llm_timeout() -> ApiError:
    return ApiError(504, "LLM_TIMEOUT", "Xử lý vượt quá thời gian cho phép")


def job_not_found() -> ApiError:
    return ApiError(404, "JOB_NOT_FOUND", "Không tìm thấy job xử lý theo id này")


def job_conflict(detail: str, message: str) -> ApiError:
    return ApiError(409, detail, message)


def bad_request(detail: str, message: str) -> ApiError:
    return ApiError(400, detail, message)


def invalid_document_type() -> ApiError:
    return ApiError(422, "INVALID_DOCUMENT_TYPE", "`document_type` phải là `cv` hoặc `jd`")


def job_source_required(detail: str = "JOB_SOURCE_REQUIRED", message: str | None = None) -> ApiError:
    return ApiError(
        422,
        detail,
        message or "Job thiếu nguồn nội dung: cần `file` (upload) hoặc `text` (đã trích xuất)",
    )


def internal_key_not_configured() -> ApiError:
    """Fail-closed khi `INTERNAL_API_KEY_REQUIRED=1` mà chưa đặt khoá (design §8)."""
    return ApiError(
        503,
        "INTERNAL_KEY_NOT_CONFIGURED",
        "AI service yêu cầu INTERNAL_API_KEY (INTERNAL_API_KEY_REQUIRED=1) nhưng chưa cấu hình",
    )


def ai_feature_disabled(feature_key: str, reason: str | None = None) -> ApiError:
    msg = f"Tính năng AI '{feature_key}' hiện đang tạm tắt bởi quản trị viên"
    if reason:
        msg = f"{msg} ({reason})"
    return ApiError(503, "AI_FEATURE_DISABLED", msg)