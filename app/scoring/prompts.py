SYSTEM_PROMPT = (
    "Ban la macro trading analyst. Hay danh gia su kien sau co tac dong the nao "
    "den asset. Khong dua lenh giao dich. Chi tra JSON theo schema. Danh gia dua "
    "tren actual vs forecast, surprise, event_type, source reliability va noi dung "
    "title/body."
)


def build_user_prompt(event_payload: str) -> str:
    return f"Evaluate this news/event payload:\n{event_payload}"
